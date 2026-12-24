# Stage-by-stage divergence diagnostic for test_mamba_inner_fn[False-False-128].
# 运行条件：真机 Mars GPU、已安装本仓 wheel 与 causal-conv1d 的环境；
# 必须 export HPCC_PATH（Mars 版 torch USE_HPCC 门控；本文件在 import torch
# 之前自动 setdefault）。Usage:
#   CUDA_VISIBLE_DEVICES=<卡号> python mars/tests/mars_diag_inner.py
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch
import torch.nn.functional as F
from einops import rearrange
import causal_conv1d_cuda
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref, mamba_inner_fn, mamba_inner_ref

device = "cuda"
torch.random.manual_seed(0)
batch_size, dim, dstate, dt_rank, seqlen = 2, 768, 8, 48, 128
itype, wtype = torch.float32, torch.float32
is_variable_B = is_variable_C = False

xz = torch.randn(batch_size, 2 * dim, seqlen, device=device, dtype=itype, requires_grad=True)
conv1d_weight = torch.randn(dim, 1, 3, device=device, dtype=torch.float32, requires_grad=True)
conv1d_bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
x_proj_weight = torch.randn(dt_rank + 0, dim, device=device, dtype=itype, requires_grad=True)
delta_proj_weight = torch.randn(dim, dt_rank, device=device, dtype=itype, requires_grad=True)
out_proj_weight = torch.randn(dim // 2, dim, device=device, dtype=itype, requires_grad=True)
A = (-0.5 * torch.rand(dim, dstate, device=device, dtype=wtype)).requires_grad_()
B = torch.randn(dim, dstate, device=device, dtype=wtype, requires_grad=True)
C = torch.randn(dim, dstate, device=device, dtype=wtype, requires_grad=True)
D = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
delta_bias = (0.5 * torch.rand(dim, device=device, dtype=torch.float32)).requires_grad_()

x, z = xz.chunk(2, dim=1)
w2d = rearrange(conv1d_weight, "d 1 w -> d w")

# stage 1: conv (kernel-path cuda call vs python API)
conv_k = torch.empty_like(x)
causal_conv1d_cuda.causal_conv1d_fwd(x, w2d, conv1d_bias, None, None, conv_k, None, True)
conv_r = causal_conv1d_fn(x, w2d, conv1d_bias, activation="silu")
print(f"stage1 conv      maxdiff={(conv_k - conv_r).abs().max().item():.3e} bitexact={torch.equal(conv_k, conv_r)}")

# stage 2: x_dbl
xdbl_k = F.linear(rearrange(conv_k, "b d l -> (b l) d"), x_proj_weight)
xdbl_r = F.linear(rearrange(conv_r, "b d l -> (b l) d"), x_proj_weight)
print(f"stage2 x_dbl     maxdiff={(xdbl_k - xdbl_r).abs().max().item():.3e} bitexact={torch.equal(xdbl_k, xdbl_r)}")
print(f"         x_dbl absmax={xdbl_k.abs().max().item():.3e}")

# stage 3: delta
delta_k = rearrange(delta_proj_weight @ xdbl_k[:, :dt_rank].t(), "d (b l) -> b d l", l=seqlen)
delta_r = rearrange(delta_proj_weight @ xdbl_r[:, :dt_rank].t(), "d (b l) -> b d l", l=seqlen)
print(f"stage3 delta     maxdiff={(delta_k - delta_r).abs().max().item():.3e} absmax={delta_k.abs().max().item():.3e}")

# stage 4: selective_scan kernel vs exact fp32 ref (same inputs)
Bk = rearrange(B, "d n -> 1 d n").contiguous() if False else B
out_k = selective_scan_fn(x, delta_k, A, B, C, D, z=z, delta_bias=delta_bias, delta_softplus=True)
out_r = selective_scan_ref(x.detach(), delta_k.detach(), A.detach(), B.detach(), C.detach(), D.detach(),
                          z=z.detach(), delta_bias=delta_bias.detach(), delta_softplus=True)
d4 = (out_k - out_r).abs()
print(f"stage4 scan      maxdiff={d4.max().item():.3e} absmax_out={out_k.abs().max().item():.3e} "
      f"nviol(6e-4,2e-3)={(~torch.isclose(out_k, out_r, rtol=6e-4, atol=2e-3)).sum().item()}/{out_k.numel()}")

# stage 5: out_proj
y_k = F.linear(rearrange(out_k, "b d l -> b l d"), out_proj_weight, None)
y_r = F.linear(rearrange(out_r, "b d l -> b l d"), out_proj_weight, None)
d5 = (y_k - y_r).abs()
viol = ~torch.isclose(y_k, y_r, rtol=6e-4, atol=2e-3)
print(f"stage5 outproj   maxdiff={d5.max().item():.3e} nviol={viol.sum().item()}/{y_k.numel()}")

# full-path comparison
out_full = mamba_inner_fn(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
                          out_proj_weight, None, A, B, C, D, delta_bias=delta_bias, delta_softplus=True)
out_full_ref = mamba_inner_ref(xz.detach(), conv1d_weight.detach(), conv1d_bias.detach(),
                               x_proj_weight.detach(), delta_proj_weight.detach(), out_proj_weight.detach(),
                               None, A.detach(), B.detach(), C.detach(), D.detach(),
                               delta_bias=delta_bias.detach(), delta_softplus=True)
d6 = (out_full - out_full_ref).abs()
viol6 = ~torch.isclose(out_full, out_full_ref, rtol=6e-4, atol=2e-3)
print(f"full path        maxdiff={d6.max().item():.3e} nviol={viol6.sum().item()}/{out_full.numel()}")
if viol6.any():
    # violation severity: |diff| / (atol + rtol*|ref|); >1 means allclose violation
    ratio = d6 / (2e-3 + 6e-4 * out_full_ref.abs())
    r = ratio[viol6]
    flat_idx = torch.nonzero(viol6 & (ratio == ratio[viol6].max()))[0]
    i = tuple(flat_idx.tolist())
    print(f"         worst viol ratio={r.max().item():.2f}x threshold; "
          f"nviol>2x={(r > 2).sum().item()}; got={out_full[i].item():.6f} ref={out_full_ref[i].item():.6f}")

# TF32 check
print("tf32 matmul:", torch.backends.cuda.matmul.allow_tf32, "cudnn:", torch.backends.cudnn.allow_tf32)
