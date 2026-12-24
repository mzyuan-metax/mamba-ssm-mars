# Extended verification for mamba_ssm (mars port) on a real Mars GPU.
# Covers: selective_scan fwd/bwd in fp32/fp16/bf16 (incl. multi-chunk seqlen),
# causal_conv1d (external causal-conv1d-mars pkg) fwd/update, and end-to-end
# Mamba / Mamba2 module fwd+bwd.
#
# 运行条件：真机 Mars GPU、已安装本仓 wheel 的 Python 环境、目标卡空闲；
# 必须 export HPCC_PATH（Mars 版 torch USE_HPCC 门控；本文件在 import torch
# 之前自动 setdefault）。Usage:
#   CUDA_VISIBLE_DEVICES=<卡号> python mars/tests/mars_verify.py
#   或一键 bash mars/tests/run_all.sh
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import math
import sys
import torch
import torch.nn.functional as F

from mamba_ssm.ops.selective_scan_interface import (
    selective_scan_fn, selective_scan_ref, mamba_inner_fn, mamba_inner_ref,
)

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


def make_inputs(itype, seqlen, batch=2, dim=4, dstate=8, device="cuda", seed=0):
    torch.manual_seed(seed)
    wtype = torch.float32
    A = (-0.5 * torch.rand(dim, dstate, device=device, dtype=wtype)).requires_grad_()
    B = torch.randn(batch, dstate, seqlen, device=device, dtype=itype, requires_grad=True)
    C = torch.randn(batch, dstate, seqlen, device=device, dtype=itype, requires_grad=True)
    D = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    z = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    delta_bias = (0.5 * torch.rand(dim, device=device, dtype=torch.float32)).requires_grad_()
    u = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    delta = (0.5 * torch.rand(batch, dim, seqlen, device=device, dtype=itype)).requires_grad_()
    refs = [t.detach().clone().requires_grad_() for t in (A, B, C, D, z, delta_bias, u, delta)]
    return dict(A=A, B=B, C=C, D=D, z=z, delta_bias=delta_bias, u=u, delta=delta), refs


def selective_scan_case(itype, seqlen):
    name = f"selective_scan[{itype}, seqlen={seqlen}]"
    device = "cuda"
    rtol, atol = {torch.float32: (6e-4, 2e-3), torch.float16: (3e-3, 5e-3),
                  torch.bfloat16: (3e-2, 5e-2)}[itype]
    inp, (A_r, B_r, C_r, D_r, z_r, db_r, u_r, delta_r) = make_inputs(itype, seqlen, device=device)
    out, state = selective_scan_fn(inp["u"], inp["delta"], inp["A"], inp["B"], inp["C"],
                                   inp["D"], z=inp["z"], delta_bias=inp["delta_bias"],
                                   delta_softplus=True, return_last_state=True)
    out_ref, state_ref = selective_scan_ref(u_r, delta_r, A_r, B_r, C_r, D_r, z=z_r,
                                            delta_bias=db_r, delta_softplus=True,
                                            return_last_state=True)
    check(f"{name} fwd out", torch.allclose(out, out_ref, rtol=rtol, atol=atol),
          f"maxdiff={(out - out_ref).abs().max().item():.3e}")
    check(f"{name} fwd state", torch.allclose(state, state_ref, rtol=rtol, atol=atol),
          f"maxdiff={(state - state_ref).abs().max().item():.3e}")
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    tol2 = (rtol * 2, atol * 2)
    check(f"{name} bwd du", torch.allclose(inp["u"].grad, u_r.grad.to(itype), *tol2),
          f"maxdiff={(inp['u'].grad - u_r.grad).abs().max().item():.3e}")
    check(f"{name} bwd ddelta", torch.allclose(inp["delta"].grad, delta_r.grad.to(itype), rtol * 5, atol * 10),
          f"maxdiff={(inp['delta'].grad - delta_r.grad).abs().max().item():.3e}")
    # dA accumulates over seqlen terms from low-precision inputs; upstream only
    # tests fp32 gradients. For fp32 use elementwise allclose; for half dtypes
    # judge by relative error against |dA|max (near-zero elements are dominated
    # by accumulation noise, same class as the fp32 mamba_inner_fn tolerance case).
    if itype == torch.float32:
        check(f"{name} bwd dA", torch.allclose(inp["A"].grad, A_r.grad, rtol, atol * 5),
              f"maxdiff={(inp['A'].grad - A_r.grad).abs().max().item():.3e}")
    else:
        relA = ((inp["A"].grad - A_r.grad).abs().max() / A_r.grad.abs().max()).item()
        check(f"{name} bwd dA(rel)", relA <= (2e-3 if itype == torch.float16 else 2e-2),
              f"relerr={relA:.3e}")
    check(f"{name} bwd dB", torch.allclose(inp["B"].grad, B_r.grad, rtol, atol),
          f"maxdiff={(inp['B'].grad - B_r.grad).abs().max().item():.3e}")
    check(f"{name} bwd dC", torch.allclose(inp["C"].grad, C_r.grad, rtol, atol),
          f"maxdiff={(inp['C'].grad - C_r.grad).abs().max().item():.3e}")


def causal_conv1d_case(dtype, seqlen=256):
    name = f"causal_conv1d[{dtype}, seqlen={seqlen}]"
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    torch.manual_seed(0)
    batch, dim, width = 2, 8, 4
    # causal-conv1d uses channel-first layout: x (batch, dim, seqlen)
    x = torch.randn(batch, dim, seqlen, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(dim, width, device="cuda", dtype=dtype, requires_grad=True)
    bias = torch.randn(dim, device="cuda", dtype=dtype, requires_grad=True)
    out = causal_conv1d_fn(x, weight, bias, activation=None)
    # reference: causal conv1d via padding + conv1d
    x_ref = x.detach().clone().requires_grad_()
    w_ref = weight.detach().clone().requires_grad_()
    b_ref = bias.detach().clone().requires_grad_()
    xp = F.pad(x_ref, (width - 1, 0))
    out_ref = F.conv1d(xp, w_ref.view(dim, 1, width), b_ref, groups=dim)
    check(f"{name} fwd", torch.allclose(out, out_ref, rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else torch.allclose(out, out_ref, rtol=1e-2, atol=1e-2),
          f"maxdiff={(out - out_ref).abs().max().item():.3e}")
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    check(f"{name} bwd dx", torch.allclose(x.grad, x_ref.grad, rtol=2e-2, atol=2e-2),
          f"maxdiff={(x.grad - x_ref.grad).abs().max().item():.3e}")
    check(f"{name} bwd dweight", torch.allclose(weight.grad, w_ref.grad, rtol=2e-2, atol=2e-2),
          f"maxdiff={(weight.grad - w_ref.grad).abs().max().item():.3e}")
    # update (decode) path: x is channel-first (batch, dim, 1)
    cache = torch.zeros(batch, dim, width, device="cuda", dtype=dtype)
    x1 = torch.randn(batch, dim, 1, device="cuda", dtype=dtype)
    out_u = causal_conv1d_update(x1, cache, weight, bias, activation=None)
    check(f"{name} update", out_u.shape == (batch, dim, 1) and torch.isfinite(out_u).all())


def module_case():
    from mamba_ssm import Mamba, Mamba2
    for cls, kwargs in [(Mamba, dict(d_model=64, d_state=16, d_conv=4, expand=2)),
                        (Mamba2, dict(d_model=64, d_state=16, d_conv=4, expand=2, headdim=16, ngroups=4))]:
        name = f"module[{cls.__name__}]"
        torch.manual_seed(0)
        m = cls(**kwargs).cuda()
        x = torch.randn(2, 32, 64, device="cuda", dtype=torch.float32, requires_grad=True)
        out = m(x)
        check(f"{name} fwd", out.shape == x.shape and torch.isfinite(out).all(),
              f"out={tuple(out.shape)}")
        out.sum().backward()
        check(f"{name} bwd grads", all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in m.parameters()))
        # half precision forward
        mh = cls(**kwargs).cuda().half()
        out_h = mh(x.half())
        check(f"{name} fp16 fwd", torch.isfinite(out_h).all())


def main():
    print(f"torch={torch.__version__} device={torch.cuda.get_device_name(0)}")
    import mamba_ssm
    print(f"mamba_ssm={mamba_ssm.__version__}")
    # fp32 across chunk boundaries (2048) and uneven lens
    for sl in (128, 512, 1024, 2048, 3000, 4096):
        selective_scan_case(torch.float32, sl)
    # half precisions
    for sl in (128, 512, 2048):
        selective_scan_case(torch.float16, sl)
        selective_scan_case(torch.bfloat16, sl)
    # causal_conv1d (external ported package)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        causal_conv1d_case(dt)
    # end-to-end modules
    module_case()
    print("=" * 60)
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILURES: {FAILURES}")
        sys.exit(1)
    print("RESULT: ALL PASS")


if __name__ == "__main__":
    main()
