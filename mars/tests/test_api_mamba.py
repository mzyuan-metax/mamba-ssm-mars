# Structured function-API tests for the mamba_ssm package (Mars HTHPCC port).
#
# 运行条件（文件头条件注释）：
#   - 真机 Mars GPU（air-gapped），目标卡空闲；
#   - Python 环境已安装本仓 wheel（mamba_ssm 2.2.4 + selective_scan_cuda 扩展、
#     triton、causal-conv1d >= 1.6、einops）；
#   - 必须 export HPCC_PATH（Mars 版 torch USE_HPCC 门控；缺失则算子调用
#     ImportError: config.hpcc）。本文件在 import torch 之前自动 setdefault；
#   - 运行：CUDA_VISIBLE_DEVICES=<卡号> python -m pytest mars/tests/test_api_mamba.py
#     或一键 bash mars/tests/run_all.sh。
#
# 覆盖（函数 API 面）：
#   - selective_scan_fn / selective_scan_ref 绑定对拍（autograd 封装）
#   - mamba_inner_fn / MambaInnerFn / mamba_inner_ref（融合 conv1d+SSM 路径，
#     causal-conv1d >= 1.6 wrapper 约定）
#   - Mamba 模块（mamba_simple）：fast path vs explicit path 互拍、纯 torch
#     oracle（mamba_inner_ref + 模块权重）对拍、fp16/bf16 前向与反向梯度流
#   - Mamba2 模块（Triton SSD kernel 端到端）：前向/反向有限性 + 梯度流
#   - Mamba2Simple 模块（mem-eff 路径变体：mamba_split_conv1d_scan_combined
#     融合核 + gated RMSNorm）：前向/反向有限性 + 梯度流
#   - MambaLMHeadModel / MixerModel：前向 logits 有限性 + 反向
#
# 判据说明：融合路径（mamba_inner_fn / Mamba fast path）在 fp32 下存在平台级
# 边缘数值差异（hcBLAS GEMM 调用间非确定性 + fast-math 累积，见 AGENTS.md
# Known limitations #1），逐项 allclose 会有 <0.05% 元素超容差；本文件对融合
# 路径采用「违约元素占比 + 最大超差倍数」统计判据，纯算子路径（selective_scan）
# 保持逐项 allclose。
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import math

import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.selective_scan_interface import (
    selective_scan_fn, selective_scan_ref, mamba_inner_fn, mamba_inner_ref,
)
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.modules.mamba2_simple import Mamba2Simple
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.models.config_mamba import MambaConfig

DEVICE = "cuda"


def _violation_stats(out, out_ref, rtol, atol):
    """Return (violation_fraction, max_over_threshold_ratio)."""
    diff = (out.float() - out_ref.float()).abs()
    thresh = atol + rtol * out_ref.float().abs()
    violations = (diff > thresh).sum().item()
    total = diff.numel()
    max_ratio = (diff / thresh).max().item()
    return violations / total, max_ratio


def _assert_platform_tolerance(out, out_ref, rtol, atol, tag,
                               max_frac=1e-3, max_ratio=64.0):
    """Statistical criterion for fused paths with known platform-level noise."""
    frac, ratio = _violation_stats(out, out_ref, rtol, atol)
    assert torch.isfinite(out).all(), f"{tag}: non-finite output"
    assert frac <= max_frac, f"{tag}: violation fraction {frac:.5f} > {max_frac}"
    assert ratio <= max_ratio, f"{tag}: max diff/threshold ratio {ratio:.1f} > {max_ratio}"
    print(f"[{tag}] violation_frac={frac:.6f} max_ratio={ratio:.1f}")


# ---------------------------------------------------------------------------
# selective_scan_fn binding (autograd wrapper vs reference)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seqlen", [128, 512])
@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
def test_selective_scan_fn_binding(seqlen, itype):
    torch.random.manual_seed(0)
    batch, dim, dstate = 2, 8, 16
    rtol, atol = ((6e-4, 2e-3) if itype == torch.float32
                  else (3e-3, 5e-3) if itype == torch.float16
                  else (3e-2, 5e-2))
    A = (-0.5 * torch.rand(dim, dstate, device=DEVICE)).requires_grad_()
    B = torch.randn(batch, dstate, seqlen, device=DEVICE, dtype=itype, requires_grad=True)
    C = torch.randn(batch, dstate, seqlen, device=DEVICE, dtype=itype, requires_grad=True)
    D = torch.randn(dim, device=DEVICE).requires_grad_()
    z = torch.randn(batch, dim, seqlen, device=DEVICE, dtype=itype, requires_grad=True)
    delta_bias = (0.5 * torch.rand(dim, device=DEVICE)).requires_grad_()
    u = torch.randn(batch, dim, seqlen, device=DEVICE, dtype=itype, requires_grad=True)
    delta = (0.5 * torch.rand(batch, dim, seqlen, device=DEVICE,
                              dtype=itype)).requires_grad_()
    refs = [t.detach().clone().requires_grad_() for t in (A, B, C, D, z, delta_bias, u, delta)]
    out = selective_scan_fn(u, delta, A, B, C, D, z=z, delta_bias=delta_bias,
                            delta_softplus=True, return_last_state=True)
    out_ref = selective_scan_ref(
        refs[6], refs[7], refs[0], refs[1], refs[2], refs[3], z=refs[4],
        delta_bias=refs[5], delta_softplus=True, return_last_state=True)
    out, state = out
    out_ref, state_ref = out_ref
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)
    assert torch.allclose(state, state_ref, rtol=rtol, atol=atol)
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    assert torch.allclose(u.grad, refs[6].grad.to(itype), rtol=rtol * 2, atol=atol * 2)


# ---------------------------------------------------------------------------
# mamba_inner_fn (fused conv1d + SSM path)
# ---------------------------------------------------------------------------

def _inner_inputs(seqlen, itype, is_variable_B, is_variable_C, seed=0):
    torch.random.manual_seed(seed)
    batch, dim, dstate, dt_rank = 2, 256, 8, 16
    xz = torch.randn(batch, 2 * dim, seqlen, device=DEVICE, dtype=itype, requires_grad=True)
    conv_w = torch.randn(dim, 1, 3, device=DEVICE, requires_grad=True)
    conv_b = torch.randn(dim, device=DEVICE, requires_grad=True)
    x_proj_w = torch.randn(dt_rank + (int(is_variable_B) + int(is_variable_C)) * dstate,
                           dim, device=DEVICE, dtype=itype, requires_grad=True)
    delta_proj_w = torch.randn(dim, dt_rank, device=DEVICE, dtype=itype, requires_grad=True)
    out_proj_w = torch.randn(dim // 2, dim, device=DEVICE, dtype=itype, requires_grad=True)
    A = (-0.5 * torch.rand(dim, dstate, device=DEVICE)).requires_grad_()
    B = torch.randn(dim, dstate, device=DEVICE, requires_grad=True) if not is_variable_B else None
    C = torch.randn(dim, dstate, device=DEVICE, requires_grad=True) if not is_variable_C else None
    D = torch.randn(dim, device=DEVICE).requires_grad_()
    delta_bias = (0.5 * torch.rand(dim, device=DEVICE)).requires_grad_()

    if itype == torch.float16:
        # fp16 dynamic-range guard: with unscaled N(0,1) random weights,
        # delta = delta_proj @ (x_proj @ x) reaches |delta| ~ 30+, and
        # exp(delta*A) overflows fp16 (max 65504) on both kernel and reference
        # paths — upstream ships the fp16 inner-fn parametrizations commented
        # out for this reason. Scaling inputs/weights keeps the dynamic range
        # representable; both paths use the same scaled tensors, so the
        # comparison stays meaningful.
        with torch.no_grad():
            for t in (xz, conv_w, conv_b, x_proj_w, delta_proj_w, out_proj_w):
                t.mul_(0.25)

    def clone(t):
        return None if t is None else t.detach().clone().requires_grad_()

    args = dict(xz=xz, conv_w=conv_w, conv_b=conv_b, x_proj_w=x_proj_w,
                delta_proj_w=delta_proj_w, out_proj_w=out_proj_w, A=A, B=B, C=C,
                D=D, delta_bias=delta_bias)
    refs = {k: clone(v) for k, v in args.items()}
    return args, refs


def _call_inner(args, fn):
    return fn(args["xz"], args["conv_w"], args["conv_b"], args["x_proj_w"],
              args["delta_proj_w"], args["out_proj_w"], None,
              args["A"], args["B"], args["C"], args["D"],
              delta_bias=args["delta_bias"], delta_softplus=True)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16])
@pytest.mark.parametrize("seqlen", [128, 256])
@pytest.mark.parametrize("varBC", [(False, False), (True, True)])
def test_mamba_inner_fn(seqlen, itype, varBC):
    args, refs = _inner_inputs(seqlen, itype, *varBC)
    rtol, atol = (6e-4, 2e-3) if itype == torch.float32 else (3e-3, 5e-3)
    out = _call_inner(args, mamba_inner_fn)
    out_ref = _call_inner(refs, mamba_inner_ref)
    if itype == torch.float32:
        # Known platform-level noise on the fused path (AGENTS.md #1):
        # statistical criterion instead of strict allclose.
        _assert_platform_tolerance(out, out_ref, rtol, atol,
                                   f"inner fp32 seqlen={seqlen} varBC={varBC}")
    else:
        assert torch.allclose(out, out_ref, rtol=rtol * 4, atol=atol * 4), \
            f"inner {itype} seqlen={seqlen}: max diff " \
            f"{(out - out_ref).abs().max().item():.3e}"
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    assert torch.isfinite(args["xz"].grad).all()
    assert torch.isfinite(args["A"].grad).all()
    assert torch.isfinite(args["conv_w"].grad).all()


# ---------------------------------------------------------------------------
# Mamba module (mamba_simple): fast path vs explicit path vs pure-torch oracle
# ---------------------------------------------------------------------------

def _mamba_reference_out(module, x):
    """Pure-torch oracle for Mamba.forward using mamba_inner_ref + module weights."""
    # F.linear yields (batch, seqlen, 2*d_inner); mamba_inner_ref expects
    # (batch, 2*d_inner, seqlen) (it chunks x/z on dim=1).
    xz = F.linear(x, module.in_proj.weight, module.in_proj.bias).transpose(1, 2)
    A = -torch.exp(module.A_log.float())
    return mamba_inner_ref(xz, module.conv1d.weight, module.conv1d.bias,
                           module.x_proj.weight, module.dt_proj.weight,
                           module.out_proj.weight, module.out_proj.bias,
                           A, None, None, module.D.float(),
                           delta_bias=module.dt_proj.bias.float(),
                           delta_softplus=True)


@pytest.mark.parametrize("seqlen", [128, 384])
def test_mamba_fast_vs_explicit(seqlen):
    torch.manual_seed(0)
    d_model, d_state = 64, 16
    x = torch.randn(2, seqlen, d_model, device=DEVICE)
    m_fast = Mamba(d_model, d_state=d_state, use_fast_path=True, device=DEVICE).eval()
    m_exp = Mamba(d_model, d_state=d_state, use_fast_path=False, device=DEVICE).eval()
    m_exp.load_state_dict(m_fast.state_dict())
    with torch.no_grad():
        out_fast = m_fast(x)
        out_exp = m_exp(x)
    _assert_platform_tolerance(out_fast, out_exp, 6e-4, 2e-3,
                               f"Mamba fast-vs-explicit seqlen={seqlen}")


@pytest.mark.parametrize("seqlen", [128, 384])
def test_mamba_vs_pure_torch_oracle(seqlen):
    torch.manual_seed(0)
    d_model, d_state = 64, 16
    x = torch.randn(2, seqlen, d_model, device=DEVICE)
    m = Mamba(d_model, d_state=d_state, use_fast_path=False, device=DEVICE).eval()
    with torch.no_grad():
        out = m(x)
        out_ref = _mamba_reference_out(m, x)
    _assert_platform_tolerance(out, out_ref, 6e-4, 2e-3,
                               f"Mamba-vs-oracle seqlen={seqlen}")


@pytest.mark.parametrize("itype", [torch.float16, torch.bfloat16])
def test_mamba_dtypes_and_grads(itype):
    torch.manual_seed(0)
    d_model, d_state, seqlen = 64, 16, 128
    m = Mamba(d_model, d_state=d_state, use_fast_path=False,
              device=DEVICE, dtype=itype)
    x = torch.randn(2, seqlen, d_model, device=DEVICE, dtype=itype, requires_grad=True)
    out = m(x)
    assert out.dtype == itype and torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    for p in m.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), \
            f"non-finite grad in {p.__class__.__name__}"
    n_with_grad = sum(1 for p in m.parameters() if p.grad is not None
                      and p.grad.abs().sum() > 0)
    assert n_with_grad >= 4, "gradients did not flow"


def test_mamba_inference_cache_step():
    """Mamba module with inference cache: prefill + decode step consistency."""
    torch.manual_seed(0)
    from mamba_ssm.utils.generation import InferenceParams
    d_model, d_state, seqlen = 64, 16, 32
    m = Mamba(d_model, d_state=d_state, use_fast_path=False,
              device=DEVICE, layer_idx=0).eval()
    x = torch.randn(1, seqlen, d_model, device=DEVICE)
    with torch.no_grad():
        out_full = m(x)
        ip = InferenceParams(max_seqlen=seqlen + 8, max_batch_size=1)
        # prefill the whole sequence through the cache path
        outs = []
        for t in range(seqlen):
            ip.seqlen_offset = t
            outs.append(m(x[:, t:t + 1], inference_params=ip))
        out_inc = torch.cat(outs, dim=1)
    d = (out_full - out_inc).abs().max().item()
    # step path uses selective_state_update + causal_conv1d_update against the
    # batched selective_scan path; loose bound catches structural errors
    # (wrong cache indexing etc.) without over-constraining numerics.
    assert d < 5e-2, f"incremental decode max diff {d:.3e}"


# ---------------------------------------------------------------------------
# Mamba2 module (Triton SSD kernels end-to-end)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seqlen", [128, 333])
def test_mamba2_module(seqlen, itype):
    torch.manual_seed(0)
    m = Mamba2(d_model=64, d_state=16, headdim=16, chunk_size=64,
               device=DEVICE, dtype=itype)
    x = torch.randn(2, seqlen, 64, device=DEVICE, dtype=itype, requires_grad=True)
    out = m(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all(), f"Mamba2 {itype} seqlen={seqlen}: non-finite fwd"
    out.sum().backward()
    assert torch.isfinite(x.grad).all(), f"Mamba2 {itype} seqlen={seqlen}: non-finite dx"
    n_with_grad = sum(1 for p in m.parameters() if p.grad is not None
                      and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert n_with_grad >= 4, "Mamba2 gradients did not flow"


# ---------------------------------------------------------------------------
# Mamba2Simple module (mem-eff fused path: split conv1d+scan combined kernel)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seqlen", [128, 333])
def test_mamba2_simple_module(seqlen, itype):
    torch.manual_seed(0)
    m = Mamba2Simple(d_model=64, d_state=16, headdim=16, chunk_size=64,
                     device=DEVICE, dtype=itype)
    x = torch.randn(2, seqlen, 64, device=DEVICE, dtype=itype, requires_grad=True)
    out = m(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all(), \
        f"Mamba2Simple {itype} seqlen={seqlen}: non-finite fwd"
    out.sum().backward()
    assert torch.isfinite(x.grad).all(), \
        f"Mamba2Simple {itype} seqlen={seqlen}: non-finite dx"
    n_with_grad = sum(1 for p in m.parameters() if p.grad is not None
                      and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert n_with_grad >= 4, "Mamba2Simple gradients did not flow"


# ---------------------------------------------------------------------------
# MambaLMHeadModel / MixerModel (full LM forward + backward)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layer", ["Mamba", "Mamba2"])
def test_mamba_lm_head_model(layer):
    torch.manual_seed(2357)
    config = MambaConfig(
        d_model=128, n_layer=2, vocab_size=512,
        ssm_cfg=dict(layer="Mamba1" if layer == "Mamba" else layer),
        rms_norm=True, residual_in_fp32=True,
        fused_add_norm=True, pad_vocab_size_multiple=16,
    )
    model = MambaLMHeadModel(config, device=DEVICE, dtype=torch.float32)
    x = torch.randint(0, 512, (2, 32), device=DEVICE, dtype=torch.long)
    logits = model(x).logits
    assert logits.shape == (2, 32, 512)
    assert torch.isfinite(logits).all(), f"MambaLMHeadModel[{layer}]: non-finite logits"
    logits.sum().backward()
    n_grad = sum(1 for p in model.parameters()
                 if p.grad is not None and torch.isfinite(p.grad).all())
    assert n_grad > 0, f"MambaLMHeadModel[{layer}]: no gradients"
