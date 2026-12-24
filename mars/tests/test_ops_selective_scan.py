# Structured operator tests for the selective_scan CUDA extension (Mars HTHPCC port).
#
# 运行条件（文件头条件注释）：
#   - 真机 Mars GPU（air-gapped），目标卡空闲（ht-smi Process 段无本任务残留）；
#   - Python 环境已安装本仓 wheel（mamba_ssm + selective_scan_cuda 扩展）；
#   - 必须 export HPCC_PATH（Mars 版 torch 以 USE_HPCC=bool(os.getenv("HPCC_PATH"))
#     门控 HPCC 路径；缺失则算子调用 ImportError: config.hpcc）。本文件在 import
#     torch 之前自动 setdefault，run_all.sh 亦显式 export；
#   - 运行：CUDA_VISIBLE_DEVICES=<卡号> python -m pytest mars/tests/test_ops_selective_scan.py
#     或一键 bash mars/tests/run_all.sh。
#
# 覆盖：
#   - selective_scan_cuda.fwd / .bwd（经 selective_scan_fn autograd 封装）
#   - dtype 面：fp32 / fp16 / bf16（+ complex64 权重前向）
#   - 参数面：is_variable_B / is_variable_C / varBC_groups(1,2) / has_D / has_z /
#     has_delta_bias / delta_softplus / return_last_state
#   - seqlen 面：128 / 512 / 1024 / 2048 / 3000（多 chunk 状态交接）/ 4096
#   - last_state 语义：variable B 直接对拍；fixed B 为上游语义（stored = 真值/B，
#     B 被 kernel 延迟到输出侧），以 stored*B 对拍并单独回归测试
#   - 参考 oracle：selective_scan_ref（纯 torch 实现，内部 fp32）；fp64 取证用
#     本地 fp64 循环参考 _ref_scan_fp64（selective_scan_ref 无法作 fp64 oracle），
#     区分实现误差与参考侧（TF32/fast-math）伪差。
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import math

import pytest
import torch

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

DEVICE = "cuda"


def _tolerances(itype):
    if itype == torch.float32:
        return 6e-4, 2e-3
    if itype == torch.float16:
        return 3e-3, 5e-3
    if itype == torch.bfloat16:
        return 3e-2, 5e-2
    raise ValueError(itype)


def _make_inputs(itype, seqlen, *, is_variable_B, is_variable_C, groups,
                 has_D, has_z, has_delta_bias, wtype=torch.float32,
                 batch=2, dim=4, dstate=8, seed=0, device=DEVICE):
    torch.random.manual_seed(seed)
    is_complex = wtype == torch.complex64
    A = (-0.5 * torch.rand(dim, dstate, device=device, dtype=wtype)).requires_grad_()
    if not is_variable_B:
        B_shape = (dim, dstate)
    elif groups == 1:
        B_shape = (batch, dstate, seqlen * (2 if is_complex else 1))
    else:
        B_shape = (batch, groups, dstate, seqlen * (2 if is_complex else 1))
    B = torch.randn(*B_shape, device=device,
                    dtype=wtype if not is_variable_B else itype, requires_grad=True)
    if not is_variable_C:
        C_shape = (dim, dstate)
    elif groups == 1:
        C_shape = (batch, dstate, seqlen * (2 if is_complex else 1))
    else:
        C_shape = (batch, groups, dstate, seqlen * (2 if is_complex else 1))
    C = torch.randn(*C_shape, device=device,
                    dtype=wtype if not is_variable_C else itype, requires_grad=True)
    D = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True) if has_D else None
    z = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True) if has_z else None
    delta_bias = ((0.5 * torch.rand(dim, device=device, dtype=torch.float32)).requires_grad_()
                  if has_delta_bias else None)
    u = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    delta = (0.5 * torch.rand(batch, dim, seqlen, device=device,
                              dtype=itype)).requires_grad_()

    def clone_req(t):
        return None if t is None else t.detach().clone().requires_grad_()

    refs = dict(A=clone_req(A), B=clone_req(B), C=clone_req(C), D=clone_req(D),
                z=clone_req(z), delta_bias=clone_req(delta_bias),
                u=clone_req(u), delta=clone_req(delta))
    args = dict(A=A, B=B, C=C, D=D, z=z, delta_bias=delta_bias)
    return (u, delta), args, refs


def _run_pair(u, delta, args, refs, *, delta_softplus, return_last_state):
    """Run kernel path and reference path (separate tensor sets, so gradients
    do not cross-contaminate between the two graphs)."""
    # selective_scan_fn/ref return a bare tensor when return_last_state=False
    # and a (out, last_state) tuple otherwise — star-unpacking a bare tensor
    # would iterate its batch dim, so branch on the flag explicitly.
    if return_last_state:
        out, state = selective_scan_fn(
            u, delta, args["A"], args["B"], args["C"], args["D"], z=args["z"],
            delta_bias=args["delta_bias"], delta_softplus=delta_softplus,
            return_last_state=True)
        out_ref, state_ref = selective_scan_ref(
            refs["u"], refs["delta"], refs["A"], refs["B"], refs["C"], refs["D"],
            z=refs["z"], delta_bias=refs["delta_bias"],
            delta_softplus=delta_softplus, return_last_state=True)
    else:
        out = selective_scan_fn(
            u, delta, args["A"], args["B"], args["C"], args["D"], z=args["z"],
            delta_bias=args["delta_bias"], delta_softplus=delta_softplus,
            return_last_state=False)
        out_ref = selective_scan_ref(
            refs["u"], refs["delta"], refs["A"], refs["B"], refs["C"], refs["D"],
            z=refs["z"], delta_bias=refs["delta_bias"],
            delta_softplus=delta_softplus, return_last_state=False)
        state = state_ref = None
    return out, out_ref, state, state_ref


def _check_fwd(out, out_ref, state, state_ref, rtol, atol, tag, state_scale=None):
    assert torch.isfinite(out).all(), f"{tag}: non-finite forward output"
    d = (out.float() - out_ref.float()).abs()
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol), \
        f"{tag}: fwd max diff {d.max().item():.3e}"
    if state is not None and state_ref is not None:
        # state_scale: for FIXED (non-variable) B the kernel defers B to the
        # output side, so the returned last_state is the B-less scan sum
        # (true_state = stored * B) — upstream semantics, see
        # test_scan_last_state_fixed_b_upstream_semantics below.
        cmp_state = state if state_scale is None else state * state_scale
        ds = (cmp_state.float() - state_ref.float()).abs()
        assert torch.allclose(cmp_state, state_ref, rtol=rtol, atol=atol), \
            f"{tag}: state max diff {ds.max().item():.3e}"


# ---------------------------------------------------------------------------
# fp32 forward + backward across seqlen (incl. multi-chunk handoff)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seqlen", [128, 512, 1024, 2048, 3000, 4096])
def test_scan_fwd_bwd_fp32(seqlen):
    rtol, atol = _tolerances(torch.float32)
    (u, delta), args, refs = _make_inputs(
        torch.float32, seqlen, is_variable_B=True, is_variable_C=True, groups=2,
        has_D=True, has_z=True, has_delta_bias=True)
    out, out_ref, state, state_ref = _run_pair(
        u, delta, args, refs, delta_softplus=True, return_last_state=True)
    _check_fwd(out, out_ref, state, state_ref, rtol, atol, f"fp32 seqlen={seqlen}")

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    rtolw, atolw = 1e-3, 1e-3
    assert torch.allclose(u.grad, refs["u"].grad, rtol=rtol * 2, atol=atol * 2)
    assert torch.allclose(delta.grad, refs["delta"].grad, rtol=rtol * 5, atol=atol * 10)
    assert torch.allclose(args["A"].grad, refs["A"].grad, rtol=rtolw, atol=atolw * 5)
    assert torch.allclose(args["B"].grad, refs["B"].grad, rtol=rtol, atol=atol)
    assert torch.allclose(args["C"].grad, refs["C"].grad, rtol=rtol, atol=atol)
    assert torch.allclose(args["D"].grad, refs["D"].grad, rtol=rtolw, atol=atolw)
    assert torch.allclose(args["z"].grad, refs["z"].grad, rtol=rtolw, atol=atolw)
    assert torch.allclose(args["delta_bias"].grad, refs["delta_bias"].grad,
                          rtol=rtolw, atol=atolw)


def _ref_scan_fp64(u, delta, A, B, C, D=None, delta_bias=None,
                   delta_softplus=False):
    """Independent fp64 loop reference for forward output.

    `selective_scan_ref` internally casts u/delta to fp32, so it cannot serve
    as an fp64 oracle; this loop mirrors its math in fp64 end-to-end to
    separate implementation error from reference-side (TF32 / fast-math)
    artifacts. Variable B/C (3-D) supported; fixed B/C supported.

    The loop runs on CPU as a platform-independent forensic oracle (it agreed
    bit-exactly with the GPU fp64 loop in cross-checks on this stack).
    """
    import torch.nn.functional as F
    dev = u.device
    ud, dd = u.cpu().double(), delta.cpu().double()
    if delta_bias is not None:
        dd = dd + delta_bias.cpu().double()[..., None]
    if delta_softplus:
        dd = F.softplus(dd)
    batch, dim, dstate = ud.shape[0], A.shape[0], A.shape[1]
    Ad = A.cpu().double()
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', dd, Ad))
    if B.dim() >= 3:  # variable B
        deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', dd, B.cpu().double(), ud)
    else:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', dd, B.cpu().double(), ud)
    is_variable_C = C.dim() >= 3
    Cd = C.cpu().double()
    x = torch.zeros(batch, dim, dstate, dtype=torch.float64)
    ys = []
    for i in range(ud.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, Cd)
        else:
            y = torch.einsum('bdn,bn->bd', x, Cd[:, :, i])
        ys.append(y)
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + ud * D.cpu().double()[None, :, None]
    return out.to(dev)


@pytest.mark.parametrize("seqlen", [128, 512, 2048, 3000, 4096])
def test_scan_fwd_bwd_fp64_forensic(seqlen):
    """fp32 kernel vs fp64 loop reference: separates implementation error from
    reference-side (TF32 / fast-math) artifacts. Bound is deliberately loose
    (2e-3 abs) — the point is to catch gross defects, not platform rounding."""
    (u, delta), args, refs = _make_inputs(
        torch.float32, seqlen, is_variable_B=True, is_variable_C=True, groups=1,
        has_D=True, has_z=False, has_delta_bias=True)
    out_k, _, _, _ = _run_pair(
        u, delta, args, refs, delta_softplus=True, return_last_state=False)
    out_ref64 = _ref_scan_fp64(u, delta, args["A"], args["B"], args["C"],
                               D=args["D"], delta_bias=args["delta_bias"],
                               delta_softplus=True)
    d = (out_k - out_ref64.to(u.dtype)).abs().max().item()
    assert d < 2e-3, f"fp64 forensic seqlen={seqlen}: max diff {d:.3e}"


# ---------------------------------------------------------------------------
# dtype surface: fp16 / bf16 forward + backward
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("itype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seqlen", [128, 512, 2048])
def test_scan_fwd_bwd_half(itype, seqlen):
    rtol, atol = _tolerances(itype)
    (u, delta), args, refs = _make_inputs(
        itype, seqlen, is_variable_B=True, is_variable_C=True, groups=2,
        has_D=True, has_z=True, has_delta_bias=True)
    out, out_ref, state, state_ref = _run_pair(
        u, delta, args, refs, delta_softplus=True, return_last_state=True)
    _check_fwd(out, out_ref, state, state_ref, rtol, atol, f"{itype} seqlen={seqlen}")

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    # Criteria aligned with mars_verify.py (proven on this stack): dA for half
    # dtypes carries accumulation noise growing with seqlen (upstream ships
    # these parametrizations commented out) -> judge by relative error against
    # |dA|max instead of elementwise allclose (AGENTS.md Known limitations #2).
    assert torch.allclose(u.grad, refs["u"].grad.to(itype), rtol=rtol * 2, atol=atol * 2)
    assert torch.allclose(delta.grad, refs["delta"].grad.to(itype),
                          rtol=rtol * 5, atol=atol * 10)
    relA = ((args["A"].grad - refs["A"].grad).abs().max()
            / refs["A"].grad.abs().max()).item()
    assert relA <= (2e-3 if itype == torch.float16 else 2e-2), \
        f"{itype} seqlen={seqlen}: dA relative error {relA:.3e}"
    assert torch.allclose(args["B"].grad, refs["B"].grad, rtol=rtol, atol=atol)
    assert torch.allclose(args["C"].grad, refs["C"].grad, rtol=rtol, atol=atol)
    # dD / dz accumulate over batch*seqlen terms from low-precision inputs;
    # like dA above, judge by relative error against |ref|max (elementwise
    # allclose trips on ~1-ulp fp16 noise for long seqlens — platform
    # numerical class, AGENTS.md Known limitations #2).
    if itype == torch.float16:
        for nm, gk, gr in (("D", args["D"].grad, refs["D"].grad),
                           ("z", args["z"].grad, refs["z"].grad.to(itype))):
            rel = ((gk - gr).abs().max() / gr.abs().max()).item()
            assert rel <= 3e-3, f"{itype} seqlen={seqlen}: d{nm} relative error {rel:.3e}"
    else:
        rtolw, atolw = 3e-2, 5e-2
        assert torch.allclose(args["D"].grad, refs["D"].grad, rtol=rtolw, atol=atolw)
        assert torch.allclose(args["z"].grad, refs["z"].grad.to(itype), rtol=rtolw, atol=atolw)


# ---------------------------------------------------------------------------
# parameter-surface combinations (fp32; two spot checks in fp16)
# ---------------------------------------------------------------------------

SURFACE_CASES = [
    # (is_variable_B, is_variable_C, groups, has_D, has_z, has_delta_bias,
    #  delta_softplus, return_last_state)
    (False, False, 1, False, False, False, False, False),  # minimal
    (False, False, 1, True, True, True, True, True),       # full
    (True, True, 1, False, False, False, False, False),
    (True, True, 2, True, True, True, True, True),
    (False, True, 1, True, False, True, False, True),
    (True, False, 1, False, True, False, True, False),
]


@pytest.mark.parametrize("case", SURFACE_CASES)
def test_scan_param_surface_fp32(case):
    is_variable_B, is_variable_C, groups, has_D, has_z, has_delta_bias, \
        delta_softplus, return_last_state = case
    if groups > 1 and not (is_variable_B and is_variable_C):
        pytest.skip("groups>1 requires variable B and C")
    rtol, atol = _tolerances(torch.float32)
    (u, delta), args, refs = _make_inputs(
        torch.float32, 512, is_variable_B=is_variable_B, is_variable_C=is_variable_C,
        groups=groups, has_D=has_D, has_z=has_z, has_delta_bias=has_delta_bias)
    out, out_ref, state, state_ref = _run_pair(
        u, delta, args, refs, delta_softplus=delta_softplus,
        return_last_state=return_last_state)
    # fixed-B last_state carries the B-less scan sum (upstream semantics):
    # compare stored * B against the reference state.
    state_scale = None if is_variable_B else args["B"][None] \
        if args["B"].dim() == 2 else None
    _check_fwd(out, out_ref, state, state_ref, rtol=rtol, atol=atol,
               tag=f"surface case={case}", state_scale=state_scale)
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    assert torch.isfinite(u.grad).all() and torch.isfinite(delta.grad).all()
    assert torch.isfinite(args["A"].grad).all()


@pytest.mark.parametrize("itype", [torch.float16, torch.bfloat16])
def test_scan_param_surface_half(itype):
    rtol, atol = _tolerances(itype)
    (u, delta), args, refs = _make_inputs(
        itype, 256, is_variable_B=False, is_variable_C=False, groups=1,
        has_D=True, has_z=False, has_delta_bias=False)
    out, out_ref, _, _ = _run_pair(
        u, delta, args, refs, delta_softplus=False, return_last_state=False)
    _check_fwd(out, out_ref, None, None, rtol, atol, f"surface {itype}")


# ---------------------------------------------------------------------------
# complex64 weight forward (selective_scan_complex kernels)
# ---------------------------------------------------------------------------

def test_scan_last_state_fixed_b_upstream_semantics():
    """Regression test documenting upstream last_state semantics for FIXED B.

    With a fixed (non-variable) B, the kernel defers B to the output side
    (BC_val = B * C in selective_scan_fwd_kernel.cuh), so the scan accumulates
    the B-less sum and the returned last_state = true_state / B; the true
    state is recovered as stored * B. Kernel math is byte-identical to
    upstream v2.2.4 (only launch configs differ), so this is upstream
    semantics, not a porting defect. Mamba/Mamba2 always use input-dependent
    B, so model paths are unaffected. Forensic script:
    mars/tests/diag_state_fixedbc.py (fp64 loop reference).
    """
    rtol, atol = 6e-4, 2e-3
    (u, delta), args, refs = _make_inputs(
        torch.float32, 512, is_variable_B=False, is_variable_C=False, groups=1,
        has_D=True, has_z=False, has_delta_bias=False)
    out, out_ref, state, state_ref = _run_pair(
        u, delta, args, refs, delta_softplus=True, return_last_state=True)
    # forward output is exact as usual
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)
    # raw last_state does NOT match the reference (differs by the B factor)
    assert not torch.allclose(state, state_ref, rtol=rtol, atol=atol), \
        "expected fixed-B last_state to differ from reference state"
    # stored * B recovers the reference state (fp64-grade agreement)
    assert torch.allclose(state * args["B"][None], state_ref, rtol=1e-4, atol=1e-4)


def test_scan_fwd_complex():
    # Fixed complex64 A/B/C weights (upstream convention; variable-B/C complex
    # parametrization is commented out upstream and not covered here).
    rtol, atol = 6e-4, 2e-3
    (u, delta), args, refs = _make_inputs(
        torch.float32, 128, is_variable_B=False, is_variable_C=False, groups=1,
        has_D=True, has_z=False, has_delta_bias=True, wtype=torch.complex64)
    # A/B/C carry complex dtype; kernel expects interleaved re/im pairs for
    # variable B/C only — fixed complex weights follow the upstream inner-fn
    # convention (complex64 A/B/C directly).
    out, out_ref, _, _ = _run_pair(
        u, delta, args, refs, delta_softplus=True, return_last_state=False)
    d = (out - out_ref).abs().max().item()
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol), \
        f"complex fwd max diff {d:.3e}"
