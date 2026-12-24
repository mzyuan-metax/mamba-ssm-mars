# Forensic: selective_scan return_last_state with FIXED (non-variable) B/C.
# 已取证结论（上游语义，非移植缺陷）：is_variable_B=False 时 kernel 把 B 延迟到
# 输出侧（BC_val = B*C），scan 累积的是无 B 和，故 last_state = 真值 / B，
# stored * B 恢复参考态（fp64 取证偏差 ~1e-6）。本脚本直接调
# selective_scan_cuda.fwd 检查原始 x 缓冲的偶/奇槽位，并用 fp64 参考取证。
# 回归测试：test_ops_selective_scan.py::test_scan_last_state_fixed_b_upstream_semantics
# 运行条件：真机 Mars GPU、HPCC_PATH 已 export、CUDA_VISIBLE_DEVICES 指定卡。
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch
import torch.nn.functional as F

import selective_scan_cuda
from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

DEVICE = "cuda"


def ref_state_fp64(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                   delta_softplus=False):
    """fp64 loop reference returning (out, last_state).

    Runs on CPU as a platform-independent forensic oracle (it agreed
    bit-exactly with the GPU fp64 loop in cross-checks on this stack).
    """
    ud = u.cpu().double()
    dd = delta.cpu().double()
    if delta_bias is not None:
        dd = dd + delta_bias.cpu().double()[..., None]
    if delta_softplus:
        dd = F.softplus(dd)
    batch, dim, dstate = ud.shape[0], A.shape[0], A.shape[1]
    Ad = A.cpu().double()
    Bd, Cd = B.cpu().double(), C.cpu().double()
    x = torch.zeros(batch, dim, dstate, dtype=torch.float64)
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', dd, Ad))
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', dd, Bd, ud)
    else:
        deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', dd, Bd, ud)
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
    if z is not None:
        out = out * F.silu(z.cpu().double())
    return out.to(DEVICE), x.to(DEVICE)


def run_case(seqlen, fixed_BC=True, with_z=False, with_D=True, softplus=False,
             seed=0):
    torch.manual_seed(seed)
    batch, dim, dstate = 2, 4, 8
    A = -0.5 * torch.rand(dim, dstate, device=DEVICE)
    B = torch.randn(dim, dstate, device=DEVICE) if fixed_BC else \
        torch.randn(batch, dstate, seqlen, device=DEVICE)
    C = torch.randn(dim, dstate, device=DEVICE) if fixed_BC else \
        torch.randn(batch, dstate, seqlen, device=DEVICE)
    D = torch.randn(dim, device=DEVICE) if with_D else None
    z = torch.randn(batch, dim, seqlen, device=DEVICE) if with_z else None
    u = torch.randn(batch, dim, seqlen, device=DEVICE)
    delta = 0.5 * torch.rand(batch, dim, seqlen, device=DEVICE)

    out_ref, state_ref = ref_state_fp64(u, delta, A, B, C, D=D, z=z,
                                        delta_softplus=softplus)

    # mirror SelectiveScanFn: 3-D variable B/C -> (batch, 1, dstate, seqlen)
    from einops import rearrange
    if B.dim() == 3:
        B = rearrange(B, "b dstate l -> b 1 dstate l")
    if C.dim() == 3:
        C = rearrange(C, "b dstate l -> b 1 dstate l")
    out_k, x_k, *rest = selective_scan_cuda.fwd(
        u, delta, A, B, C, D, z, None, softplus)
    if with_z:
        out_k = rest[0]
    out_ref = out_ref.to(u.dtype)

    do = (out_k - out_ref).abs().max().item()
    state_odd = x_k[:, :, -1, 1::2]    # upstream extraction
    state_even = x_k[:, :, -1, 0::2]   # alternative slot
    d_odd = (state_odd - state_ref).abs().max().item()
    d_even = (state_even - state_ref).abs().max().item()
    tag = "fixed" if fixed_BC else "var  "
    extra = ""
    if fixed_BC:
        # Hypothesis: kernel defers fixed B to the output side (BC_val = B*C),
        # so the stored state is the B-less scan sum: stored = true_state / B.
        Bb = B if B.dim() == 2 else B[:, 0]   # (dim, dstate) or (batch, dstate, ...)
        if Bb.dim() == 2:
            reconstructed = state_odd * Bb[None]
            d_hyp = (reconstructed - state_ref).abs().max().item()
            extra = f" | hypothesis stored*B==ref diff={d_hyp:.3e}"
    print(f"seqlen={seqlen:5d} {tag} z={int(with_z)} D={int(with_D)} "
          f"sp={int(softplus)} | out_diff={do:.3e} | "
          f"state[odd  slot]_diff={d_odd:.3e} | "
          f"state[even slot]_diff={d_even:.3e}{extra}")


if __name__ == "__main__":
    print("== fixed B/C (suspect) ==")
    for seqlen in [64, 128, 512, 2048, 2049, 3000]:
        run_case(seqlen, fixed_BC=True)
    print("== variable B/C (control) ==")
    for seqlen in [64, 128, 512, 2048, 2049, 3000]:
        run_case(seqlen, fixed_BC=False)
    print("== fixed B/C feature variants ==")
    run_case(512, fixed_BC=True, with_z=True)
    run_case(512, fixed_BC=True, with_D=False)
    run_case(512, fixed_BC=True, softplus=True)
    run_case(2049, fixed_BC=True, with_z=True, softplus=True)
