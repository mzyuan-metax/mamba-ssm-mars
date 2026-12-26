#!/usr/bin/env python3
"""mamba-ssm-mars perf baseline (selective_scan fwd kernel latency).

Direct extension entry (selective_scan_cuda.fwd) bypasses the package __init__
chain (transformers-dependent generation utils); same kernel the interface
calls. Shapes = Mamba2-style conv-free scan config.
"""
import statistics
import time

import torch
import selective_scan_cuda as ss

b, dim, dstate, l = 1, 2048, 128, 2048
DT = torch.bfloat16
u = torch.randn(b, dim, l, device="cuda", dtype=DT)
delta = torch.rand(b, dim, l, device="cuda", dtype=DT) * 0.1 + 0.01
A = -torch.rand(dim, dstate, device="cuda", dtype=torch.float32) - 1.0
B = torch.randn(b, 1, dstate, l, device="cuda", dtype=DT)
C = torch.randn(b, 1, dstate, l, device="cuda", dtype=DT)
D = torch.randn(dim, device="cuda", dtype=torch.float32)

for _ in range(5):
    out = ss.fwd(u, delta, A, B, C, D, None, None, False)[0]
torch.cuda.synchronize()
ts = []
for _ in range(30):
    t0 = time.perf_counter()
    ss.fwd(u, delta, A, B, C, D, None, None, False)
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000)
print(f"fwd_ms_median={statistics.median(ts):.3f} runs={[round(t,3) for t in ts[:5]]}")
print(f"out_shape={tuple(out.shape)} finite={bool(torch.isfinite(out).all())}")
print("MAMBA_PERF_OK")
