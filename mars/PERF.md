# PERF — mamba-ssm-mars 性能台账（2026-12-26 优化轮 #15）

> 方法：`mars/benchmarks/mars_perf.py`（selective_scan_cuda.fwd 直载入口——绕过包
> __init__ 的 transformers 依赖链；接口 wrapper 同核）。真机：Mars GPU0 pin，fa-venv。
> 形状 = Mamba2 风格：b=1, dim=2048, dstate=128, seqlen=2048, bf16（A 负/delta 正
> 语义口径）。

## 基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| selective_scan fwd 时延中位 | **2.608 ms**（runs 2.727→2.628 收敛） |
| 输出 | shape (1,2048,2048)，finite=True |

## 解读与优化结论

1. 2.6 ms 级 = scan 序列依赖核（dstate=128 × dim=2048 × l=2048 逐状态递推）——
   计算/访存混合，时延对 seqlen 线性敏感（复跑时以 l 扫描补 roofline 面）。
2. 直载入口口径入档：包 __init__ 链（transformers generation utils）为离线环境
   负担——性能/内核面验证走 selective_scan_cuda 直载（与功能门禁互补）。
3. 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`
   （需 torch/lib 在 LD_LIBRARY_PATH；.so 自 build 树拷入 site-packages 口径）。
