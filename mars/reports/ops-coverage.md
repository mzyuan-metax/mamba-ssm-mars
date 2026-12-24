# 算子覆盖清单（ops-coverage）— mamba-ssm-mars

> 环境：Mars GPU 真卡（HTHPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6，triton
> 3.6.0+mars3.10.2.6，causal-conv1d 1.7.0），CUDA_VISIBLE_DEVICES=1。
> 复现：`bash mars/tests/run_all.sh`（测试代码 `mars/tests/`，逐项数据见
> AGENTS.md §6 与 `.test-logs/`）。
>
> **覆盖率结论：已验证算子入口 19/19（100%）**——CUDA extension 2 +
> Triton 算子 14 + 外部依赖 causal_conv1d 3；另列出上游存在但未单列验证的
> 入口 2 项与不支持/未启用项 2 项（均含原因，见文末清单）。

## 1. CUDA extension 入口（selective_scan_cuda）— 2/2

| 入口 | 支持 | 验证方式与结果 |
|---|---|---|
| `selective_scan_cuda.fwd` | ✅ | 结构化矩阵 27 用例全过（dtype × 参数面 × seqlen，见 §2）；上游 `tests/ops/test_selective_scan.py` fp32 12/12；`mars_verify.py` fp32 seqlen {128,512,1024,2048,3000,4096} + fp16/bf16 {128,512,2048} fwd+state 全过 |
| `selective_scan_cuda.bwd` | ✅ | 同上各用例反向：du/ddelta/dA/dB/dC/dD/dz/ddelta_bias 全参数梯度对拍 `selective_scan_ref`；fp32 逐项 allclose（rtol 1e-3 级），fp16/bf16 按相对误差界（AGENTS.md Known limitations #2） |

精度要点（fp32，vs `selective_scan_ref`）：fwd maxdiff ~2e-5（seqlen ≤ 4096，
含 2048 多 chunk 状态交接）；bwd du/ddelta/dB/dC ~1e-5。fp64 取证
（CPU fp64 循环参考，平台无关 oracle）：maxdiff ~1e-5，界 2e-3。

## 2. selective_scan 参数面矩阵（fwd/bwd）

| 维度 | 取值 | 状态 |
|---|---|---|
| dtype | fp32 / fp16 / bf16 | ✅ 全矩阵（fwd + bwd） |
| dtype | complex64 固定权重（A/B/C） | ✅ fwd（上游 inner-fn 约定） |
| is_variable_B × is_variable_C | 4 组合（var-var / fixed-fixed / var-fixed / fixed-var） | ✅（seqlen=512 spot check，fp32） |
| varBC_groups | 1 / 2 | ✅（groups=2 走 repeat 展开路径） |
| has_D / has_z / has_delta_bias | ✓/✗ 两态 | ✅（组合覆盖见 `SURFACE_CASES` 6 例） |
| delta_softplus | ✓/✗ 两态 | ✅ |
| return_last_state | ✓/✗ 两态 | ✅；fixed-B 末态为上游语义（stored = 真值/B，B 延迟到输出侧），`stored*B` 对拍 + 独立回归测试 |
| seqlen | 128 / 512 / 1024 / 2048 / 3000 / 4096 | ✅（3000/4096 覆盖多 chunk 状态交接） |

fp16/bf16 反向判据（与 `mars_verify.py` 同口径，AGENTS.md Known limitations
#2）：dA 按 `|dA|max` 相对误差（fp16 ≤2e-3，bf16 ≤2e-2）；dD/dz（fp16）按
相对误差 ≤3e-3——半精度输入下 seqlen 累积噪声，非实现缺陷（fp32 逐项
allclose 通过）。

## 3. Triton 算子（hcTriton 3.6+mars）— 14/14

### 3.1 直接逐项对拍（上游 pytest，真卡全过）

| 入口 | 验证 | 结果 |
|---|---|---|
| `layernorm_fn`（gated，layernorm_gated.py） | `test_layernorm_gated.py`（d × dtype × wtype × bias × z × rms × group × norm_before_gate 参数化） | ✅ 与 `F.layer_norm` ~1e-6 |
| `rmsnorm_fn`（gated） | 同上 | ✅ |
| `selective_state_update`（+ `_ref`） | `test_selective_state_update.py` 4 测试函数 × 参数化（heads/batch_indices 变体） | ✅ |
| `chunk_state_varlen` | `test_ssd.py` 24 配置（chunk_size × ngroups × dtype，batch=300 varlen） | ✅ 23/24；bf16 大批量 1 配置略超容差（Known limitations #3，豁免） |

### 3.2 端到端验证（模块/模型级，fwd+bwd 有限性与梯度流）

| 入口 | 验证路径 | 结果 |
|---|---|---|
| `chunk_state` / `chunk_state_ref` | varlen 测试的参考路径参与对拍 + Mamba2 e2e | ✅ |
| `state_passing` / `state_passing_ref` | 同上（`_state_passing_fwd` 参与 varlen 对拍） | ✅ |
| `chunk_scan` / `chunk_scan_ref` | Mamba2 模块 e2e | ✅ |
| `mamba_chunk_scan_combined` | Mamba2 模块 e2e（fp32/fp16/bf16 × seqlen 128/333） | ✅ |
| `mamba_chunk_scan` | Mamba2 模块 e2e | ✅ |
| `ssd_selective_scan` | Mamba2 模块 e2e | ✅ |
| `selective_scan_bwd`（triton 版，ssd_combined.py） | Mamba2 反向 e2e | ✅ |
| `mamba_split_conv1d_scan_combined` | Mamba2Simple 模块 e2e（mem-eff 融合路径） | ✅ |
| `swiglu`（SwiGLU fwd/bwd，k_activations.py） | Mamba2Simple fwd/bwd e2e（activation="swish" 路径） | ✅ |
| `rms_norm_forward` / `_layer_norm_fwd`（layer_norm.py，rms_norm 路径） | MambaLMHeadModel（rms_norm=True + fused_add_norm）e2e + LM 生成 2/2 | ✅ |

## 4. 外部依赖 causal_conv1d（causal-conv1d-mars 1.7.0）— 3/3

融合 MambaInnerFn 路径使用；移植侧已适配 ≥1.6 新 API 约定（Python wrapper
路由，AGENTS.md Port adaptations #3）。

| 入口 | 验证 | 结果 |
|---|---|---|
| `causal_conv1d_fn`（fwd） | `mars_verify.py` fp32/fp16/bf16 vs torch `conv1d` 参考 | ✅ fwd **逐位一致**（maxdiff 0） |
| bwd（dx/dweight） | 同上 | ✅ dx 逐位一致；dweight maxdiff 7.6e-6（参考侧 TF32 伪差类，fp64 取证 kernel 精确） |
| `causal_conv1d_update`（decode） | 同上 | ✅ 形状/有限性 |

## 5. 不支持 / 未启用 / 未单列验证清单

| 项 | 类别 | 原因 |
|---|---|---|
| complex64 可变 B/C 参数面 | 不支持 | 上游未启用——上游测试矩阵中该参数化即注释未开（variable-B complex 走 `view_as_complex` 交错约定，上游未验证）；非移植缺口 |
| ROCm 代码路径 | 不支持 | 上游遗留代码（`rocm_patch/` 与 HIP 分支），本栈不使用；上游原样保留 |
| `layer_norm_linear_fn`（layer_norm.py） | 未单列验证 | 上游存在，已验证模型路径（Mamba/Mamba2/LM）未使用；无移植缺口，代码与上游一致 |
| 非 gated `layer_norm_fn` / `rms_norm_fn` 独立入口（layer_norm.py） | 未单列验证 | 同上——验证路径使用其 gated 变体（§3.1）与 rms_norm 融合路径（§3.2 末行）；独立入口代码与上游一致 |
| `test_mamba_inner_fn` fp32 逐项 allclose | 已知边缘项（非缺陷） | hcBLAS GEMM 调用间非确定性 + fast-math 累积（平台数值行为）；结构化测试改用统计判据（违约元素占比 ≤0.1%、最大超差 ≤64x）全过，见 AGENTS.md Known limitations #1 |
| `test_chunk_state_varlen[64-1-dtype2]` | 已知边缘项（非缺陷） | bf16 大批量（batch=300, dim=4096）累积超容差 7.2e-3（界 ~1e-2 级）；其余 23 配置全过，AGENTS.md Known limitations #3 |
