# mamba-ssm-mars

## 1. 概述

mamba-ssm 提供 Mamba / Mamba-2 选择性状态空间序列建模（Linear-Time Sequence Modeling with Selective State Spaces），以线性时间的状态空间层替代注意力机制处理长序列。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 mamba-ssm 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的工具链级适配（含 64-lane warp 启动配置与 Triton autotune 适配），并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[state-spaces/mamba](https://github.com/state-spaces/mamba)（Apache-2.0）。
> 版本线、发布标识与验证基线见 [AGENTS.md](AGENTS.md) 与 tags。

**版本**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.2.4 | 当前基线：selective_scan CUDA 算子 + Mamba/Mamba2 模块 + LM 生成，真卡验证通过 |

## 2. 特性

**支持**：
- selective_scan CUDA 算子（fp32/fp16/bf16，前向与反向；complex64 权重前向）
- Mamba / Mamba2 模块（含 Triton SSD kernel、gated layer norm，64-lane warp autotune 适配）
- 融合 MambaInnerFn 路径（causal-conv1d 新 API 约定已适配，输出与 Python API 路径逐位一致）
- 完整 LM 生成（MambaLMHeadModel，含 CUDA graph 路径）
- triton 声明为运行期硬依赖（hcTriton 后端）

**不支持 / 已知限制**：
- 融合 MambaInnerFn 路径在 fp32 逐项 allclose 下存在边缘数值差异（平台 GEMM 非确定性与 fast-math 累积所致，非移植缺陷；根因分析见 AGENTS.md）
- fp16/bf16 `dA` 梯度绝对误差随 seqlen 增长（相对误差可控；扩展验证脚本以相对误差界覆盖）
- Triton SSD varlen bf16 大批量下单配置略超容差（与上同精度类别）
- complex 权重的 variable B/C 参数面（上游测试即注释未启用）
- HF hub 模型加载（`mamba_ssm/utils/hf.py`，依赖在线模型仓库，离线环境不可用）
- ROCm 代码路径为上游遗留代码，本栈未使用

## 3. 功能

**核心功能**：
- selective_scan 前向/反向 CUDA 算子：SSM 离散化扫描核（Mamba-1），支持输入相关 B/C、分组、D 跳连、z 门控、delta 偏置/softplus、末态返回
- 融合 Mamba 块路径（MambaInnerFn）：in_proj → causal conv1d → SSM scan → out_proj 单层融合
- Mamba / Mamba2 模块与 MambaLMHeadModel 完整 LM（训练前向/反向 + 推理缓存解码 + 生成）
- Triton 辅助算子：layer norm（含 gated/RMS 变体）、selective state update、SwiGLU、SSD chunk scan/state/combined kernel

**测试覆盖情况**（清单见 [mars/reports/](mars/reports/)，测试代码一键运行 `bash mars/tests/run_all.sh`）：

| 类别 | 覆盖率结论 |
|---|---|
| 算子 | 已验证算子入口 19/19（CUDA selective_scan fwd/bwd 2 + Triton 14 + causal_conv1d 3）；selective_scan dtype/参数面/seqlen 全矩阵通过（明细见 mars/reports/ops-coverage.md） |
| 函数 API | 对外函数/模块 API 21/22 支持（95%；唯一不支持项为 HF hub 加载——依赖在线模型仓库，离线不可用；明细见 mars/reports/api-coverage.md） |

（本项目为算子库 + Python API，无 CLI/服务/Web 界面，其余类别不涉及。）

## 4. 提示词

环境检测 → 编译 → 安装 → 验证 → Demo 全流程的可复制提示词（精简版）：

```text
在 Mars HTHPCC 真机上编译验证 mamba-ssm-mars：
1. export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc，PATH 加入 cu-bridge 与 SDK bin
2. bash mars/scripts/install_deps.sh <wheelhouse目录>   # 离线依赖安装
3. MAMBA_FORCE_BUILD=TRUE MAMBA_LOCAL_VERSION=mars3.10.2.6torch2.13 python setup.py bdist_wheel -d dist
4. pip install dist/mamba_ssm-*.whl
5. export HPCC_PATH=/opt/hpcc; CUDA_VISIBLE_DEVICES=<空闲卡> bash mars/tests/run_all.sh
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

前置条件：HPCC SDK + cu-bridge 编译器包装（`nvcc→cucc→htcc`）+ hpcc 平台 torch；`MAMBA_FORCE_BUILD=TRUE` 禁止从上游拉取预编译 wheel；运行需 triton（硬依赖）与 causal-conv1d（融合路径）。

```bash
MAMBA_FORCE_BUILD=TRUE python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
export HPCC_PATH=/opt/hpcc                       # 运行门槛（torch USE_HPCC 门控）
CUDA_VISIBLE_DEVICES=<空闲卡号> bash mars/tests/run_all.sh   # 一键全量门禁
```

分步：`python -m pytest tests/`（上游门禁）、`python -m pytest mars/tests/`（结构化验证）、`python mars/tests/mars_verify.py`（扩展验证）。测试条件：Mars GPU 真卡、目标卡空闲；selective_scan/SSM 算子精度与 fp32/fp64 参考一致、causal-conv1d 与参考逐位一致、完整 LM 生成通过；逐项测试数据见 [AGENTS.md](AGENTS.md) 与 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```python
import torch
from mamba_ssm import Mamba, Mamba2   # CUDA 算子：selective_scan_cuda

m = Mamba(d_model=64, d_state=16, device="cuda")
y = m(torch.randn(2, 128, 64, device="cuda"))
```

- Demo 案例：`tests/test_generation.py`（完整 LM 生成，MambaLMHeadModel）；生成基准脚本 `benchmarks/benchmark_generation_mamba_simple.py`
- 模型：Mamba / Mamba-2 模块级与 LM 生成已验证
- 算子性能：无专门基准数据；精度与验证数据见 [AGENTS.md](AGENTS.md)

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（本仓验证基线，含 cu-bridge 工具链与 htgpu_llvm）；驱动为配套 Mars 驱动
- **关键依赖**（精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)，安装脚本 [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | mars 栈构建 | hpcc 平台 PyTorch（离线 wheelhouse 分发） |
| triton | mars 栈构建 | hcTriton 后端（运行期硬依赖） |
| [causal-conv1d-mars](https://github.com/mzyuan-metax/causal-conv1d-mars) | 1.7.0 | 融合 MambaInnerFn 路径（≥ 1.6 API 约定） |
| einops | 0.8.2 | 张量重排 |
| transformers | 4.38.2 | LM 生成路径 |
| pytest | 9.2.0 | 测试 |

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，上游 state-spaces/mamba 许可）。若对您的研究有帮助，请引用原始工作：

- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — Albert Gu\*, Tri Dao\*（[paper](https://arxiv.org/abs/2312.00752)）
- **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** — Tri Dao\*, Albert Gu\*（[paper](https://arxiv.org/abs/2405.21060)）

## 免责声明 / Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
