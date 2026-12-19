# mamba-ssm-mars

## 概述

mamba-ssm 提供 Mamba / Mamba-2 选择性状态空间序列建模（Linear-Time Sequence Modeling with Selective State Spaces），以线性时间的状态空间层替代注意力机制处理长序列。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 mamba-ssm 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的工具链级适配（含 64-lane warp 启动配置与 Triton autotune 适配），并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[state-spaces/mamba](https://github.com/state-spaces/mamba)（Apache-2.0）。
> **Mars 版本**：`mamba-ssm2.2.4-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- selective_scan CUDA 算子（fp32/fp16/bf16，前向与反向）
- Mamba / Mamba2 模块（含 Triton SSD kernel、gated layer norm，64-lane warp autotune 适配）
- 融合 MambaInnerFn 路径（causal-conv1d 新 API 约定已适配，输出与 Python API 路径逐位一致）
- 完整 LM 生成（MambaLMHeadModel）
- triton 声明为运行期硬依赖（hcTriton 后端）

**不支持 / 已知限制**：
- 融合 MambaInnerFn 路径在 fp32 allclose 下存在边缘数值差异（平台 GEMM 非确定性与 fast-math 累积所致，非移植缺陷；根因分析见 AGENTS.md）
- fp16/bf16 `dA` 梯度绝对误差随 seqlen 增长（相对误差可控；`mars_verify.py` 以相对误差界覆盖）
- Triton SSD varlen bf16 大批量下单配置略超容差（与上同精度类别）
- ROCm 代码路径为上游遗留代码，本栈未使用

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.2.4 | 当前基线：selective_scan + Mamba/Mamba2 模块 + LM 生成，真卡验证通过 |

## 编译

前置条件：HPCC SDK + cu-bridge 编译器包装（`nvcc→cucc→htcc`）+ hpcc 平台 torch；`MAMBA_FORCE_BUILD=TRUE` 禁止从上游拉取预编译 wheel；运行需 triton（硬依赖）与 causal-conv1d（融合路径）。

```bash
MAMBA_FORCE_BUILD=TRUE python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/ops/test_selective_scan.py
python mars_verify.py                                        # 全量算子验证脚本（本仓新增）
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_generation.py
```

测试条件：Mars GPU 真卡；selective_scan/SSM 算子精度与 fp32 参考一致、causal-conv1d 与参考逐位一致、完整 LM 生成通过；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import torch
from mamba_ssm import Mamba, Mamba2   # CUDA 算子：selective_scan_cuda
```

- Demo 案例：`tests/test_generation.py`（完整 LM 生成，MambaLMHeadModel）；生成基准脚本 `benchmarks/benchmark_generation_mamba_simple.py`
- 模型：Mamba / Mamba-2 模块级与 LM 生成已验证
- 算子性能：无专门基准数据；精度与验证数据见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，上游 state-spaces/mamba 许可）。若对您的研究有帮助，请引用原始工作：

- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — Albert Gu\*, Tri Dao\*（[paper](https://arxiv.org/abs/2312.00752)）
- **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** — Tri Dao\*, Albert Gu\*（[paper](https://arxiv.org/abs/2405.21060)）

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
