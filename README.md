# mamba-ssm-mars

[中文版](README_CN.md)

## 1. Overview

mamba-ssm provides Mamba / Mamba-2 selective state-space sequence modeling
(Linear-Time Sequence Modeling with Selective State Spaces), replacing
attention with linear-time state-space layers for long sequences.

This repository is its source port to the Mars HTHPCC (hpcc) stack:

1. The algorithm and Python interface are kept intact.
2. Toolchain-level adaptations: `htcc` compiler + `cu-bridge` CUDA compatibility layer, including 64-lane warp launch configurations and Triton autotune adaptations.
3. Fully compiled and functionally verified on real Mars GPUs.

> Upstream: [state-spaces/mamba](https://github.com/state-spaces/mamba) (Apache-2.0).
> Version line, release identifiers and verification baselines: see [AGENTS.md](AGENTS.md) and tags.

### Version

| Branch | Version | Highlights |
|---|---|---|
| `main` | 2.2.4 | Current baseline: selective_scan CUDA ops + Mamba/Mamba2 modules + LM generation, verified on real hardware |

## 2. Features

**Supported**:

1. selective_scan CUDA ops (fp32/fp16/bf16, forward & backward; complex64-weight forward)
2. Mamba / Mamba2 modules (Triton SSD kernels, gated layer norm, 64-lane warp autotune adaptation)
3. Fused MambaInnerFn path (causal-conv1d >= 1.6 API convention adapted; output bit-exact vs the Python API path)
4. Full LM generation (MambaLMHeadModel, incl. CUDA-graph path)
5. triton declared as a hard runtime dependency (hcTriton backend)

**Not supported / known limitations**:

1. Fused MambaInnerFn path: marginal fp32 allclose differences (platform GEMM nondeterminism + fast-math accumulation; not a porting defect; root-cause analysis in AGENTS.md)
2. fp16/bf16 `dA` gradients: absolute error grows with seqlen (relative error bounded; the extended suite judges them by relative-error bounds)
3. Triton SSD varlen bf16: one large-batch configuration slightly over tolerance (same precision class as above)
4. complex-weight variable B/C parameter surface (commented out in the upstream tests as well)
5. HF hub model loading (`mamba_ssm/utils/hf.py`; needs the online model repo, unavailable offline)
6. ROCm code paths are upstream legacy code, unused on this stack

## 3. Functionality

**Core functionality**:

1. selective_scan forward/backward CUDA op: SSM discretized scan kernel (Mamba-1) — input-dependent B/C, groups, D skip, z gating, delta bias/softplus, last-state return
2. Fused Mamba block path (MambaInnerFn): in_proj → causal conv1d → SSM scan → out_proj in a single layer
3. Mamba / Mamba2 modules and MambaLMHeadModel LM (training fwd/bwd + cached inference decoding + generation)
4. Triton helper ops: layer norm (incl. gated/RMS variants), selective state update, SwiGLU, SSD chunk scan/state/combined kernels

**Test coverage** (lists in [mars/reports/](mars/reports/); one-click run: `bash mars/tests/run_all.sh`):

| Category | Coverage | List |
|---|---|---|
| Operators | 19/19 verified op entries (100%): CUDA selective_scan fwd/bwd 2 + Triton 14 + causal_conv1d 3; dtype/parameter/seqlen full matrix passed | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 21/22 supported (95%); the single unsupported entry is HF hub loading (needs the online model repo, unavailable offline) | [api-coverage.md](mars/reports/api-coverage.md) |

## 4. Prompt

Copyable prompt (concise) covering environment detection → build → install → verify → demo:

```text
Build and verify mamba-ssm-mars on a Mars HTHPCC real-card machine:
1. export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc; add cu-bridge and SDK bin to PATH
2. bash mars/scripts/install_deps.sh <wheelhouse-dir>   # offline dependency install
3. MAMBA_FORCE_BUILD=TRUE python setup.py bdist_wheel -d dist
4. pip install dist/mamba_ssm-*.whl
5. export HPCC_PATH=/opt/hpcc; CUDA_VISIBLE_DEVICES=<free-card> bash mars/tests/run_all.sh
```

Version identifier (optional build stamp): see [AGENTS.md](AGENTS.md) §1.
Full version and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

Prerequisite: HPCC SDK + cu-bridge compiler wrappers (`nvcc→cucc→htcc`) + hpcc-platform torch; `MAMBA_FORCE_BUILD=TRUE` blocks the upstream prebuilt-wheel download.

```bash
MAMBA_FORCE_BUILD=TRUE python setup.py bdist_wheel -d dist
```

Full build environment, dependencies and real-machine notes: [AGENTS.md](AGENTS.md).

## 6. Verification

```bash
export HPCC_PATH=/opt/hpcc                       # runtime gate (torch USE_HPCC gating)
CUDA_VISIBLE_DEVICES=<free-card> bash mars/tests/run_all.sh   # one-click full gate
```

Detailed test conditions and per-item data: [AGENTS.md](AGENTS.md) and [mars/reports/](mars/reports/).

## 7. Running (Demo)

```python
import torch
from mamba_ssm import Mamba, Mamba2   # CUDA ops: selective_scan_cuda

m = Mamba(d_model=64, d_state=16, device="cuda")
y = m(torch.randn(2, 128, 64, device="cuda"))
```

1. Demo cases: `tests/test_generation.py` (full LM generation, MambaLMHeadModel); benchmark script `benchmarks/benchmark_generation_mamba_simple.py`
2. Models: Mamba / Mamba-2 module-level and LM generation verified
3. Op performance baseline: [mars/PERF.md](mars/PERF.md)

## 8. Requirements

1. **Hardware**: Mars GPU
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (this repo's verification baseline, incl. cu-bridge toolchain and htgpu_llvm); matching Mars driver required
3. **Key dependencies** (exact pins in [mars/requirements.txt](mars/requirements.txt); installer [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)):

| Dependency | Version | Notes |
|---|---|---|
| torch | mars-stack build | PyTorch for the hpcc platform (offline wheelhouse distribution) |
| triton | mars-stack build | hcTriton backend (hard runtime dependency) |
| [causal-conv1d-mars](https://github.com/mzyuan-metax/causal-conv1d-mars) | 1.7.0 | Fused MambaInnerFn path (>= 1.6 API convention) |
| einops | 0.8.2 | Tensor rearrangement |
| transformers | 4.38.2 | LM generation path |
| pytest | 9.2.0 | Testing |

## 9. Release Status

Each version ships as a tag with prebuilt wheel assets attached; see the [Releases](../../releases) page (current: `v2.2.4`).
License and citation: [LICENSE](LICENSE) (Apache-2.0, upstream state-spaces/mamba license). If this work helps your research, please cite the original papers:

1. **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — Albert Gu\*, Tri Dao\* ([paper](https://arxiv.org/abs/2312.00752))
2. **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** — Tri Dao\*, Albert Gu\* ([paper](https://arxiv.org/abs/2405.21060))

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.