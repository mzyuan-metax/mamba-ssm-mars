# mamba-ssm-mars 完整提示词

> 本文件是仓库的完整结构化提示词文档（README「提示词」节的完整版入口），
> 覆盖环境检测 → 源码获取 → 依赖安装 → 编译 → 安装 → 验证 → 运行 Demo 全流程。
> 精简可复制版见 README；约束、踩坑与验证数据见 AGENTS.md。

## 0. 任务描述

在 Mars HTHPCC（hpcc）真机环境上完成 mamba-ssm（Mamba / Mamba-2 选择性状态
空间序列建模）的编译、安装与功能验证。项目为纯 CUDA extension
（`selective_scan_cuda`，selective-scan kernels）+ Python/Triton 代码，
移植工作为工具链级适配（cu-bridge 编译链、64-lane warp 启动配置、
Triton autotune 适配），无源码语义翻译。

## 1. 环境检测

```bash
# GPU 与驱动状态（Process 段确认目标卡空闲；共享机先排队再测）
ht-smi | tail -14

# HPCC SDK 与工具链
ls /opt/hpcc/bin /opt/hpcc/htgpu_llvm/bin 2>/dev/null | head
ls "$HOME/fa-cudir/bin"          # cu-bridge 包装器：nvcc / gnu → cucc → htcc

# Python 环境（推荐隔离 venv）
python3 --version                 # 参考栈：3.12
```

关键环境变量（编译与运行都必须）：

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
```

**HPCC_PATH 是硬门槛**：Mars 版 torch 以 `USE_HPCC = bool(os.getenv("HPCC_PATH"))`
门控 HPCC 路径；任何测试脚本运行前必须 export，否则算子调用报
`ImportError: config.hpcc`。

## 2. 源码获取

```bash
git clone https://github.com/mzyuan-metax/mamba-ssm-mars.git
cd mamba
```

离线真机无法克隆时，用离线带入的源码 tarball 解压到工作目录。

## 3. 依赖安装（离线感知）

```bash
# 真机（air-gapped）：依赖 wheel 预先带入 wheelhouse 目录
bash mars/scripts/install_deps.sh /path/to/wheelhouse
```

依赖精确版本锁定在 `mars/requirements.txt`（单一事实源）。
构建前置：ninja 必须在 PATH（构建 venv 的 bin 加入 PATH，否则回退慢速
distutils 后端）。

## 4. 编译

```bash
export MAX_JOBS=16                          # 限核场景按核数下调
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export MAMBA_FORCE_BUILD=TRUE               # 必须：禁止从 GitHub 拉预编译 wheel
export MAMBA_LOCAL_VERSION=mars3.10.2.6torch2.13   # wheel 版本戳（见 AGENTS.md 版本线）
python setup.py bdist_wheel -d dist
```

- `MAMBA_FORCE_BUILD=TRUE` 缺失时 setup.py 会去 GitHub 下载预编译 wheel，
  离线环境必败。
- 全量构建约 3 分钟（16 jobs，9 个 CUDA 编译单元）；限核（如 `taskset -c 0-7`）
  时相应延长，建议 detached 运行 + 轮询日志。

## 5. 安装

```bash
pip install --no-index --find-links dist dist/mamba_ssm-*.whl
```

## 6. 验证（真卡门禁）

```bash
export HPCC_PATH=/opt/hpcc                  # 运行门槛，见 §1
export CUDA_VISIBLE_DEVICES=<空闲卡号>       # ht-smi 确认目标卡空闲

# 一键全量（上游 pytest 门禁 + 结构化验证 + 扩展验证脚本）
bash mars/tests/run_all.sh

# 或分步：
python -m pytest tests/ops/test_selective_scan.py       # 上游算子门禁
python -m pytest mars/tests/test_ops_selective_scan.py  # 结构化算子面
python -m pytest mars/tests/test_api_mamba.py           # 结构化函数 API 面
python mars/tests/mars_verify.py                        # 扩展验证脚本
```

测试完毕复核 `ht-smi` Process 段无本任务残留（GPU 资源闭环纪律）。

## 7. 运行 Demo

```python
import torch
from mamba_ssm import Mamba, Mamba2

m = Mamba(d_model=64, d_state=16, device="cuda")
x = torch.randn(2, 128, 64, device="cuda")
y = m(x)          # (2, 128, 64)

m2 = Mamba2(d_model=64, d_state=16, headdim=16, chunk_size=64, device="cuda")
y2 = m2(x)
```

完整 LM 生成 Demo：`tests/test_generation.py`（MambaLMHeadModel）；
生成基准：`benchmarks/benchmark_generation_mamba_simple.py`。

## 约束与注意事项

- 编译与运行一律在真机执行；本地仅做编辑 / git / 文档。
- 共享真机为多会话资源：GPU 测试前确认目标卡空闲并排队，编译限核降优先级
  （`taskset -c 0-7 nice -n 10`），禁止 `pkill -f` 类模式匹配清理。
- 判据口径：以 torch 原生算子为参考 oracle 时注意 TF32 伪差（~1e-3 级），
  区分参考侧伪差与实现缺陷，必要时 fp64 取证（见 AGENTS.md §6/§7）。
