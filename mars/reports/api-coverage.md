# 函数 API 覆盖清单（api-coverage）— mamba-ssm-mars

> 环境：Mars GPU 真卡（HTHPCC 3.10.2.6）。复现：`bash mars/tests/run_all.sh`
> （结构化 API 面 `mars/tests/test_api_mamba.py`，逐项数据见 AGENTS.md §6）。
>
> **覆盖率结论：对外函数/模块 API 21/22 支持（95%）**——唯一不支持项为
> HF hub 模型加载（依赖在线模型仓库，离线环境不可用，见文末清单）。
> Triton 算子公共函数同时计入算子清单（mars/reports/ops-coverage.md §3），
> 此处不重复计数。本项目无 CLI / 服务 / Web 界面，对应类别不涉及。

## 1. 支持清单（21 项，均真卡验证）

### 1.1 selective_scan 接口层（mamba_ssm/ops/selective_scan_interface.py）

| API | 说明 | 验证方式与结果 |
|---|---|---|
| `selective_scan_fn` | selective_scan autograd 封装（CUDA 算子入口） | ✅ 绑定对拍 fp32/fp16/bf16 × seqlen {128,512}（fwd+state+梯度）；算子面全矩阵见 ops-coverage §2 |
| `selective_scan_ref` | 纯 torch 参考实现（对拍 oracle） | ✅ 与 CUDA 路径全矩阵一致（fp32 ~2e-5） |
| `SelectiveScanFn` | autograd.Function（fwd/bwd 绑定） | ✅ 经 `selective_scan_fn` 全用例覆盖 |
| `mamba_inner_fn` | 融合 conv1d+SSM 路径（CUDA） | ✅ 结构化 fp32/fp16 × varBC {fixed,variable} × seqlen {128,256}；fp32 平台统计判据全过（Known limitations #1） |
| `mamba_inner_ref` | 融合路径纯 torch 参考 | ✅ 同上对拍基线 |
| `MambaInnerFn` | 融合路径 autograd.Function | ✅ 经 `mamba_inner_fn` + Mamba fast path 覆盖 |
| `rms_norm_forward` | rms norm 前向（LM fused 路径） | ✅ MambaLMHeadModel（rms_norm=True + fused_add_norm）e2e |

### 1.2 模块层（mamba_ssm/modules/）

| API | 说明 | 验证方式与结果 |
|---|---|---|
| `Mamba`（mamba_simple） | Mamba-1 块：fast path（融合核）/ explicit path | ✅ fast vs explicit 互拍（统计判据）、纯 torch oracle（mamba_inner_ref+模块权重）对拍、fp16/bf16 前向+梯度流、inference cache 步进一致性（prefill+decode vs 整段） |
| `Mamba2`（mamba2） | Mamba-2 块（Triton SSD 端到端） | ✅ fwd/bwd/梯度流 fp32/fp16/bf16 × seqlen {128,333}（333 非 chunk_size 整倍数） |
| `Mamba2Simple`（mamba2_simple） | Mamba-2 mem-eff 变体（split conv1d+scan 融合核 + gated RMSNorm + SwiGLU） | ✅ 同 Mamba2 矩阵（fwd/bwd/梯度流） |
| `MambaLMHeadModel` | 完整 LM（embedder + blocks + lm_head，GenerationMixin） | ✅ logits 形状/有限性 + 反向（Mamba1/Mamba2 两种 ssm_cfg）；生成 2/2（上游 test_generation） |
| `MixerModel` | LM 骨干 | ✅ 经 MambaLMHeadModel 覆盖 |
| `MambaConfig` / `create_block` | 配置与块工厂 | ✅ 经 LM 模型构造覆盖（rms_norm/fused_add_norm/pad_vocab 等选项） |

### 1.3 生成路径（mamba_ssm/utils/generation.py）

| API | 说明 | 验证方式与结果 |
|---|---|---|
| `InferenceParams` | 推理缓存参数 | ✅ cache 步进测试 + 上游 varlen 生成 |
| `GenerationMixin.generate` | 采样生成（top_k/top_p/min_p/temperature/repetition penalty 过滤器 + `sample`/`decode`） | ✅ 上游 `test_generation` 2/2（采样生成 + varlen） |
| CUDA graph 生成路径（`DecodingCGCache` / `capture_graph` / `update_graph_cache`，`cg=True`） | 解码图缓存 | ✅ `test_generation_varlen`（cg=True） |

### 1.4 移植新增与 triton 公共函数

| API | 说明 | 验证方式与结果 |
|---|---|---|
| `torch_version_hpcc`（utils/torch.py，移植新增） | hpcc 平台设备检测，驱动 64-lane warp autotune 分支 | ✅ 生效实证：无它则 `_layer_norm_fwd_1pass_kernel` 启动失败（invalid configuration），有它后与 `F.layer_norm` ~1e-6（AGENTS.md Port adaptations #4） |
| triton 公共函数（`layernorm_fn`/`rmsnorm_fn`/`selective_state_update`/SSD 系列/`swiglu` 等） | 见 ops-coverage §3（14 项） | ✅ 直接对拍 + e2e |

## 2. 不支持清单（1 项）

| API | 不支持原因 |
|---|---|
| HF hub 模型加载（`mamba_ssm/utils/hf.py` 的 `load_config_hf`/`load_state_dict_hf`；`Mamba2` 的 `PyTorchModelHubMixin.from_pretrained/push_to_hub`） | 依赖在线 HF hub（`transformers` `cached_file` 访问 huggingface.co 模型仓库）——离线环境无外网，无法验证；上游功能依赖外部服务，非移植缺口。离线用法：`MambaLMHeadModel` 直接构造 + 本地权重 `load_state_dict` |

## 3. 不涉及类别

命令行参数（无 CLI 入口）、服务 API（无服务形态）、Web 界面（无）——
按五类覆盖规范整行不写对应报告文件。
