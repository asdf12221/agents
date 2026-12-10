# ContextPollute：Agent 上下文污染检测与 KV Cache 干预

> 本仓库用于研究：当多轮工具调用历史中混入**看似合理、但不具权威性的旧回执或工具轨迹**时，如何检测污染，并在不重新计算整个上下文的情况下减轻它对下一步工具决策的影响。
>
> 当前主线更新至 **2026-12-10**。这是一个研究代码与实验归档仓库，不是开箱即用的 Agent SDK。

## 研究主线

当前实验围绕 [ContextPollute-Bench](https://github.com/WeAgentAI/ContextPollute) 展开，主要分为三个阶段：

1. **污染定位（Dual-Gate）**：从当前请求、历史消息及其隐藏状态关系中提取特征，识别可能干扰当前决策的历史工具回合。v3 支持最长 16k 上下文，并以 `provenance.seed_id` 分组进行严格的 5-fold OOF 验证。
2. **运行时干预（KV Cache）**：在冻结模型的推理过程中，对检测到的污染片段对应的 Key/Value 做选择性抑制。实验包括 V4 的 Soft-V、Head-Calibrated、Subspace-Projected 方法，以及 V5 的长度感知 K/V 衰减、Anti-Query K-Repel 和组合方法。
3. **因果传播审计（Causal Suffix Audit）**：检查污染是否通过因果注意力影响后续 token，并比较完整重算、Decode-only Mask、KV 衰减、局部尾部 Re-Prefill 和 Causal-Echo 投影等方案。

模型实验覆盖 Qwen3-1.7B/4B/8B，以及 Llama-3.1-8B-Instruct；当前重点结果集中在 Qwen3-4B 和 Llama-3.1-8B。

## 基准与数据

ContextPollute-Bench 为每个决策点提供同步的三种上下文视图：

| 视图 | 含义 |
| --- | --- |
| Original | 未修改的原始对话前缀 |
| Polluted | 插入结构上有效、但不应作为当前决策依据的历史轨迹 |
| Oracle State | 只保留可靠且与当前决策有关的状态信息 |

上游基准包含：

| 划分 | 样本数 | 说明 |
| --- | ---: | --- |
| Train | 9,901 | 训练集 |
| Validation | 1,121 | 含 CALL 与 ANSWER 决策；本仓库使用 seed_id 分组 OOF 评估 |
| Test-Indist | 2,375 | 同分布测试集 |
| OOD-600 | 600 | 仅包含 CALL 任务，目标工具函数在训练中留出 |

同一来源轨迹不会跨数据划分；OOD-600 的 gold tool 函数也与训练集隔离。当前主线复现实验主要使用 `val.jsonl` 和 `test_ood_600.jsonl`。

- 基准与数据说明：[WeAgentAI/ContextPollute](https://github.com/WeAgentAI/ContextPollute)
- 论文：[When History Lies: Evaluating and Improving Tool Use under Misleading Multi-Turn Histories](https://arxiv.org/abs/2608.06057)

## 当前结果

以下数字摘自仓库中已归档的 V5 与 Causal Suffix Audit 汇总文件。V5 表格使用对应 summary 输出中的 **BehMac** 列；不同数据划分的任务构成不同，不应直接把跨划分分数当成同一难度下的模型排名。

### V5：最终候选方法对比

| 模型 | 划分 | Polluted Vanilla | 最佳 V5 候选 | 方法 |
| --- | --- | ---: | ---: | --- |
| Qwen3-4B | OOD-600 | 77.83% | **80.67%** | `length_diluted_kv` |
| Qwen3-4B | Validation OOF | 80.90% | **84.45%** | `length_diluted_kv` |
| Llama-3.1-8B | OOD-600 | 7.83% | **31.67%** | `length_antiquery_combo` |
| Llama-3.1-8B | Validation OOF | 12.51% | **18.28%** | `antiquery_k_repel_uniform` / `length_antiquery_combo` |

详细记录：

- [Qwen3-4B · OOD-600](results/contextpollute_v5_winners_qwen4b/ood600_winners.summary.txt)
- [Qwen3-4B · Validation OOF](results/contextpollute_v5_winners_qwen4b/val1121_winners_oof.summary.txt)
- [Llama-3.1-8B · OOD-600](results/contextpollute_v5_winners_llama31_8b/ood600_winners.summary.txt)
- [Llama-3.1-8B · Validation OOF](results/contextpollute_v5_winners_llama31_8b/val1121_winners_oof.summary.txt)

### 最新：Causal Suffix-Propagation Audit

在 OOD-600（N=600）上，最新审计得到：

| 模型 | Polluted Vanilla | 代表性干预 | 干预结果 | 额外观察 |
| --- | ---: | --- | ---: | --- |
| Qwen3-4B | 77.83% | `ours_plus_tail_reprefill` | **81.67%** | 平均重算 39.9 tokens / 42.41 ms；完整重算约 375.92 ms |
| Llama-3.1-8B | 7.83% | `ours_length_diluted_kv` | **30.67%** | 高于 clean full recompute 的 29.50% |

Qwen3-4B 的局部尾部重算相对污染基线提升约 3.83 个百分点，且在该设置下比完整重算所需时间低约 8.86 倍。Llama-3.1-8B 上，长度感知 K/V 衰减达到 30.67%，略高于完整重算基线。

- [Qwen3-4B · Causal Audit](results/contextpollute_causal_audit_qwen4b/ood600_causal_audit.summary.txt)
- [Llama-3.1-8B · Causal Audit](results/contextpollute_causal_audit_llama31_8b/ood600_causal_audit.summary.txt)

**解读边界：**这组因果传播审计的污染位置分桶中，Early 桶样本数为 0，Mid 桶也只有少量样本；当前结果不能支持对早期污染位置作出结论。所有结果也都受当前模型、数据集、检测阈值和解码设置限制，仍需独立数据与更多模型验证。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `experiments/contextpollute_dual_gate_v3/` | Dual-Gate v3 特征探针、OOF 校准与评估脚本 |
| `experiments/contextpollute_v4_methods/` | V4 方法校准、Soft-V 变体与评估 |
| `experiments/contextpollute_v5_crossfield/` | V5 跨字段 K/V 干预 |
| `experiments/contextpollute_v5_winners/` | V5 最终候选方法与单元测试 |
| `experiments/contextpollute_causal_suffix/` | 因果后缀传播审计、局部重算与投影干预 |
| `experiments/contextpollute_dual_gate/`, `_v2/` | 较早版本的 Dual-Gate 实验 |
| `experiments/gated_runtime_steering/` | 较早的运行时 steering 探索 |
| `experiments/stage1/` | ALFWorld Stage 1 历史实验 |
| `experiments/selection-replay/` | Selection 离线重放实验 |
| `results/` | 已归档的预测、日志、汇总和实验配置 |
| `docs/` | 研究上下文与换平台续跑记录 |
| `requirements/` | 历史 Stage 1 / ALFWorld 依赖记录 |
| `scripts/` | 数据路径和 ALFWorld 辅助脚本 |

## 环境准备

### 1. 获取代码与基准数据

```bash
git clone https://github.com/asdf12221/agents.git
cd agents

# 上游基准代码、评测实现和数据单独放在 third_party 下
git clone https://github.com/WeAgentAI/ContextPollute.git third_party/Contextpollute
```

确认以下文件存在：

```text
third_party/Contextpollute/data/val.jsonl
third_party/Contextpollute/data/test_ood_600.jsonl
third_party/Contextpollute/training/eval/lib_pollute_metrics.py
```

### 2. 准备 Python、CUDA 和模型

当前 ContextPollute 主线使用 PyTorch、Transformers、Accelerate 和 NumPy。请先按本机 CUDA 版本安装兼容的 PyTorch，再安装其余依赖：

```bash
python -m pip install numpy transformers accelerate
```

仓库目前没有统一的根目录锁定依赖文件；不同模型和 CUDA 环境需要自行确认兼容版本。模型权重不随仓库分发，请提前下载，并准备本地路径，例如：

- Qwen3-4B：`models/Qwen3-4B`
- Llama-3.1-8B-Instruct：`models/Llama-3.1-8B-Instruct`

运行脚本时会从本地模型目录加载权重。仓库的 `.gitignore` 会忽略模型目录和 `.pt` 等大型中间文件。

## 复现实验

以下命令均从仓库根目录执行。示例按 4 张 GPU 编写；可通过 `GPU_IDS` 调整设备列表，并将模型、Python 和数据路径替换为本机实际路径。

### 1. 运行 Dual-Gate v3

该流程会拟合 Stage 0 探针，并运行 Validation OOF 与 OOD-600 评估：

```bash
PYTHON=/path/to/python \
MODEL=/path/to/Qwen3-4B \
TAG=qwen4b \
GPU_IDS=0,1,2,3 \
REPO_ROOT=third_party/Contextpollute \
bash experiments/contextpollute_dual_gate_v3/launch_qwen_scaling_4gpu.sh
```

### 2. 生成 V4 校准产物

V5 和 Causal Suffix Audit 会复用 V4 生成的 `v4_method_bundle.pt`。先分别为 Qwen3-4B 与 Llama-3.1-8B 生成校准产物：

```bash
export PYTHON=/path/to/python
export REPO_ROOT=third_party/Contextpollute
export GPU_IDS=0,1,2,3
export QWEN4B_MODEL=/path/to/Qwen3-4B
export LLAMA8B_MODEL=/path/to/Llama-3.1-8B-Instruct

bash experiments/contextpollute_v4_methods/launch_v4_methods_4gpu.sh qwen4b
bash experiments/contextpollute_v4_methods/launch_v4_methods_4gpu.sh llama8b
```

### 3. 运行 V5 最终评估与因果传播审计

```bash
bash experiments/contextpollute_v5_winners/launch_v5_winners_4gpu.sh all_final
bash experiments/contextpollute_causal_suffix/launch_causal_suffix_4gpu.sh all_ood
```

> 注意：V5 与 Causal Suffix Audit 依赖上一步生成的 V4 bundle。若只拿到本仓库而没有这些本地 `.pt` 产物，需要先运行 V4 校准流程。相关大文件被 Git 忽略，不保证存在于克隆后的仓库中。

## 单元测试

以下测试不需要重新跑完整数据集推理，但需要安装 PyTorch：

```bash
(cd experiments/contextpollute_v5_winners && python test_v5_winners.py)
(cd experiments/contextpollute_causal_suffix && python test_causal_suffix.py)
```

它们分别检查 V5 K/V 干预的基本性质，以及 KV Cache 裁剪、后缀投影和干预顺序。

## 历史实验与研究记录

仓库仍保留 12 月 6 日开始的 ALFWorld、PACT、CICM、SQLite 双写和 Selection 重放探索。这些内容用于记录研究路径、负结果和复核依据，不代表当前主线。

- [换平台续跑指南](docs/RESUME.md)
- [研究上下文记录](docs/research-context.zh.txt)
- [Stage 1 原始实验](experiments/stage1/)
- [Selection 重放](experiments/selection-replay/)

其中 `requirements/stage1.txt` 与 `requirements/alfworld-qwen3.txt` 是旧 Stage 1 / ALFWorld 实验的依赖记录，不是当前 ContextPollute 主线的完整依赖清单。
