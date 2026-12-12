# ContextPollute · 多轮工具调用中的上下文污染

一条旧工具回执可能来自同一个工具，却描述了另一个对象。模型如果沿用这条回执，就可能选错工具或填错参数。本项目研究如何从历史对话中定位这些片段，并复用已有的 KV Cache，减轻它们对下一次工具调用的影响。

实验基于 ContextPollute-Bench 提供的原始上下文（Original）、插入干扰历史的上下文（Polluted）和可信状态参考（Oracle State）。验证集有 1,121 条 CALL / ANSWER 样本，按 `seed_id` 分组做五折折外评估（OOF）。OOD-600 包含 600 条 CALL 样本，目标工具在训练时留出。[上游基准与数据](https://github.com/WeAgentAI/ContextPollute) · [基准论文](https://arxiv.org/abs/2608.06057)

## 已归档的结果

D3 对候选历史回合打分并定位污染片段。D5 对命中片段的缓存 Key 施加负向 RoPE 位置偏移，D2 在读取这些片段时降低注意力分数。下表每行使用相同的模型和样本，比较无干预与启用 D3 + D5（位移 −4096）时的表现。

| 模型 | 评估条件 | 指标 | 无干预 | D3 + D5 | 实验记录 |
| --- | --- | --- | ---: | ---: | --- |
| Qwen3-4B | OOD-600，污染上下文 | BehMac | 77.83% | 83.67% | [V10 对齐基线](results/contextpollute_v10_aligned_qwen4b/ood600_v10_aligned.summary.txt) |
| Qwen3-8B | OOD-600，污染上下文 | BehMac | 81.50% | 84.33% | [V11 污染视图](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt) |
| Qwen3-8B | 同一批 OOD-600，原始上下文 | BehMac | 82.67% | 73.67% | [V11 干净视图](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt) |
| Qwen3-4B | BFCL V4 迁移，400 条样本 | 工具选择准确率 | 97.75% | 97.50% | [V10 BFCL](results/contextpollute_v10_bfcl_hard_qwen4b/bfcl_v10.summary.txt) |

在仅含 CALL 的 OOD-600 上，BehMac 等于完整工具调用正确率，工具名和参数都要正确。Qwen3-8B 在原始上下文上的误触发率为 96%，干预使正确率下降了 9 个百分点。五个模型在 OOD-600 和验证集上的对照可在同一张表中查看。[V11 审计明细](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt) · [V9 五模型对比表](results/paper_compare_table.md)

## 实验入口

| 想查看或复现的内容 | 入口 |
| --- | --- |
| 定位污染回合、拟合探针与校准门控 | [Dual-Gate v3](experiments/contextpollute_dual_gate_v3/) · [V4 校准](experiments/contextpollute_v4_methods/) · [V7 D3 定位器](experiments/contextpollute_v7_elegant/) |
| K/V 衰减、污染向后续 token 的传播与局部重算 | [V5 方法](experiments/contextpollute_v5_winners/) · [因果后缀审计](experiments/contextpollute_causal_suffix/) |
| D3 定位后的 RoPE 干预、外部基线与 BFCL 迁移 | [V9 五模型比较](experiments/contextpollute_v9_paper_compare/) · [V10 对齐评估](experiments/contextpollute_v10_aligned_and_cross/) |
| 干净视图误触发、反事实位移与流式推理 | [V11 审计](experiments/contextpollute_v11_mechanistic_and_realworld/) · [V12 流式 D3 评测](experiments/contextpollute_v12_fixed_zero_leak/) |
| 分析 RoPE 位移的方向、频带和注意力头 | [V13 的 16 项实验](experiments/contextpollute_v13_rope_mechanism/) · [基于 AttentionInterface 的 5 项配对实验](experiments/contextpollute_rope_mechanism/) |

逐样本输出与评测汇总保存在结果目录。V12、V13 和独立的五项配对实验已提供代码，当前仓库中尚无这三套实验的结果汇总。[结果目录](results/)

## 复现

获取代码后，在仓库根目录运行下列命令。使用 Python 标准库即可从已提交的 JSON 重新生成 V9 对比表。

```bash
git clone https://github.com/asdf12221/agents.git
cd agents
python experiments/contextpollute_v9_paper_compare/summarize_paper_compare.py --results-dir results --out-md runs/paper_compare.md
```

### 在 CPU 上检查 RoPE 实现

使用 Python 3.11 或 3.12，先安装适配本机的 PyTorch（五项配对实验使用 2.8.0 测试）。下面的测试用随机初始化的小型 Qwen3 和 Llama 模型核对位移、频带和注意力实现，无需下载模型权重或数据集。

```bash
python -m pip install -r experiments/contextpollute_rope_mechanism/requirements.txt
python experiments/contextpollute_rope_mechanism/test_physics.py
```

### 使用本地 Qwen3-8B 运行机制实验

准备 Bash、CUDA 版 PyTorch、Accelerate 和上述依赖。将 Qwen3-8B 权重和分词器放入本地模型目录。上游仓库提供 `data/val.jsonl`、`data/test_ood_600.jsonl` 以及 `training/eval/lib_pollute_metrics.py`。

```bash
git clone https://github.com/WeAgentAI/ContextPollute.git third_party/Contextpollute
export PYTHON=python
export REPO_ROOT=third_party/Contextpollute
export QWEN8B_MODEL=/path/to/Qwen3-8B
export GPU_IDS=0

# 为该模型拟合 V4 和 D3 门控，已有对应产物时复用
bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh qwen8b_fit

# 运行 V13 中的第 1、2、3、5、6 项实验
MAX_SAMPLES=8 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh fast_core_qwen8b
```

拟合会生成 `results/contextpollute_v4_qwen8b/v4_method_bundle.pt` 和 `results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt`。这两个文件由 Git 忽略。V13 将这次运行的分片与汇总写入 `results/contextpollute_v13_rope_mech_qwen8b/`。要改跑独立的五项配对实验，可复用这两个文件，以 `pilot` 启动小样本评测。

```bash
MODEL="$QWEN8B_MODEL" CP="$REPO_ROOT" bash experiments/contextpollute_rope_mechanism/run_all.sh pilot
```
