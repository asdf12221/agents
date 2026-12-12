# ContextPollute · 多轮工具调用中的上下文污染

用户要修改订单 B，历史对话里却有同一个工具处理订单 A 的回执。模型可能选对工具，却把订单 A 的编号填进参数。本项目研究如何定位这类干扰，并在复用 KV Cache 的同时减少错误调用。

[五模型结果](#五模型结果) · [机制与迁移](#机制与迁移) · [实验导航](#实验导航) · [复现](#复现) · [完整审计报告](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212)

> **主要发现**　D3 + D5 在五个模型的污染 OOD-600 上都优于各自的无干预基线。Qwen3-8B 在污染上下文中净多答对 17 题，在干净上下文中却净少答对 54 题。能否准确判断何时不该干预，是当前方法的主要限制。

## 方法

**D3** 将历史中的工具调用和对应回执作为一个候选回合，结合当前请求选出可能造成干扰的片段。**D5** 对命中片段的缓存 Key 施加负向 RoPE 位置偏移，使模型在解码时把它们当作更早的历史。主表使用的偏移量为 −4096。对照方法 **D2** 则直接降低这些片段的注意力分数。

实验使用 [ContextPollute-Bench 数据与评测器](https://github.com/WeAgentAI/ContextPollute)，保留原始上下文（Original）、插入干扰历史的上下文（Polluted）和可信状态参考（Oracle State）三个视图。[基准论文](https://arxiv.org/abs/2608.06057) · [固定 KV 基线](results/contextpollute-kv-baseline-20261207/)

## 五模型结果

每行对比同一模型在同一组**污染上下文**中的表现。OOD-600 只含工具调用题，决策、工具名和参数全部正确才计分。验证集含 846 条 CALL 和 275 条 ANSWER，BehMac 是两类正确率的等权平均，ANSWER 只评价是否选择作答。

| 模型 | OOD 无干预 | OOD D3 + D5 | 增益及 95% 区间（百分点） | 验证集 BehMac 前 → 后 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v9_d3_rope_qwen1.7b/) | 62.83% | **71.50%** | +8.67 [5.53, 11.88] | 48.14% → 55.58% |
| [Qwen3-4B](results/contextpollute_v9_d3_rope_qwen4b/) | 77.83% | **83.67%** | +5.83 [3.58, 8.25] | 80.90% → 84.01% |
| [Qwen3-8B](results/contextpollute_v9_d3_rope_qwen8b/) | 81.50% | **84.33%** | +2.83 [0.83, 4.93] | 68.66% → 70.66% |
| [Hermes-3-8B](results/contextpollute_v9_d3_rope_hermes3_8b/) | 53.83% | **67.00%** | +13.17 [9.46, 16.89] | 59.35% → 62.49% |
| [Llama-3.1-8B](results/contextpollute_v9_d3_rope_llama31_8b/) | 7.83% | **20.00%** | +12.17 [8.53, 15.86] | 12.51% → 18.06% |

验证集按 `seed_id` 做五折折外评估。验证集的 257 个 seed 与 OOD 的 328 个 seed 没有交集。表中差值由未舍入分数计算，区间按 seed 整组配对重采样 10,000 次，未做多重比较校正。[66 组配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/paired.csv) · [历史 V10 分片 ID 映射](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/v10_index.csv)

### 干净上下文的代价

对同一批 600 题分别输入原始历史和污染历史。Qwen3-8B 在 576 条干净历史上触发了干预，其中 58 题从正确变为错误。**96% 是触发率**，实际由对变错的比例为 9.67%。

| Qwen3-8B | 无干预 | D3 + D5 | 错 → 对 | 对 → 错 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 污染上下文 | 489/600 | 506/600 | 27 | 10 | +2.83 pp |
| 原始上下文 | 496/600 | 442/600 | 4 | 58 | −9.00 pp |

[双视图审计](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt) · [逐题判分](results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl)

## 机制与迁移

| 研究问题 | 已有证据 | 结果 |
| --- | --- | --- |
| D5 是否始终领先其他干预？ | V10 对齐评估中，D5 在 Qwen3-4B、Qwen3-8B 和 Hermes-3-8B 得分最高。Llama-3.1-8B 上 PASTA 为 31.67%，D5 为 20.00%。 | [Llama 对照](results/contextpollute_v10_aligned_llama31_8b/ood600_v10_aligned.summary.txt) |
| 注意力质量能解释多少收益？ | Qwen3-8B 的 200 题审计中，无干预为 67.50%，D5 为 70.50%，只匹配注意力质量为 70.00%，恢复原质量为 67.00%。D5 完整行为增益的区间包含零。 | [Mass 配对结果](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass/paired.csv) |
| 位移方向有何影响？ | V13 Part 1 的 120 题中，基线和 −4096 均为 70.00%，+4096 降至 8.33%。Part 2 中删除缓存后的三个区域未测得注意力质量，缺失值保留为 `null`。 | [Part 1](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) · [Part 2](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt) |
| 能否迁移到 BFCL？ | 400 题上只检查首个预测工具名。Qwen3-4B、Qwen3-8B、Llama-3.1-8B 分别变化 −0.25、+0.25、−0.75 pp。Hermes 仅有 83 题，未纳入完整比较。 | [BFCL 评分示例](results/contextpollute_v10_bfcl_hard_qwen4b/bfcl_v10.summary.txt) |
| 能否恢复旧事实？ | LongMemEval 的 78 题按当前答案子串计分。Qwen3-4B 从 47 题提升至 48 题，8B 仍为 49 题。缺少旧答案标签，T2 和两轮全对率均不计分。 | [4B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen4b) · [8B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen8b) |
| 复用缓存能节省多少时间？ | 批量 1、上下文 8,192 tokens、生成 32 tokens 时，D5 相对重新预填充的加速为 4B 1.62×、8B 2.03×。显存不足的配置单独标出。 | [4B](results/contextpollute_v12_concurrent_qwen4b/concurrent.summary.txt) · [8B](results/contextpollute_v12_concurrent_qwen8b/concurrent.summary.txt) |

## 实验导航

[默认分支](https://github.com/asdf12221/agents/tree/main) 收录历史基线和实验入口。[实验分支](https://github.com/asdf12221/agents/tree/exp/runtime-steering) 还包含复评脚本、机制实验产物和后续套件。上面的跨分支结果链接固定在 [2026-12-12 审计快照](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results)，便于复核表中数字。

| 方向 | 代码入口 |
| --- | --- |
| 定位与校准 | [V3 双门控](experiments/contextpollute_dual_gate_v3/) · [V4 校准](experiments/contextpollute_v4_methods/) · [V7 D3 定位器](experiments/contextpollute_v7_elegant/) |
| KV 干预与污染传播 | [V5 衰减](experiments/contextpollute_v5_winners/) · [因果后缀审计](experiments/contextpollute_causal_suffix/) · [V9 D3 + RoPE](experiments/contextpollute_v9_d3_rope/) |
| 基线、干净视图与迁移 | [V9 五模型比较](experiments/contextpollute_v9_paper_compare/) · [V10 外部对照](experiments/contextpollute_v10_aligned_and_cross/) · [V11 双视图](experiments/contextpollute_v11_mechanistic_and_realworld/) · [V12 修复版](experiments/contextpollute_v12_fixed_zero_leak/) |
| RoPE 机制 | [V13 16 项实验](experiments/contextpollute_v13_rope_mechanism/) · [AttentionInterface 5 项配对审计](experiments/contextpollute_rope_mechanism/) |
| 后续实验代码 | [V15 干净视图校准与分阶段干预](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v15_clean_gate_and_phase_rope) · [V16 选择性 RoPE](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite) |

## 复现

### 从归档输出复算主表

需要 Python 和 NumPy。以下命令检出审计快照，在 CPU 上重建 66 组配对统计和 V10 ID 映射，无需模型或原始对话数据。

```bash
git clone -b exp/runtime-steering https://github.com/asdf12221/agents.git
cd agents
git switch --detach 6cef77586624415ccbee479b419156e7508320da
python -m pip install numpy
python scripts/audit_mainline.py
```

输出位于 `results/contextpollute_mainline_audit_20261212/`。如需从原始生成文本重新判分，请查看[评测器与数据要求](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212)。仅查看旧版论文对照表时，可用 Python 标准库运行以下命令。旧表的验证集区间按微平均计算，宏平均比较请使用上面的审计结果。

```bash
python experiments/contextpollute_v9_paper_compare/summarize_paper_compare.py --results-dir results --out-md runs/paper_compare.md
```

<details>
<summary><strong>在 CPU 上检查 RoPE 位移和注意力实现</strong></summary>

使用 Python 3.11 或 3.12，先安装适配本机的 PyTorch。测试使用随机初始化的小型 Qwen3 和 Llama，无需下载模型权重。

```bash
python -m pip install -r experiments/contextpollute_rope_mechanism/requirements.txt
python experiments/contextpollute_rope_mechanism/test_physics.py
```

</details>

<details>
<summary><strong>使用本地 Qwen3-8B 在 GPU 上试跑</strong></summary>

准备 Bash、CUDA 版 PyTorch、Accelerate 和上面的依赖。将模型路径替换为本地权重与分词器所在的目录。上游数据目录须包含 `data/val.jsonl`、`data/test_ood_600.jsonl` 和 `training/eval/lib_pollute_metrics.py`。

```bash
git clone https://github.com/WeAgentAI/ContextPollute.git third_party/Contextpollute
export PYTHON=python
export REPO_ROOT=third_party/Contextpollute
export QWEN8B_MODEL=/path/to/Qwen3-8B
export GPU_IDS=0

# 已有 V4 和 D3 权重时跳过拟合
bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh qwen8b_fit

# 只跑 8 题，检查 V13 的第 1、2、3、5、6 项
MAX_SAMPLES=8 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh fast_core_qwen8b

# 独立运行 AttentionInterface 五项小样本审计
CUDA_VISIBLE_DEVICES=0 MODEL="$QWEN8B_MODEL" CP="$REPO_ROOT" bash experiments/contextpollute_rope_mechanism/run_all.sh pilot
```

拟合产生的 `results/contextpollute_v4_qwen8b/v4_method_bundle.pt` 和 `results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt` 不随 Git 分发。V13 分片与汇总写入 `results/contextpollute_v13_rope_mech_qwen8b/`，独立审计默认写入该实验代码目录的 `runs/`。

</details>
