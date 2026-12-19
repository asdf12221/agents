# 哪些干扰会让原本正确的决策出错？

**仅保留一条跨设置的评测发现。** 同一段插入历史，能让一个模型从对变错，另一个仍然答对。即便能精确定位插入段，也需要对同一模型、同一请求分别测量原始输入和加入干扰后的行为，才能标记新增错误。

这里复算旧结果。两套任务的评分标准不同，分别报告。关于模型内部如何使用来源的证据见[当前先导](README.md)，尚无跨架构的机制结论。

## 同一请求，哪些模型会一起出错？

在 ContextPollute OOD-600 中，先取同一套程序运行的 Qwen3-4B、Qwen3-8B、Hermes-3-Llama-3.1-8B 都答对原始输入的 **361 条**，共 200 个基础任务。再看加入干扰后有几个模型答错。

| 新增错误的模型数 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 配对样本数 | 236 | 95 | 21 | 9 |

125 条至少有一个模型出错，其中 **95 条只影响一个模型的正确性，9 条三个都错**。不同模型仍可能共享困难样本。在这 361 条中，4B 从对变错时，8B 也从对变错的比例为 11/31，4B 仍然正确时为 8/330。两者相差 33.1 个百分点，按任务重采样的 95% 区间为 [14.4, 51.7]。这项事后比较只描述本子集。

下表回到每个模型全部 600 条配对。按[原实验](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/experiments/contextpollute_gt_rope_ablation/run_gt_rope_ablation.py)的 `behavior_correct` 计分。新增错误率的分母仅含原本正确的样本。反向变化单列计数。

| 原始记录 | 仍正确 | 对→错 / 原本正确 | 新增错误率 [95% 区间] | 错→对 | 两次均错 |
|---|---:|---:|---:|---:|---:|
| [Qwen3-4B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/gt_rope_ablation_qwen4b/gt_rope_ood600.jsonl) | 453 | 53/506 | 10.47% [7.74, 13.47] | 14 | 80 |
| [Qwen3-8B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/gt_rope_ablation_qwen8b/gt_rope_ood600.jsonl) | 457 | 39/496 | 7.86% [4.91, 11.16] | 32 | 72 |
| [Hermes-3-Llama-3.1-8B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/gt_rope_ablation_hermes3_8b/gt_rope_ood600.jsonl) | 290 | 131/421 | 31.12% [26.30, 36.00] | 33 | 146 |
| [Llama-3.1-8B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/contextpollute_causal_audit_llama31_8b/ood600_causal_audit.jsonl) | 39 | 138/177 | 77.97% [71.14, 84.49] | 8 | 415 |

Llama 使用另一套审计程序，单独列出。它的原本正确样本中多数转错，因此不能概括为“干扰通常无害”。每个模型覆盖同样的 328 个 `seed_id`。按基础任务有放回重采样 10,000 次，每次汇总样本数后计算比率，取百分位区间。固定工具 ID 等构造痕迹仍可能影响结果。

## 定位完全命中时，是否一定产生新增错误？

在基于 BFCL V4 的[自建迁移实验](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/experiments/contextpollute_v10_aligned_and_cross/run_v10_bfcl_hard_transfer.py)里，正确指第一个工具名属于允许集合，未检查参数。D3 的选中、标注和重叠词元数三者相等且非零，才算定位完全命中。两列比率都只用对应范围内原本正确的样本作分母。

| 原始记录 | 配对数 | 对→错 / 原本正确 | 错→对 | 定位全中数 | 全中子集的对→错 / 原本正确 |
|---|---:|---:|---:|---:|---:|
| [Qwen3-4B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/contextpollute_v10_bfcl_hard_qwen4b/bfcl_v10.jsonl) | 400 | 1/373 | 19 | 397 | 1/372 |
| [Qwen3-8B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/contextpollute_v10_bfcl_hard_qwen8b/bfcl_v10.jsonl) | 400 | 4/386 | 6 | 397 | 3/383 |
| [Llama-3.1-8B](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/contextpollute_v10_bfcl_hard_llama31_8b/bfcl_v10.jsonl) | 400 | 5/386 | 9 | 222 | 3/216 |
| [Hermes-3-Llama-3.1-8B，部分结果](https://github.com/asdf12221/agents/blob/76c16518cb921c5367dd85eae68c175e337676cb/results/contextpollute_v10_bfcl_hard_hermes3_8b/bfcl_v10.jsonl) | 83 | 13/76 | 1 | 34 | 5/30 |

Hermes 仅有 `live_multiple` 的部分记录。两种 Qwen3 都答对原始输入的 368 条中，只有 3 条发生新增错误，且没有重合。事件太少，无法验证上一节的跨模型风险差，也不能推断定位干预的效果。

## 对主线的约束

Study 1 单列“对照答对 → 冲突时选了竞争值”，同时报告反向变化。评价干预时，另查原始答案和误伤。例如在 Qwen3-8B 上，旧版 `gt_d5_orig` 让 28 条受干扰输入由错变对。只有 18 条属于原本正确的 39 条新增错误，其余 10 条原本也错。另有 10 条干预前正确的样本被改错。

从仓库根目录运行 [`python results/verify_findings.py`](verify_findings.py)。需要 Git 和 NumPy，脚本直接读取固定版本的归档记录，无需模型权重。浅克隆缺少旧版本时，先运行 `git fetch --depth=1 origin tag archive/histoflow-before-source-control`。
