# D5 的两个问题

本轮从 [D5 旧实验](../../results/cp_mech_probe/REPORT_CP_D5_MECH.md) 和[旧评测入口](../cp_mech_probe/eval_cp_d5_mech_exploit.py) 出发，只改已选历史事件的处理方式。先跑 Qwen3-1.7B。以下是探索协议，真实模型结果待跑。

**方向 1　重算时暂时降低事件的影响，生成时恢复原始 Key，效果还剩多少？** 如果能保留收益，说明只改变后续缓存也足以改变部分调用。若恢复后收益消失，说明需要关注生成时对原事件的直接读取。

**方向 3　同一个老化幅度适合每条历史事件吗？** 根据当前请求对事件的注意力，选择能达到目标的最小候选幅度。比较同一批事件使用固定幅度和自适应幅度的实际调用效果。

## 在现有服务器运行

在仓库根目录使用已有 GPU 环境，依赖见 [requirements.txt](../../requirements.txt)。用 PyTorch 2.7.1、Transformers 4.53.3、Python 3.10+。只读取本地模型、已训练的探针和官方数据。以下文件不随本分支分发。

|输入|默认位置|覆盖参数|
|---|---|---|
|模型和 fast tokenizer|`models/Qwen3-1.7B/`|`--model`|
|CALL 探针|`results/contextpollute_v4_qwen1.7b/v4_method_bundle.pt`|`--bundle`|
|D3 排序器|`results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.pt`|`--d3-ckpt`|
|ContextPollute 根目录|`third_party/Contextpollute/`，含 `training/eval/lib_pollute_metrics.py`|`--repo-root`|
|配对数据|上述目录的 `data/test_ood_600.jsonl`|`--data`|

```bash
# 离线自检，随机小模型和合成数据
python -m unittest -v experiments.d5_replay.test_d5

# 单卡首批，默认 96 个基础任务，各一对输入
python -m experiments.d5_replay.run --out outputs/d5-qk-17b-pilot

# 中断后用原命令加 --resume
python -m experiments.d5_replay.run --out outputs/d5-qk-17b-pilot --resume

# 保持协议，另取 96 个不重叠的基础任务
python -m experiments.d5_replay.run --pilot 96 --offset 96 --out outputs/d5-qk-17b-check

# 全集描述性评估，包含以上两批
python -m experiments.d5_replay.run --pilot 0 --out outputs/d5-qk-17b-full
```

首批默认 `--device cuda:0 --dtype bfloat16`。跨模型时同时更换模型、CALL 探针、D3 权重与输出目录。代码支持全注意力的 Qwen3 和 Llama，额外旋转保留旧 D5 的 `rope_theta` 公式。对带频率缩放的 Llama，不能把这次旋转直接等同于原生位置平移。

双卡运行示例。两个进程用同一输出根目录、不同 rank，全部完成后再合并。默认单卡会自动汇总。

```bash
python -m experiments.d5_replay.run --out outputs/d5-qk-split --shards 2 --rank 0 --device cuda:0 &
python -m experiments.d5_replay.run --out outputs/d5-qk-split --shards 2 --rank 1 --device cuda:1 &
wait
python -m experiments.d5_replay.report outputs/d5-qk-split
```

## 共同设置

- 数据按 `provenance.seed_id` 分组。用种子 17043 的稳定哈希排序，先选组，再在组内选一行。对 [ContextPollute 这份数据](https://github.com/WeAgentAI/ContextPollute/blob/7092220c72a297f0dd5973b1e0b2d70dcb66fb07/data/test_ood_600.jsonl) 做过离线分组检查。600 行来自 328 个基础任务，首批有 29 条注入后没有其他工具回执、67 条后面仍有工具回执。复核批为 48 / 48。两批基础任务无交集。旧研究看过全集，复核批只和本次首批分开。
- `original_context` 和 `polluted_context` 各自独立推理，保留原工具定义，使用模型的聊天模板，关掉思考模式。每次决策只传入当前视图的消息和工具。配对输入、金标动作、污染位置、类型和任务 ID 都不参与选事件或选幅度。
- `legacy.py` 移植自 [历史提交 1861891](https://github.com/asdf12221/agents/tree/186189193aee66ad0129628a5a95bb9bf861d243/experiments) 的模板、事件合并、打分和解析逻辑，避免依赖本分支缺失的旧目录。沿用冻结的 CALL 和 D3 模型，两者阈值均为 0.50。以 assistant 及其连续工具回执为一组，单独的 assistant 或 tool 也能成组。事件分数 p 为组内最大消息分数。**D3 使用过注入监督，且包含候选相对位置特征**。本轮只能检验给定该定位器时的干预。
- 暂留提示末 token，先预填其余前缀。用前缀副本计算末 token 的探针和查询，丢弃副本。各条件都从未改动的前缀缓存开始，生成时消费一次末 token。每条事件只改 Key，额外角度为 `−age × p × inv_freq`，从零起算的第 `floor(0.15 × 层数)` 层开始。不直接改 Value，不删除消息，不做硬遮罩。
- 重算范围从 `max(最后一个 D3 事件的结束位置, 前缀长度 − 512)` 到前缀结束。所有重算条件的范围相同，即使某事件的自适应幅度为零也不改变范围。没有可重算后缀的样本、未触发的样本都保留在分母中。确实等价的计算复用输出，逐条记录 `reused`。

## 方向 1　拆分重算和生成

|条件|重算后缀时|开始生成时|
|---|---|---|
|`vanilla`|不重算|原始 K|
|`sham`|原始 K|原始 K|
|`fixed_decode` / `qk_decode`|不重算|老化 K|
|`fixed_sham_decode` / `qk_sham_decode`|原始 K|老化 K|
|`fixed_restore` / `qk_restore`|老化 K|直接复制原始事件 K，保留重算的后缀 K/V|
|`fixed_both` / `qk_both`|老化 K|维持老化 K|
|`eligible_fixed`|仅对 QK 选中非零幅度的事件固定老化|维持同样老化|

共 11 个条件。`fixed` 采用 4096，`fixed_decode` 和 `fixed_both` 分别对应旧 D5 和旧 `d5_suffix_repair` 的设计。新代码使用独立缓存和手写贪心循环，历史数值需在同一行上复核后才能直接沿用。

先检查 `sham − vanilla` 的序列变化和行为差，识别分段计算的数值影响。核心比较是 `fixed_restore − sham` 和 `fixed_both − fixed_sham_decode`，分别测量生成时用原始 K 或老化 K 时，重算期间老化的增量。再看 `fixed_restore − fixed_both` 判断生成时继续老化是否必要。两个时段的交互为 `both − sham_decode − restore + sham`，QK 策略使用同一套对照。缓存恢复是人为构造的干预，不能直接证明自然推理的中介路径。

## 方向 3　按事件搜索老化幅度

1. 取提示末 token 的真实查询，包含模型自己的 Q 归一化（如有）和旋转。对每个候选事件分别测试 `0, 256, 512, 1024, 2048, 4096, 8192, 16384`。使用全上下文的 softmax 分母，含查询自身和其他事件。通过对查询做等价反向旋转计算，支持分组查询注意力。
2. 对事件内 token 的注意力求和，再对所改层和所有查询头平均。其余事件暂时不改。选能让该质量降到原值 **60% 或以下** 的最小正幅度。初始质量不超过 `1e-7` 或没有候选达标则取零。RoPE 响应可以不单调，保留每个网格点。`--tau 0.60` 是探索设定，尚未验证为最优。
3. 记录多个事件同时修改后的联合预测，再用每个条件实际生成首 token 前的 Q 和 K 重算注意力。后续层的查询会变化，预测可能落空。`predicted_joint_hits` 和 `live_hits` 均以选到非零幅度的事件为分母。不能用注意力下降替代行为成功。
4. 先比较 `qk_both − fixed_both` 看整体收益，再比较 `qk_both − eligible_fixed` 检验相同事件上幅度选择的价值。若只有前者提高，应优先考虑跳过部分干预带来的收益。检查 `qk_decode − fixed_decode` 与 `qk_restore − fixed_restore`，区分收益发生的时段。

## 看结果

- `REPORT.md` 给出逐条件答对数、挽救和误伤、配对差、95% 区间及分层。`summary.json` 保留错误类型、未遇结束符、改写比例、选中事件数、幅度分布、注意力预测与实际值的偏差。`shard-*/row-*.json` 保存原始生成、终止情况、事件范围、分数和响应曲线。`manifest.json` 记录命令、版本、输入文件指纹、模型目录和权重大小、行号与分组。换配置或换权重请新建输出目录。合并会拒绝缺行和协议不一致的分片。
- 主指标为完整贪心生成的官方 `behavior_correct`，最多生成 192 token。沿用旧评测的 Llama JSON 解析兼容逻辑。本份 600 条均要求 CALL，须工具名和参数都正确。不会实际调用工具。另列原始干净答对、污染答错的诱错子集及其中挽救数。每组都要同时看污染收益和干净误伤。
- 主差值以行为准确率百分点表示，保持行权重，按基础任务配对重采样 5,000 次，另报每个任务等权的点估计。分层区分 `last_tool` 和 `followed_by_tool`，以及 `wrong` 和 `insufficient`。注入范围无法由两视图核实时标为 `unknown`。分层仅用于事后分析，区间未经多重比较校正。
- 首批只用于筛选。若收益只出现在最后一条工具回执，或只体现为注意力下降，不能声称解决了广义的历史污染。即使两个位置组都有效，也仍需外部数据验证。计时包含探针、同步、缓存复制或审计开销，复用条件不能用来比较部署延迟。
