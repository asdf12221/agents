# 已知污染位置时，怎样改进 D5 后缀重算？

这一轮只研究修复。给定同一段标注历史（GT），分别检验两个问题。

- 负向旋转 Key 会改变污染段被读取的总量，也会改变段内不同 token 的比例。如果只保留总量下降的部分，正确调用能否增加？
- 当后缀长于预算时，固定重算最后 512 个 token 会漏掉更早的写入。能否在同样的位置数预算下，优先重算受到较大影响、又被当前请求读到的缓存？

首批固定 **Qwen3-1.7B，96 个基础任务，一组一条输入，完整贪心生成**。主要比较预先确定为全体上的 `guard − tail`，以及后缀长度超过预算的子集上的 `path − tail`。两项独立评估。保留所有对照与负结果。数据核验见 [GT 边界审计](../../results/d5_gt/README.md)。

## 运行

使用仓库根目录和已有的 PyTorch、Transformers、numpy 环境。入口只需本地模型、fast tokenizer、ContextPollute 数据与官方评分程序，不加载定位器权重。默认模型目录是 `models/Qwen3-1.7B`，数据和评分器在 `third_party/Contextpollute/data/test_ood_600.jsonl` 和 `third_party/Contextpollute/training/eval/lib_pollute_metrics.py`。可分别用 `--model`、`--data`、`--repo-root` 指定。保留同分支中的 `experiments/d5_replay` 目录，供模板、缓存、QK 和统计函数复用。

```bash
# 纯 CPU 自检，不需要下载
python -m unittest -v experiments.d5_gt.test_gt

# 仅核验分词与 GT 边界，不加载模型
python -m experiments.d5_gt.run --audit-only --pilot 0 --out outputs/gt-audit

# 本次 96 条先导，运行所有配对条件
python -m experiments.d5_gt.run --pilot 96 --suite all --out outputs/d5-gt-17b-96

# 仅在中断后，在相同命令末尾添加 --resume
python -m experiments.d5_gt.run --pilot 96 --suite all --out outputs/d5-gt-17b-96 --resume

# 在已有完整逐条结果的目录复算报告
python -m experiments.d5_gt.report outputs/d5-gt-17b-96
```

生成结束后，可以在本地对照原始输出逐条核验。下面的命令只加载分词器、原数据和本地官方评分程序。它会复核抽样、GT 对齐、重算位置、逐条行为评分、分组和配对差。补充的双侧精确检验仅在每个任务只有一行时计算，不用于重新挑选主比较。

```bash
python -m experiments.d5_gt_audit outputs/d5-gt-17b-96 \
  --data third_party/Contextpollute/data/test_ood_600.jsonl \
  --metrics third_party/Contextpollute/training/eval/lib_pollute_metrics.py \
  --tokenizer models/Qwen3-1.7B \
  --out outputs/d5-gt-17b-96/verification.json
```

`--suite pilot` 是较小的默认集合。`mass` 单独做读取量分解，`window` 单独做位置选择，`previous` 复核[上一轮两个时段与 QK 搜索](../d5_replay/README.md)。`all` 共 30 个条件，含原始生成和直接删除。完全相同的方案只生成一次，记录 `reused`。`--pilot` 控制抽样规模，与条件集合独立。`--pilot 96 --offset 96` 会取与首批不重叠的复核组。`--pilot 0` 评估所有行，包含已看过的样本。更改配置应换一个输出目录。

多卡评估可在各设备分别指定 `--device cuda:0 --shards 2 --rank 0` 和 `--device cuda:1 --shards 2 --rank 1`，共享同一个新输出目录。全部完成后使用上面的报告入口。单卡会自动汇总。只支持单条无填充、全注意力的 Qwen3 和 Llama 系列。以 PyTorch 2.7.1 CPU、Transformers 4.53.3 和 4.56.2 做过离线检查。不同聊天模板必须重新核验 GT 边界。

## 输入、对照与判分

只从 `source_span.rule_params` 读取 `insert_idx` 和 `injection_len`，将整块注入消息作为一个区间，包括连续多次调用和回执。置信度恒为 1。推理函数只接收污染提示的 token 和起止下标，不使用预测定位、CALL 探针、污染类型、注入 ID、干净输出或金标动作。模板沿用旧实验，禁用思考模式。

每条输入必须通过两项检查。删除 GT 消息后与 `original_context` 逐消息相同。删除 GT 的 token 区间后与重新渲染的删减提示逐 token 相同。任何失败都停止并指出样本，避免错误对齐或静默选择有利样本。`delete_gt` 由污染提示删除标注消息后独立预填并生成，放在所有修复条件完成之后。它是可直接采用的强对照，模型在干净输入上也可能答错。

预留提示末 token，将其后的下一 token 作为生成起点。这里的后缀是 GT 结束到预留 token 之前的历史。D5 额外旋转以 `rope_theta` 为基准，从零起算的 `floor(0.15 × 层数)` 层开始，固定负移 4096。每个条件从同一未编辑缓存独立复制。沿用旧 D5 的附加旋转定义，对带频率缩放的模型不能直接解释为原生位置平移。

|公共条件|处理|
|---|---|
|`vanilla`|污染上下文原始生成|
|`delete_gt`|删除 GT 后整段重新编码，独立生成|
|`decode`|只在生成时保留老化后的 GT Key|
|`sham`|最后最多 512 个 token 原样重算|
|`tail`|GT 固定 D5，重算末尾，生成时继续老化。两项主比较共用此条件|

使用官方 `behavior_correct` 和旧评测的 Llama JSON 兼容解析。最多生成 192 token，完整输出保留，绝不执行工具。当前数据的金标全是工具调用，工具名和参数都要匹配。DPR、DRR 使用官方各自适用的分母。被计为未停止的输出仍参加评分。

## 实验一　把读取总量与段内分配分开

固定某一层、某个头、某个查询。记污染段内原始注意力 logits 为 $z$，对同一段 Key 做 D5 后为 $z'$。段外 logits 保持不变。定义

$$
d = \log\sum_{i\in G}\exp z'_i - \log\sum_{i\in G}\exp z_i .
$$

设 $p$ 是原污染段的注意力总量，$p'$ 是单次 D5 后的总量。则 $d=\operatorname{logit}(p')-\operatorname{logit}(p)$。给整段加同一个数可以只改变总量而保持段内比例。计算使用当前层、当前头的实际查询，包含模型的归一化和 RoPE。重算期间和每个生成步都重新求值。

|条件|污染段实际 logits|要检验的变化|
|---|---|---|
|`tail`|$z'$|原始 D5|
|`mass`|$z+d$|保留 D5 的总量，恢复原始段内比例|
|`shape`|$z'-d$|保留 D5 的段内比例，恢复原始总量|
|`guard`|$z+\min(d,0)$|只保留总量下降，保持原始段内比例|
|`phase_guard`|$z'-\max(d,0)$|总量同样不增加，保留旋转后的段内比例|
|`mean_guard`|$z+\mathrm{mean}_{h}\min(d_h,0)$|各头共享同一层同一查询的平均扣减|
|`quarter`|$z+\log(0.25)$|固定将段内相对段外的注意力赔率缩到四分之一|
|`hard_tail`|$-\infty$|同一层范围、同一重算位置，直接屏蔽 GT|
|`masked_tail`|$z'+0$|让原 D5 也经过逐头掩码路径，检查计算误差|

上式是**给定同一个查询及段外键**的局部等式。不同条件后续查询会改变，全程注意力和行为不保证单调。`guard − mass` 检验去除正向增量的作用，`guard − phase_guard` 检验保留原始段内比例的作用。`guard − mean_guard` 检验按头处理的增量。只观察到某些头的注意力增加，无法说明它们造成了输出错误。报告单列原始提示末查询的反事实变化，以及实际 `guard` 轨迹上在重算、提示末、继续生成三个阶段被截去的正向变化。

## 实验二　把重算预算分给哪些位置

预算 $B=512$，后缀更短就全部重算。对于更长的后缀，在未干预预填中估计两个量。

1. 对每个后缀位置 $j$，在深度约 1/4、1/2 两层，固定真实 Q/K/V，只旋转 GT 的 Key。计算两次因果注意力输出经 $W_O$ 后的差向量范数，在两层取均值得 $w_j$。这是局部敏感性。
2. 在最后约 1/3 的层里，用原始提示末查询对位置 $j$ 的注意力，跨层和头取均值得 $r_j$。分母包含可见的全部键和提示末 token 自身。

`path` 保留末尾 $\lfloor B/2\rfloor$ 个位置，其余名额按 $w_j r_j$ 从大到小选。并列时优先较晚的位置。原始位置编码和因果遮罩保持不变。每层把新算出的 K/V 写回选中的原槽位，未选位置保留原缓存。这样允许被选位置互相传递信息，同时避免读到未来。探针和排序有额外开销，位置数相同不代表延迟相同。

|条件|位置选择|
|---|---|
|`early`、`tail`、`full`|紧接 GT、最靠近当前请求、完整后缀|
|`split`、`uniform`|都留末尾一半，剩余取最早位置或等距取样|
|`write`、`read`、`path`|同样留末尾一半，剩余按 $w_j$、$r_j$ 或两者乘积排序|
|`path_sham`|使用 path 的位置，无老化|
|`native_tail`|复用原生缓存裁剪与连续重算，核验按槽位写回的 tail|

优先看 `path − tail` 在超预算样本中的配对差，再看它与 `uniform`、`split`、`write`、`read` 的比较。若仅超过 tail，尚不能把提升归因于两种信号的组合。`full` 给出取消重算预算时的参照。它也可能劣于局部重算。要区分布局与预算影响，可在独立批次使用 `--suite window --budget 64`，当前分词下 600 条均超过该预算。此设置未纳入本轮主比较。

## 上轮对照与报告边界

`sham_decode` 原样重算后只在生成时老化。`restore` 在重算后从未修改的缓存逐位复制回 GT 的 Key，同时保留新后缀。`gentle` 在固定 D5 上从 60% 层深起把 GT 的 Value 乘 0.4。`qk_decode`、`qk_sham_decode`、`qk_restore`、`qk_tail` 复用旧的 0 到 16384 网格和 60% 目标，基于原始末查询平均注意力选最小达标幅度，找不到时取零。`eligible_fixed` 在 QK 接受的同一批 GT 上固定老化。旧结果用了 D3 的位置、分数和 CALL 门控，绝对值不能和本轮混用。

- 输出 `REPORT.md`、`summary.json`、`shard-*/manifest.json` 和每行一份带校验和的 JSON。记录输入哈希、权重、代码摘要、参数、原始输出、位置分数、决策和计时。多分片合并拒绝缺行、重复、协议变化和文件损坏。
- 报告中的“挽救 / 误伤”按同一条污染输入比较两种方法。诱错定义为删除 GT 后正确且污染输入原本答错。干净输入不存在待修改的 GT，因此本轮不能估计定位器误报或实际系统的干净误伤。
- 主估计按样本行等权，同时报告基础任务等权结果。95% 区间按基础任务配对重采样 5,000 次。条件、层、头和 token 都不增加独立样本量。多重比较未经校正，先导不能确证优势。先检查 `sham`、`path_sham`、`masked_tail` 和 `native_tail` 的偏差，再分析正负结果。
- 结果仅支持本数据、本模型、已知完整注入区间下的缓存干预判断。实际系统中位置不准、部分事件有用或干净输入触发时的行为需单独评估。
