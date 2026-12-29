# HistoFlow + ThermoLoop v6

**Agent 隐式上下文污染的定位与修复**

[方法原理](#method) · [五模型结果](#results) · [运行与复核](#run) · [v6 代码][engine] · [原始数据表][factorial] · [研究记录](#history)

用户确认修改订单地址。历史里有一次同名工具调用，订单号和街道都对，却漏了邮编。工具已经返回校验失败，Agent 再试时仍可能沿用缺少字段的调用。**同一条历史既有可用的参数，也有可能被重复的错误。怎样保留前者，同时减少后者对下一次调用的影响？** [查看这个任务的早期实验记录](docs/METHOD.md#case)

HistoFlow 从模型内部的读写轨迹中找出可疑的工具交互。ThermoLoop 临时降低模型对这轮历史的注意力，检查草稿中的哪些决策发生了变化，再决定是否重新生成。基础模型保持冻结，定位器只在干净历史上训练。推理时无需污染位置、正确答案或配对的干净对话。

> **v6 Role F15** 在 ContextPollute 的五模型评测中，将同域设置下的污染侧正确率从 **53.60% 提至 56.65%**。在原本干净时答对、加入污染后答错的 170 对中，同域定位器救回 **65 对**，跨域定位器救回 **47 对**。两种设置分别有 **19** 和 **21** 个原本正确的干净输出被改错。

<a id="method"></a>

## 方法原理

```mermaid
flowchart LR
    A["历史调用与回执"] --> B["HistoFlow<br/>按轮次排出候选"]
    B --> C{"临时削弱后<br/>是否通过审计？"}
    C -->|通过| D["逐头削弱并重新生成"]
    C -->|未通过| E["保留原始草稿"]
    D --> F{"工具结构是否变差？"}
    F -->|是| E
    F -->|否| G["采用新调用"]
```

### 1. HistoFlow 如何找到可疑历史？

在预填充的最后一个位置，从 Transformer 的 **8 个层深**读取每条历史消息的 **10 维特征**，包括注意力集中程度、写入残差流的强度和相邻层写入方向的变化。每条消息由此得到一条 $8\times10$ 的轨迹。横轴是模型深度，后面的审计另沿生成位置进行。

| V2M-Role 的两个分数 | 用干净历史学习什么 | 如何识别异常 |
|---|---|---|
| Flow Matching | 从高斯噪声到正常轨迹的条件速度场。调用和回执互为配对信息。 | 比较预测速度与目标速度，先平均残差向量，再取范数。 |
| Turn-Masked NLL | 结合先前层的变化与其他轮次的消息，用 Student-t 分布预测当前层的特征残差。 | 从参考池排除当前整轮，对后 6 个深度点的负对数似然取平均。 |

两个分数用干净校准集分别标准化，再等权融合。一次助手调用和紧随其后的工具回执组成一轮，**轮内最高消息分决定排名**。Role 保留消息角色，去掉了历史与请求的显式词汇重叠特征。排名决定先检查谁，是否改写由下一步决定。

[轨迹特征](docs/METHOD.md#locator) · [Role 定位器][locator] · [轮次评分与排序][ranking]

### 2. ThermoLoop 如何判断这轮历史是否值得削弱？

模型先正常生成一份工具调用草稿。随后沿着**同一份草稿的前缀**，分别计算原模型的下一词分布 $p_t$ 和临时削弱候选轮 $i$ 后的分布 $q_{i,t}$。对所有审计位置计算

$$
A_i=\sum_t D_{\mathrm{KL}}(p_t\Vert q_{i,t})\,[H(q_{i,t})-H(p_t)].
$$

例如，干预几乎不改变 JSON 括号的预测，却显著改变了邮编位置的分布。KL 权重会让邮编位置对总分产生更大影响。若这些位置整体变得更确定，分数就会下降。

- **接受干预**需要出现有效的首选 token 翻转，并且 $A_i\leq 0$。首次翻转前及该位置的未干预预测必须与原稿一致。
- **检查第二名**仅在第一名没有有效翻转时发生。若第一名已改变决策但熵判据未通过，保留原稿。每次最多削弱一轮。

熵下降也可能伴随自信的错误。审计只决定是否尝试修复，最终效果由重新生成的工具调用评分。[审计实现][audit] · [候选选择][select]

### 3. 如何削弱影响并保留其余历史？

审计和修复使用相同的逐头注意力操作。设某个头分给候选轮的注意力总量为 $m$，对该轮所有 token 的注意力 logits 加上相同偏置

$$
b=\log\frac{\tau(1-m)}{1-\tau m},\qquad \tau=0.15.
$$

在没有触发数值截断时，这会把该轮的注意力质量变成 $\tau m$。例如，原来占 40% 的一轮会降到 6%。其他位置之间的相对权重保持不变。

**F15** 从零起始的第 $\lfloor 0.15L\rfloor$ 层开始干预，$L$ 为总层数。**F00** 从第 0 层开始。这里的 15% 决定起始层，公式中的 15% 决定注意力保留比例。

通过审计后，模型复用原始预填充 KV 缓存，在干预下重新贪心生成，无需重算历史后缀。**SchemaGuard** 根据工具定义检查名称、必填参数和类型等。若结构等级下降，系统退回原稿。结构检查无法保证参数值符合用户意图。

[逐头抑制][attention] · [重新生成][generation] · [结构检查][guard]

<a id="results"></a>

## 五模型结果

[固定快照 `fed0ba9`][snapshot] · [五模型分组汇总][factorial] · [开发批次][explore] · [外部评测][external]

ContextPollute OOD 的 **328 个任务族**各取一对干净与污染历史，每个模型都评估同一批任务，共 **1,640 个模型与任务组合、3,280 个视图**。未干预时有 170 对干净正确、污染错误，称为**污染诱发错误**。救回表示干预后污染侧答对，不要求定位排名命中注入标签。

**IN** 使用 ContextPollute 的干净历史拟合定位器。**OUT** 使用 BFCL 和 IPI 的干净历史拟合定位器。两列都在 ContextPollute 上评估，使用同一份未干预对照。

| 配置 | IN 诱发救回 /170 | OUT 诱发救回 /170 | IN 综合提升 | OUT 综合提升 |
|---|---:|---:|---:|---:|
| v5 Replay0 | 54 | 40 | +1.52 pp | **+1.59 pp** |
| v6 Lex F15 | **65** | 44 | +1.59 pp | +1.40 pp |
| **v6 Role F15** | **65** | **47** | **+1.62 pp** | +1.46 pp |
| v6 Lex F00 | 59 | 37 | **+1.62 pp** | **+1.59 pp** |
| v6 Flow Role F00 | 53 | 39 | +1.52 pp | +1.43 pp |

综合正确率将干净与污染视图等权计入。提升以未干预的 1,839/3,280 为参照，按原始计数计算，pp 表示百分点。各行均启用 SchemaGuard。Lex 加入词汇重叠特征，Flow Role 仅使用 Flow 分数。v5 Replay0 是本轮使用旧审计规则、关闭后缀重算的对照。

**为什么重点介绍 Role F15？** 在表中，它的同域诱发救回数并列最高，跨域救回数最高。跨域综合表现则由 Lex F00 和 v5 Replay0 并列领先。不同指标对应不同的使用目标。

### Role F15 的收益与代价

| 实际生成结果 | 未干预 | IN | OUT |
|---|---:|---:|---:|
| 污染侧正确 /1,640 | 879（53.60%） | 929（56.65%） | 919（56.04%） |
| 干净侧正确 /1,640 | 960 | 963 | 968 |
| 两侧均正确 /1,640 | 790 | 845 | 827 |
| 污染侧由错变对 / 由对变错 | — | 74 / 24 | 62 / 22 |
| 干净侧由错变对 / 由对变错 | — | 22 / 19 | 29 / 21 |
| 诱发错误救回率 | — | 65/170（38.24%） | 47/170（27.65%） |

同域设置下，污染侧的 74 次救回包含 65 个诱发错误和 9 个原本两侧都错的样本。再扣除 24 次误伤，净增加 50 个正确调用，相当于污染侧 **+3.05 个百分点**。

<details>
<summary><strong>逐模型结果与验证范围</strong></summary>

每个模型 328 对。救回分母为该模型原本出现的诱发错误数。

| 模型 | IN 救回 | OUT 救回 | IN 综合变化 | OUT 综合变化 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 23/52 | 14/52 | +2.29 pp | +0.46 pp |
| Qwen3-4B | 10/25 | 2/25 | +1.68 pp | −0.15 pp |
| Qwen3-8B | 7/19 | 5/19 | −0.61 pp | −0.30 pp |
| Llama-3.2-3B-Instruct | 4/8 | 3/8 | −0.15 pp | 0.00 pp |
| Llama-3.1-8B-Instruct | 21/66 | 23/66 | +4.88 pp | +7.32 pp |

- **模型差异**　OUT 合计净增 48 个正确视图，Llama-3.1-8B 单独净增 48 个，其余四个模型的变化相互抵消。两个 8B 模型表现方向不同。
- **数据划分**　`pilot + check` 共 960 对，`fresh` 共 680 对。Role F15 在 `fresh` 上的 IN / OUT 综合提升为 +1.32 / +1.10 pp。该批任务在往轮已使用，结果属于探索性验证。
- **跨数据集**　[外部实验][external]只覆盖 Qwen3-1.7B 的全层版本。BFCL 237 对、IPI 278 对分别救回 0/4、0/2 个诱发错误。评测对象是目标工具调用，完整多轮任务表现仍待验证。
- **定位与修复**　[独立定位消融][stage1]中的 `v2m_role_pure_k2` 尚未接入本表的闭环。表中 Role F15 读取 `v2m_role` 分数。注意力变化或输出恢复本身不足以确定哪条历史造成了错误。

</details>

<a id="run"></a>

## 运行与复核

**只查看结果**可直接打开[五模型 JSON][factorial]，查找 `FULL_ALL5_1640` 或 `FRESH_ALL5_680`，再选择 `in` 或 `out` 下的 `v2m_role_v6f15_klonly_sg`。`P`、`C`、`B` 分别表示污染正确、干净正确和两侧均正确，`IR` 为诱发救回，`CH` 为干净误伤。

**查看实现**请使用 [v6 固定提交][snapshot]。`main` 保留了 [v5 Dual-HR 比较基线](baseline.json)，根目录的 `python baseline.py` 读取旧版三模型结果。两次运行的样本与原始输出存在差异，比较 v6 时请使用上表同批的 v5 Replay0。

<details>
<summary><strong>在独立目录查看 v6，并运行 Qwen3-1.7B 示例</strong></summary>

在本仓库的 Git 工作目录中执行以下命令，保留当前分支。

```bash
git fetch origin refs/heads/exp/thermoloop-v3
git worktree add --detach ../agents-v6 fed0ba99d01acd2abb8e287a48dff02ccdf669d3
cd ../agents-v6
```

推理需要 PyTorch、Transformers、支持 BF16 的 GPU、本地模型、数据、评分器、轨迹缓存和同模型的历史定位分数。仓库发布了汇总和实现，未随附模型、逐条对话及缓存。运行前按[代码中的模型路径][weights]放置权重。下面的 `ROOT` 为数据根目录，`DET_CACHE` 为含有 `v2m_role` 分数的 JSON 文件路径。

```bash
python -m experiments.c8_d5.run_thermoloop_v6_pure \
  --root "$ROOT" --model qwen3_1.7b --dataset cp --batch fresh \
  --det-cache "$DET_CACHE" --regimes in out \
  --locked-depth f15 --locked-op uni_head --locked-tau 15 \
  --locked-gate ok_kl_only --locked-k2 k2_pure \
  --out outputs/v6-role-f15-17b-fresh
```

[运行入口][engine]会同时评估多个定位器。需显式指定 `ok_kl_only`，默认的 `ok_kl_dh` 还要求首次翻转处的熵不增加。本例生成的 `summary.json` 在 `all.arms` 下使用 `v2m_role_v6_pure_sg_in` 和 `v2m_role_v6_pure_sg_out`。五模型汇总另用包含 `f15_klonly` 的名称区分配置。

</details>

<a id="history"></a>

## 研究记录

- [实验脉络](docs/EXPERIMENTS.md) · [历史分支索引](docs/BRANCHES.md) · [证据索引](results/README.md)
- [v5 方法与案例](docs/METHOD.md) · [v5 对照与逐条复核](results/dual_hr/README.md) · [v5 运行手册](docs/REPRODUCE.md)
- [研究进度](STATUS.md) · [协作约定](AGENTS.md)

[snapshot]: https://github.com/asdf12221/agents/tree/fed0ba99d01acd2abb8e287a48dff02ccdf669d3
[engine]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py
[locator]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/turn_rank_v3.py
[ranking]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L324-L337
[audit]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L141-L189
[select]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L549-L576
[attention]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L91-L138
[generation]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L262-L281
[guard]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v45_dual.py
[weights]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/experiments/c8_d5/run_thermoloop_v6_pure.py#L82-L89
[factorial]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/results/c8_d5/thermoloop_v6_pure/factorial_1640_summary.json
[explore]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/results/c8_d5/thermoloop_v6_pure/explore_pc960_summary.json
[external]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/results/c8_d5/thermoloop_v6_pure/final_v6_pure_summary.json
[stage1]: https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/results/c8_d5/thermoloop_v6_pure/stage1_detrick_30cell.json
