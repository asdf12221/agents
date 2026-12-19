# 来源控制的独立探索

这组实验用 [24 组先导与旧 96 组实验的复算](history/README.md)提出假设。各分支独立于论文基线，不改原有四项研究、结果或种子。当前分支可用的实验见 `python explore.py --help`。完整代码见[汇总分支](https://github.com/asdf12221/agents/tree/codex/evidence-explorations)。

| 地位 | 问题 | 分支和实验入口 | 主要判据 |
|---|---|---|---|
| 候选 A | 排列是否改变请求控制力 | [布局](https://github.com/asdf12221/agents/blob/codex/exp-layout-control/explorations/LAYOUT.md) · `layout anchor` | 同一历史改问另一来源能否两次都答对，布局与深度在分差上能否复现交互 |
| 候选 B | 相位交换是否随布局反向 | [相位](https://github.com/asdf12221/agents/blob/codex/exp-phase-swap/explorations/PHASE.md) · `phase matrix` | 在同一任务内验证符号、剂量、非加性和行为误伤 |
| 对照探索 | 提示能救回的任务是否也更容易被错误提示带走 | [提示](https://github.com/asdf12221/agents/blob/codex/exp-cue-control/explorations/CUE.md) · `cue` | 逐条配对，区分跟随提示与遵循原请求 |

先检验 A。它同时有旧数据与配对先导支持。B 的叙事潜力来自原先被均值掩盖的异质性，但当时相位实验只覆盖每个任务的一种布局。若 B 在同任务交叉后不成立，A 仍可独立保留。提示实验不预设与相位走同一机制。一个分支若在新任务和独立模型家族重复出现，能解释完整调用、通过对应反例检查，就可以单独提名。候选不等于论文结论。

## 运行

从仓库根目录安装 `python -m pip install -r requirements.txt`。使用本地模型目录。将下面的 `layout` 换为当前分支提供的任一实验名。`--parts` 支持多个实验，逐个运行，共用一个模型。

~~~bash
python explore.py --help
python explore.py --model models/Qwen3-8B --parts layout --stage smoke --audit
python explore.py --model models/Qwen3-8B --parts layout --stage smoke
python explore.py --model models/Qwen3-8B --parts layout --stage pilot
~~~

- `smoke` 默认 1 组，种子 230510。`pilot` 为 24 组，种子 230511。`validate` 为 96 组，种子 230512。`--n`、`--seed` 可以覆盖，`--revision` 记录实际权重版本。`--audit` 只检查输入。分支间使用同一批任务，不能把模型、层和条件当作独立任务。
- 历史复算可用 `python explorations/history/recount.py`。新实验的 `validate` 留给冻结后的检验。先导中选出的方向需要独立留出数据，正式样本量按最小有意义效应与先导方差确定。现有 95% 区间均作探索性描述，不用于在众多读数中筛显著项。
- 默认 native 模板和 gap 6。`--style plain` 是额外的文本模板，要求分词配平、单 token 数字和同一输出协议。跨模型迁移前先运行输入审计。只读本地权重，贪心生成，不执行工具。
- 每次完成一组即写入 `outputs/explorations/<模型>/<阶段>-<样式>-g<间隔>-s<种子>-n<任务数>/<部件>/`。相同设置可续跑。审计目录另带 `-audit`。切换权重、代码或推理参数请另设 `--out`。每个部件生成同名 zip，包含运行清单、任务 JSON、逐条件 CSV、逐任务表和统计摘要。审计包没有模型读数。可用 `python explore.py --report <部件目录>` 从完整任务 JSON 重算。原始输出 token 保留在任务记录中。
- 每个汇总字段先在完整的基础任务内等权计算，再对基础任务等权平均。按任务有放回重采样 5,000 次，种子 49031。只有一组时不给区间。无效及其他输出保留在分母。`primary` 字段标明优先读数，未作跨分支的正式校正。

## 设计与读数

每个基础任务各有两个来源、两个物品 X 和 Y。对每个物品，两个来源给出不同数字。`q` 切换请求，`o` 交换来源次序，`v` 同时交换 X、Y 的数字分配。`alt` 只切换请求物品。`slot` 是所问物品相对同来源另一物品的顺序，`xslot` 是 X 的顺序。两个槽位在同一任务中都要运行。布局固定时切换物品必须保留相同历史。检查工具记录、候选标记、输入长度、词元计数和配对完整性。

令 M 为原先物理位置较早的数字减较晚数字的 logit 分差。B 为分别问早与问晚的 M 之差的一半，R 为两者平均值的相反数。`both` 要求早晚两次完整调用都正确。`fixed_early` 和 `fixed_late` 对应固定选择，`strict_margin_both` 只检验固定工具前缀的两次分差。两类读数分开报告。

`d0` 为直接指定，`d3` 为三跳。`s1_minus_s2` 是目标第一减第二，`depth_by_slot` 是此差的零跳减三跳。`item0` 和 `item1` 区分 X 和 Y。`fixed_history_xslot1` 与 `fixed_history_xslot2` 在同一历史内改问物品，比较所问物品排第一与第二的读数。该对比也改变物品身份，需结合反转布局后的结果一起看。

## 工作约定

各分支只提交自身实现和说明，使用相同输入检查、输出格式与统计代码。探索结果单独存放，保留反向证据与失败样本。不要根据先导事后调整正式检验，或将分支结果直接写成主线结论。
