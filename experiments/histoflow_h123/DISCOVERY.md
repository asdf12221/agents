# 两条独立线索：局部证据竞争和跨参数延续

目标是发现可复现的计算现象。本轮不训练检测器。D0 是已完成的事后扫描，D1 与 D2 是待验证的预言。不要将随机小模型的回归测试当作实证。

## D0 已有数据中的线索

在四组旧 E15–16 的 all 网格中，扫描 to_contrast，即旧实验的端点修正方向与「指定目标写入减竞争目标写入」的余弦均值。模型层和位置均从 0 开始。位置 15 为固定 JSON 前缀即将填 code 的位置，6 和 9 有相同的空格引号 token。均值是先按基础任务组等权再汇总。该指标依赖原估计器和投影空间，不能当作写入量、决策置信度或因果效应。

| 运行 | 独立测试组 | 全局最低点 | 该层另两个同符号位置均值 | 下一层同位置 |
|---|---:|---:|---:|---:|
| 1.7B Pilot | 4 | L20 / 15，−0.083 | +0.002 | −0.038 |
| 1.7B Deep96 | 32 | L20 / 15，−0.133 | +0.006 | −0.092 |
| 4B Pilot | 4 | L24 / 15，−0.151 | −0.006 | +0.111 |
| 8B Pilot | 4 | L24 / 15，−0.196 | +0.016 | +0.113 |

1.7B Deep96 的严格答对组在 L20、L21 为 −0.237、−0.283，严格误选组为 −0.015、+0.084。不同组的来源位置、业务难度与实体可能不同。all 包含其他错误及无效格式。多个位置经事后挑选，四次运行不是四个独立数据集。尤其需要注意 to_control 在同一地标也偏负，故检验竞争证据相对于匹配无关记录的特异性很重要。

从仓库根目录运行。旧汇总表已足够复算第一条命令。第二条需要服务器上同一次运行的逐例缓存。无需模型权重。

~~~bash
E=experiments/histoflow_h123
python "$E/discovery_scan.py" results/counterflow outputs/scan
D=outputs/counterflow/qwen17/deep96
python "$E/discovery_replication.py" "$D/grid" "$D/flow" "$D/landmarks.json"
~~~

scan.csv 的 at_landmark 始终在 all 组的 to_contrast 最低点读数。不要根据每个子组重新挑层。landmarks.json 依次给固定层、下一层、差、个体负转正率、同符号对照差、无关记录对照差、两个对照差之差、固定点恰好为个体最低点的比例。区分均值翻转与个体翻转。原始旧样本只作回顾。

## 一键运行新实验

依赖沿用本目录 requirements.txt，Qwen3 标准全注意力、本地快分词器、CUDA BF16，Linux。每个模型单独目录。新脚本保留旧结果，使用独立任务种子。

~~~bash
E=experiments/histoflow_h123
bash "$E/discover.sh" models/Qwen3-1.7B outputs/discovery/17/pilot
bash "$E/discover.sh" models/Qwen3-4B outputs/discovery/4/pilot
bash "$E/discover.sh" models/Qwen3-8B outputs/discovery/8/pilot
~~~

只跑 D2 用 WRITE=0，只跑 D1 用 CARRY=0。D1 每组两种请求、每个请求最多四种前缀和六个测量层，默认 12 组。D2 每组八种请求，默认 24 组。N 指两个实验各自的基础任务数。设置 PYTHON 指定解释器。独立扩展另设 SEED 和目录。下列为探索示例，确认实验须根据先导方差确定规模，保留同一预定层与对照，不根据显著性反复加样。

~~~bash
N=64 SEED=78021 WRITE=0 bash "$E/discover.sh" models/Qwen3-1.7B outputs/discovery/17/fresh
N=24 SEED=78021 HOPS=3 CARRY=0 bash "$E/discover.sh" models/Qwen3-1.7B outputs/discovery/17/chain
~~~

回传 write/effects.json、carry/effects.json、两个 manifest 和逐组 JSON。任务组为统计单位，区间用组级 bootstrap，先导仅看方向。跨模型相同任务需配对分析。不要挑选单个最大格作为独立证据。

## D1 只改变两条记录之间的注意力分配

**问题一**　旧图的低点能否预测独立干预的敏感层？只在当前预测位置，将每个头分给两条目标记录的注意力之比乘 2 或 1/2，保持该头分给两条记录的总量、记录内比例以及其他位置不变。在输出投影后加回等价的写入差。对两条无关记录重复相同干预。记录范围含完整调用和回执。总注意力相同并不保证写入向量范数一样，需一起查看 norm。

**问题二**　是否存在字段锁定？同一历史比较 code、flag、推迟填写的 late code 和可定位的自然前缀。对每个位置都观测同一正确与竞争数字的 logit 差 M。flag 位置的数字对比只用作负对照，不能视为该字段准确率。natural 是原始自由生成轨迹的单步重放，重放偏移的行跳过并计数。token_delta 是单步选中正确数字的差值，不等于完整生成恢复。

**问题三**　相邻层是否相互抵消？在指定层与下一层做四种符号组合。第二层的偏移根据第一层干预后实际注意力重新求得。观察同时同向、反向、非加性、交互。若单层响应相反但联合与加和预测一致，只能说线性抵消。非加性还需排除饱和和量化。

预设 28 块模型测 L20，36 块测 L24，另测 ±1、±2 与 L2。主读数 odd=(M正−M反)/2。逐层数组列为目标 odd、无关 odd、两者之差、目标偶对称项、目标写入扰动范数、无关写入扰动范数、目标单步 token_delta。code_minus_flag 再减去常量字段的对应差。anchor_minus_flanks 是地标减两侧 ±2 均值；next_minus_anchor 是后一层减地标。joint 各列为目标、无关、差值。若地标不突出或无关记录同样敏感，撤回局部竞争解释。HOPS=0/1/2/3 允许用等长来源链探索难度。参数 FACTOR 默认 2，可用新目录测试更小值。

## D2 第一个字段答对后，来源会滞留到第二个字段吗？

两份记录 A、B 含 red 与 blue。交叉请求 AA、AB、BA、BB，随机化来源顺序，交换配对中只有 red 的指定来源改变，blue 请求与真值不变。equal 条件两条记录的 red 值完全一致；different 条件不同。预测 blue 时测量三个固定前缀：blue 第一个、先填常量 mark、先填正确 red。所有前缀均未包含 blue 答案。另做独立贪心自由生成。

**第一层证据**　red_first 是来源一致减切换的正确候选优势。excess_vs_constant_first 再减相同长度的常量字段对照，作为首要指标。excess_vs_blue_first 排除请求本身混杂。exact 为完整调用正确率差，blue_after_correct_red 仅统计两侧都先正确生成 red 的有效配对，同时报告样本量。正值表示来源切换更困难。

**第二层证据**　equal 条件下，固定完全相同的 red 输出前缀，交换 donor 与 recipient 在 red 键名、值和相邻分隔符对应位置的 KV，重算后续 blue 前缀。分别交换 K、V、KV。负对照使用同长度、更早的工具 JSON 前缀。历史、原请求与其余缓存保留接收者，零交换检查精度。rescue 是给切换请求注入同来源请求的缓存后的 margin 变化，damage 是给同来源请求注入切换缓存后的 margin 损失。net 是两者平均再减匹配的对照。名称只描述候选分数的方向。不能声称完整代理任务已修复。

若只在 different 中有切换成本，优先考虑前一字段可见答案的影响；若 equal 中也有成本且 KV 交换超过匹配对照，支持相同可见输出中仍有跨字段来源依赖。若对照相同，优先考虑多位置重复携带请求信息。没有显著效应时报告区间，不推断所有模型都没有该现象。
