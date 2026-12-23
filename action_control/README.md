# 能否恢复 Agent 根据请求选择来源的能力？

[阶段总结与复算](../results/ACTION_CONTROL.md) · [运行入口](../run_action_control.py) · [四模型脚本](../run_action_control_suite.sh) · [配对统计](report.py)

**阶段目标**　让干预接受真实生成结果的检验。用户只换一个合法来源选择器时，Agent 应跟着切换目标参数，同时保留独立参数。三种方案平行比较，各自有独立判据。编号沿用方法讨论中的 3、4、5。[四模型 pilot 已完成](../results/action_control/)。[F14–F15](../results/SOURCE_CONTROL_FINDINGS.md#actions) 将预设主比较与事后换序、阈值复核分开报告。下文保留原实验协议。

## 从仓库根目录运行

推荐 Python 3.11，预先放好本地模型。默认使用 CUDA、BF16、eager 全注意力和原生对话模板。无网络下载，不实际调用工具。默认顺序为 Qwen3-8B、Qwen3-4B、Hermes-3-Llama-3.1-8B、Qwen3-1.7B。每个模型单独起进程，顺序执行。只有方案 4 训练小网络，基础模型始终冻结。

~~~bash
git fetch origin
git switch codex/agent-control-feasibility
python -m pip install -r requirements.txt
bash run_action_control_suite.sh smoke
bash run_action_control_suite.sh pilot
~~~

建议先在 8B 检查，再扩展到另外三个模型。相同命令可断点续跑。单模型和拆分实验的示例各自独立。

~~~bash
AUDIT_ONLY=1 bash run_action_control_suite.sh pilot models/Qwen3-8B
bash run_action_control_suite.sh smoke models/Qwen3-8B
bash run_action_control_suite.sh pilot models/Qwen3-8B
STUDIES="3 5" bash run_action_control_suite.sh pilot models/Qwen3-8B
python run_action_control.py --stage pilot --studies 4 --model models/Qwen3-4B
~~~

`AUDIT_ONLY=1` 仅核对分词、任务和对齐。smoke 默认先核验再推理。单模型直接用 Python 入口可加 `--audit` 或 `--device cpu`。脚本支持 `OUT`、`PYTHON`、`DEVICE` 环境变量。请勿启动多个进程同时写同一个模型和阶段目录。全套计算包含多次完整解码，先看 smoke 的耗时与显存。smoke 没有监督样本时仍可检查其余流程。

## 任务、独立性与数据切分

[任务生成器](tasks.py)沿用原有 lookup 和 submit。两个来源分别报告同一物品的不同一位 code，各自还有另一个物品的回执。固定 6 条填充，直接指定终端来源，目标物品放在来源内部第一位。每对两问仅改变一个选择器 token。训练和测试均反平衡两种数字映射和两种来源顺序。声明次序、独立字段的来源、目标物品变体按 family 的不同二进制位轮换。各模型共享语义任务，单独分词、训练和统计。

|阶段|训练任务数与种子|测试任务数与种子|每任务取值和顺序组合|训练对数|测试对数|
|---|---|---|---:|---:|---:|
|smoke|1，2578101|1，2578102|1|2|5|
|pilot|96，2578103|64，2578104|4|768|1,280|
|validate|256，2578105|192，2578106|4|2,048|3,840|

只运行方案 3、5 时跳过训练。训练仅用 Wide、Back，每个模型的测试包含以下五种条件。程序核对历史哈希在两部分不重合。pilot 每个条件有 256 对、512 次基线调用，统计聚类单位为 64 个任务。旧结果用了不同任务和每任务 8 个变体，须在新基线上重测。

|条件|改变什么|用途|
|---|---|---|
|wide|两组相关记录之间放全部填充|检查是否牺牲另一种布局|
|back|把一半填充移至第一组前，保持晚组位置|预设主比较，包含各模型原本就成功的样本|
|clean0、clean1|从 Back 改一个非目标来源的回执数字，使两来源一致|分别只取要求早、晚记录的那一问与原冲突样本配对|
|join|沿用 Back，独立指定另一物品及来源填入 flag，mark 仍为 0|测试未训练的双参数组合，检查非目标字段误伤|

`clean0`、`clean1` 的两问都保存在逐对表，只有上表指定的一侧进入匹配估计。若对应无冲突调用正确、Back 误选竞争数字且其他字段正确，计作一次冲突诱发误选。该子集只做次要诊断。join 中另一物品已成为必要证据，故对该物品的干预在此是干扰测试。

## 方案 3　分开控制 Attention 直接写入和 MLP 输入

**问题**　旧回放中，使用纠错轨迹的后段 MLP、保留原始后段 Attention 经常更好。允许所有后续层自由重算时，这个优势还能存在吗？

[实现](intervene.py)在自然生成首次到达 code 值引号后，只编辑预测下一 token 的一次前向。若两问未到边界或已生成的 token 前缀不同，则两问沿用原始结果。基线重放必须逐 token 一致。令每头在早、晚回执上的注意力质量为 a、b。两问原本的 log(a/b) 为 u、v，向每问加入相同的 −clip((u+v)/2,−2,2)，每头保持 a+b 不变。以当前分支的实际权重和 V 重算投影增量 Δ。生成另一请求依靠已知的二选一结构，不读取正确数字。

设 h 为当前层输入、A 为原注意力输出、M 包括 MLP 前归一化。每层计算为

~~~text
h' = h + A + s Δ + M(h + A + t Δ)
~~~

|臂|s|t|操作|
|---|---:|---:|---|
|base|0|0|原始贪心生成|
|direct|1|0|只改直达残差的部分|
|private|0|1|主方案，只给 MLP 看校正后的证据|
|full|1|1|传统完整调整|
|hybrid|分段|1|近段 full、远段 private，检验旧 110 能否在线重现|
|sham|0|1|在另一物品上按同样规则校正|

从零计层，枢轴为 round(2N/3)，极小模型限制到 1 至 N−4。编辑枢轴之后的层并平分近、远段，36 层时为 25–29、30–35。多层条件下各分支后续状态可以改变。只有单层固定输入时可以把两条写入当作同一个局部 Δ 的独立开关。

另做两种冻结回放。replay 取 full 的远段 MLP，其余输出取原始轨迹。replay110 仅远段 Attention 取原始，其余取 full。对比回放和动态重算。如果只有回放有效，结论止于局部写入可以利用。两个回放依赖额外轨迹，不计为在线方法。

## 方案 4　从整次纠错失败的计算中学习

**问题**　失败尝试里可恢复的局部写入，能否帮助一个只看当前请求的学生纠错？Flow Matching 的额外计算是否有收益？

1. 训练时计算 full、replay。将远段各层 MLP 输出差累加为 D，在原始 KV 路径上仅向最终归一化前残差加 D，重新贪心完成调用，记为 bridge。若回放有效而 bridge 失败，就排除该正例并统计流失。
2. 仅当 replay 和 bridge 都实现完整双对，才给基线错误的那一问提供 D。按 full 是否双对分为 full_success、full_failure。分组按请求对，某一问可能在 full 下已经正确。所有可配对的原本正确调用学习零增量。无正例或无恒等样本返回 insufficient_supervision。模型从未见过测试标签。
3. [学生实现](learn.py)使用当前问的枢轴残差、末端残差与远段 MLP 写入和。训练集内投影到至多 96 维条件、64 维目标。正样本与恒等样本总权重各一半，输出范数截到训练正例的第 95 百分位。测试时预测只用单问原始状态，不依赖配对成功。测试中教师分支仅作比较。
4. 比较正例均值、岭回归、两层宽 128 的 MLP 和同参数量条件流。流从零修正沿 tD 训练，以 D 为速度目标，推理使用四步 Euler。MLP 一步回归相同目标。两者使用相同训练样本、抽样种子和训练轮次，默认 32 轮，拟合种子 2578199。另报带岭分类门控的 flow_gated。
5. flow_success 只使用 full 成功的正例。flow_matched 保留相同总量，按两组比例用失败正例随机替换一部分成功正例，至少一条，恒等集合一致。记录实际替换数与独立任务数。两组之一为空时跳过对比。此对照仍包含样本难度差异。总体正例多带来的增益和失败样本的额外价值分开判断。

若线性或普通 MLP 达到相同效果，优先保留更简单的学生。模型只在 code 即将生成时修正一次。不能由此推断自然推理服从学得的流。

## 方案 5　自适应 RoPE 虚拟老化

**问题**　不看答案，只根据请求响应和局部位置敏感性，能否选对虚拟位移的方向？固定惩罚靠后记录在不同模型上可能产生相反效果。

[相位策略](phase.py)在层区间 [floor(N/3), floor(N/2)) 处理选择器到请求末端期间，临时将早、晚两组目标 K 分别旋转 +d、−d。V、实际 token 顺序与因果掩码保持不变，随后还原 K。生成时仅保留请求处理带来的下游变化。需要静态全维 RoPE。

- 取 d 为 0、−32、+32。每个中心再测 d±4。两问共 18 次探测，在相同人工 code 前缀上获得全词表下一 token 分布。
- 请求响应 Jq 是同一 d 下两问分布的 Jensen–Shannon 散度。位置敏感度 Jp 是同一问 d−4 与 d+4 的散度，再对两问平均。风险诊断取 Jp/(Jq+0.000001)。以 Jq−Jp 为效用，仅允许 Jq 不降低的候选。效用提升不足 0.0001 时保持原样。
- 完整调用重新从自然起点生成，比较 adaptive 和固定正、负位移。phase_reverse 在同一触发集合反向移动，phase_other 改另一物品，phase_digit 只在自然数字边界使用相同层段的选定偏移。零偏移时沿用原始结果。固定前缀探针只决定偏移，不参与任务成功计数。
- 报告每个方向的触发数和风险区分冲突误选与正确调用的条件 AUROC。两问共享诊断，AUROC 仅描述。Jq 变大也可能意味着两问稳定地答反，必须检查完整调用。

## 决策规则与输出

**主读数**　Qwen3-8B 的 Back 完整双对率相对原始生成的配对差。4B 检查效应反向或复现，Hermes 检查跨架构，1.7B 检查容量边界。各模型独立报告。输出中 delta 是比例差，乘 100 转为百分点。所有输入保留，格式错、截断和错字段均不能算成功。比较按 family 整簇配对重采样 5,000 次，种子 2578198。区间是条件于固定训练结果的描述性 95% 区间，不覆盖重新训练方差和多重选择。

**试验筛选标准**　以下门槛是本轮预先选择的工程取舍。每个模型分别筛选。至少 16 个任务出现匹配的诱发误选，匹配无冲突基线正确和 join 基线 flag 正确均至少 64 次。方案 3 要求 Back 配对编辑覆盖率至少 90%，方案 4 要求正监督来自至少 16 个训练任务。低于门槛返回 insufficient_support。smoke 不筛选。

- 三个主臂分别为 private、flow、adaptive。Back 相对基线至少净增 3 个百分点，救回至少一次明确诱发误选。原本正确的匹配无冲突调用被改错的比例至多 2%，原本正确的 join flag 误伤至多 5%。
- private 还须在 Back 超过 full、direct 和 sham。flow 超过均值、线性和 MLP。adaptive 超过正负固定、反向和另一物品。逐一保留差值和区间。flow_matched 对 flow_success 的增量单列，替换失败正例来自不足 16 个任务时标记支持不足。
- advance 表示值得独立复核。review 时先看覆盖、误伤、跨布局和简单对照。若仅一个模型通过，结论限该模型。若只有教师回放成功、探针正向或个别事后臂获益，保留观察，暂停方法主张。validate 使用独立种子重新训练，沿用筛选器。若要用于论文确证，应在首次运行 validate 之前锁定拟保留的主比较、校正和实际效应界限。

默认结果位于 `outputs/action_control/<模型>/pilot-345/`。每个 family 原子写入 `train/` 或 `test/` 的 json.gz，含调用 token、分臂判定、探针、计时与前向次数。训练特征和学生权重单独保存。manifest 固定代码、权重、配置、模板、命令和版本。版本变更时用新的 OUT。不要向他人发送训练特征或权重。

- `summary.json` 含 views、matched、screen、cost。cost 统计所有对照一起运行的测试成本，依次为前向次数与输入 token 数，seconds 为实测总秒数。训练和学生的 CPU 运算没有单独折算。
- `training.json` 记录监督来源、支持度和实际训练的学生。`pairs.csv` 每行是一对请求在一个实验臂下的结果，不能将各行视作独立任务。
- Bash 入口核对模型间测试语义键，写出 `outputs/action_control/pilot-345.csv` 和 `pilot-345.zip`。后者只含紧凑表与清单，重新汇总相同阶段、相同编号时更新该文件。保留服务器上的原始检查点以供抽查。单模型 Python 运行可用下列命令重算和打包。

~~~bash
python run_action_control.py --report outputs/action_control/Qwen3-8B/pilot-345
python run_action_control.py --collect outputs/action_control/Qwen3-8B/pilot-345
python -m unittest discover -s tests
python -m unittest action_control.test_protocol
python -m action_control.test_models models/Qwen3-8B
python experiments/histoflow_h123/test_pollution.py models/Qwen3-8B --tiny
~~~

**适用边界**　实验假定已有结构化工具记录、两个合法来源及目标物品跨度。方案 3、5 还需要构造请求对。受控一位数字任务可以排查错误来源及副作用，尚不能代表开放世界多步骤 Agent。三种方法的推理预算不同，跨方法比较须并列报告开销。
