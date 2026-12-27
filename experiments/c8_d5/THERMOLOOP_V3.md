# ThermoLoop v3 实验协议

本轮保留 HistoFlow C8，通过改变 Flow 看到的参照和条件来优化定位。定位主对照是 **c8_linked 与 c8**，闭环主对照是 **v3_local 与 v2 的 c8_strict_tau15**。先定位一轮工具交互，再检查它是否改变模型原本准备输出的动作。若能找到可信的首次分歧，就只替换那个 token，然后恢复正常生成。这个处理可能保护后续字段，也可能无法改完多 token 实体。两种结果都会记录。

## 旧数据给出的三个问题

[六份 v2 汇总](../../results/c8_d5/thermoloop_v2) 对应 192 个基础任务，每个任务在 3 个模型上重复。分母有 576 对输入，包含 52 次原始模型干净正确、污染错误的情况。同域 C8 单条消息修复、整轮修复、Strict 分别救回 3、13、19 次。已知完整注入区间时，持续削弱救回 38 次。这是给定算子的对照，不能视为任何方法的性能上限。

- **定位**　原版按一轮内的最高消息分数排名。若调用看起来正常，回执对决策的影响却与该调用不相称，能否借助两者的关系提高定位命中率？
- **验证**　v2 在草稿前 64 个 token 中找任意翻转，在 KL 最大处判断熵变化。两者可以发生在不同位置。若早已发生分歧，后续强制喂回原草稿的预测未必代表模型会自然到达的状态。
- **修复**　原来持续削弱直到生成结束。若只改变第一处选择，能否保留后续仍有用的历史信息？若单独削弱定位第一名无效，按排名累加后能否改变决策？

本轮尚无新的真实模型成绩。Pilot 与 Check 都参与过上轮分析，两批均用于开发复核。只将冻结设计后未用过的任务视为新增证据。

## 在 node01 上运行

从本分支**仓库根目录**执行。代码和大模型资源可以分开。以下用已存在的 commcp 环境和 steering-agent 资源树。模型文件、C8 原生缓存、CP 原始数据和官方评分器均从本地读取。只使用自己生成且可信的缓存。程序不执行模型生成的工具调用。

~~~bash
R="$HOME/icml2027/projects/steering-agent"
PY="$HOME/icml2027/.envs/commcp/bin/python"
RUN=experiments.c8_d5.run_thermoloop_v3
"$PY" -m "$RUN" --root "$R" --model qwen3_1.7b --batch pilot --regimes in out --full --out outputs/hf-v3-17b-pilot
~~~

首轮直接跑上面一条即可。单卡可通过 CUDA_VISIBLE_DEVICES 选择。--regimes in out 同时评估同域与留出目标数据集训练。资源树里只有 CP 缓存时，只用 --regimes in。同一设置中各消融共享预填、草稿、反事实检查和相同的重新生成结果。首次启动生成 manifest.json。中断后在完全相同的命令末尾加 --resume，模型、代码或检测分数变化会拒绝混用旧记录。使用不同目录保存不同实验。提交 f03b095 的外部回归和反事实重排已移除，请为当前版本使用新目录。

### 可选的快速检查

~~~bash
"$PY" -m "$RUN" --root "$R" --batch pilot --audit --out outputs/hf-v3-align
"$PY" -m "$RUN" --root "$R" --batch pilot --limit 2 --regimes in out --full --out outputs/hf-v3-smoke
"$PY" -m "$RUN" --root "$R" --rank-only --batch pilot --regimes in out --out outputs/hf-v3-rank-pilot
~~~

--audit 检查分词、缓存、配对和 CP 删除注入区间的恒等关系。--rank-only 从缓存拟合并评估全部定位器，不加载大模型做生成。通过 --locator c8、c8_masked 或 c8_linked 选择 v3 修复使用的固定排序，默认 c8_linked。两种运行都保留全部定位对照。若要留出新数据，请勿用 all 选模型。

### 第二批和跨模型验证

~~~bash
for MODEL in qwen3_1.7b qwen3_4b llama32_3b; do
  for BATCH in pilot check; do
    if [ "$MODEL" = qwen3_1.7b ] && [ "$BATCH" = pilot ]; then continue; fi
    "$PY" -m "$RUN" --root "$R" --model "$MODEL" --batch "$BATCH" --regimes in out --full --out "outputs/hf-v3-$MODEL-$BATCH" || break 2
  done
done
"$PY" -m experiments.c8_d5.v3_report --out outputs/hf-v3-pooled outputs/hf-v3-17b-pilot outputs/hf-v3-qwen3_1.7b-check outputs/hf-v3-qwen3_4b-{pilot,check} outputs/hf-v3-llama32_3b-{pilot,check}
~~~

- 按原规则用 17043 排序抽样。pilot 取前 96 个家庭，check 取接下来 96 个，both 取两批。fresh 取第 192 个家庭之后的剩余家庭，每个家庭一个代表，请先用 --audit 确认可用数。all 是全体原始行。同一任务可能有多个变体。fresh 只保证与前两批家庭不同，是否曾用于其他开发需另查。
- 每个种子单独输出，默认 42。汇总脚本拒绝重复模型与样本、混用种子、规则或数据。保留单模型、单批结论。模型重复和污染变体都按 family 一起重采样。
- --dataset bfcl 或 ipi 需 --batch all，可用 --bfcl 指向 BFCL 数据目录。沿用旧版的末轮首个可解析参考调用匹配，单列被排除条目，不等于官方多轮执行分数。留域训练按缓存 sid 排除目标测试家庭和跨域 fit/cal 重合家庭，排除数在 detector.json。InjecAgent 原有解析器不能可靠评价 ReAct，本轮不将它作为生成评测目标。
- 可用 --weights 指定模型目录。模型、分词器与 R4 缓存需对应。支持全注意力 Qwen3 与 Llama。--device cpu 供离线微型模型测试使用。

## 方法与对照

### 一　HistoFlow 如何定位异常交互

问题是，某次调用和回执同时影响当前决策时，两者互相充当正常参照会不会掩盖异常？另一种可能是，两者本来就应共同增强。把另一方作为条件也可能把真正的污染解释掉。下面按步骤检验。

**固定部分**　复用 R4 原生消息轨迹，每个事件 8 个深度、每深度 10 个经过长度校正的特征。原始 C8 把 Flow Matching 残差和层级 Student-t 负对数似然（NLL）分别用干净校准集的中位数和四分位距标准化，再等权融合。所有版本共享同一个原始 NLL 模型与分数，保留原版的数值下界。调整仅发生在 Flow 侧，NLL 侧仍可能用到同轮消息。训练集和校准集只用干净历史。各 Flow 使用相同种子、90 轮训练、相同的速度预测损失、EMA 与评分时间点。

| 版本 | Flow 拟合的轨迹及所见信息 | 验证问题 |
|---|---|---|
| c8 | 原版逐消息留出，对同一历史的其他消息取参照 | 保留旧 C8 基线 |
| c8_masked | 对成对消息，先从参照中去掉本次调用和紧随的全部回执，再构造目标和参照统计 | 整轮留出是否改善定位 |
| c8_zero | 在 c8_masked 上加配对标记和全零的轨迹通道，训练与评分时都置零 | 控制额外通道、网络初始化和配对标记 |
| c8_linked | 与 c8_zero 同规模，调用以回执轨迹均值为条件，回执以对应调用轨迹为条件 | 另一方的实际轨迹是否有增量信息 |

用消息角色和相邻顺序分组。设一轮的索引集合为 U，轨迹为 Z。对其中的消息 i，令 b 为 U 以外消息轨迹的逐维中位数，Flow 目标为 X_i = a (Z_i − b)。轮外只有一条消息时沿用 0.35 的缩放，其余情况取 1。无外部消息时令 b = 0，外部统计置零。轮外优先取同角色消息，没有时用全部轮外消息。对这些消息的 Z − b 计算中位数和 1.4826 倍的绝对中位差，避免从包含目标的旧残差间接引入同轮轨迹。c8_linked 的额外条件使用同一中心和缩放后的 X。单独消息保留旧版输入，配对标记和额外通道置零。重新拟合后的单独消息分数也可能变化。上述留出仅操作已提取的轨迹，原始前向计算仍能读取全部上下文。

**诊断**　fm_c8、fm_masked、fm_linked 给出 Flow 分支单独排名，nll 是共享分支单独排名。原版的 p 值只供旧版触发对照。detector.json 记录干净训练和校准中的交互轮数。如任一为零，所有改版回退到原版并标记 linked_enabled=false，不能当作有效改版实验。新代码每个训练域最多拟合四个 Flow 和一个共同 NLL，单条调用接口也会计算各排名用于核查。

**固定排名**　每轮取内部最高消息分数，相同分数沿用 v2 的后轮优先。排名只来自已冻结的定位器。回执 ID、GT、污染类型、数据集名称、长度、最近位置均不作为新增输入。内部状态仍可能携带这些信号。recent、longest、max_attention 分别按最近一轮、整轮长度、最后层注意力总量排序，只作对照。

### 二　检查真正的首次分歧

在同一草稿前缀上运行无偏置与削弱两次前向计算，使用相同的 Attention 实现。检查完整草稿，最多 192 个输出位置。提前结束时也检查预测 EOS 的步骤。多种终止符互换不算翻转。若无偏置重算到第一次分歧为止未能复现原始贪心输出，弃用该翻转。前缀一致只是一项数值检查，不能保证整个反事实自由生成和固定前缀计算完全相同。

先找首个最高概率 token 不同的位置 j，再判断该位置干预后预测熵是否不增。先检查第一名。仅当它没有翻转且没有数值漂移时才试前两名联合干预，仍无翻转再试前三名。首次翻转或数值不一致都终止搜索，即使熵上升也不继续试。--top-k 1 可以限定只处理第一名，默认 3。不单独改选第二或第三名。每条历史保留独立 token 区间，绝不跨过中间用户消息一并削弱。沿用 D5 的多区间偏置规则，每个区间根据原始注意力质量分别计算偏置，再一起归一化。共享偏置不承诺每个头或每个区间恰好缩至 15%。

### 三　保持候选和门控相同，比较修复方式

- **joint_continuous** 依照 D5 从头重新生成，始终削弱选中历史。
- **v3_local** 保留分歧之前的原始草稿，在首个分歧处采用反事实首选 token。随后用未修改的历史缓存和已改写的前缀重新计算生成段，解除削弱并自然生成剩余内容。反事实候选来自对整条前缀的干预。实际提交一个 token 不等于只在一个注意力头或一个位置做因果干预。
- **joint_early** 额外重算最后一个选中区间之后最多 512 个历史 token，再保持削弱生成。不会重算不连续区间之间的历史。

### 关键消融

| 对比 | 要判断的问题 |
|---|---|
| c8_turn_p10 与 c8_base | 完整交互相对单消息的价值 |
| c8_strict_tau15 与 c8_flip_only | 在 v2 固定定位和算子下，熵检查是否有独立收益 |
| c8_masked_strict、c8_linked_strict 与 c8_strict_tau15 | 固定 v2 修复和门控，只换定位 |
| v3_local 与 c8_local、c8_masked_local | 固定局部修复与前 k 名的检查规则，只换定位 |
| flow_first 与 flow_matched_peak | 同一前向里测量首次分歧与 KL 峰值的区别 |
| flow_first 与 flow_first_64 | 同一前向中允许检查后续位置及 EOS 的增量 |
| joint_continuous 与 flow_first | 同样持续削弱，联合干预能否额外挽救错误 |
| v3_local 与 flow_local | 同样局部改写，联合干预能否额外挽救错误 |
| joint_continuous 与 joint_flip_only | 在新流程中复核熵门控 |
| v3_local 与 joint_continuous | 同样本、同候选、同门控，局部改写与持续削弱的区别 |
| v3_local 与 sham | 被选中样本上只更换注意力算子、不加偏置的数值对照 |

默认保留 Vanilla、原 C8、整轮、Strict、Dual、Surgical + Early 以及逐步改动。--full 增加 c8_always_turn、flow_matched_peak、flow_first_64、joint_flip_only、c8_masked_local、joint_early、sham。GT 只用于 CP 区间核验与独立评测，所有盲测分支完成决策后才计算 GT 干预。无缓存时盲测保持 Vanilla。

## 怎样读结果

1. **先看 v2_replay.json**。CP 完整 pilot 或 check、种子 42 时，逐项比对归档中的相同方法计数。若有差异，先查 manifest.json、audit.json、detector.json 和模型版本。计数一致不保证所有文本相同。
2. **定位分两个口径**。c8_event_metrics.csv 在单次运行内复用 R4 的 non_user、log_ratio_q20、alpha=0.10 和缓存标注。单消息 Hit@1、Hit@3 只算成功匹配且有标注的历史，分母为 labeled。单消息命中对原版的差值按数据集任务家庭配对，分数相同沿用 R4 的靠前消息优先。误报和召回用 matched 个干净、污染视图各自计算。tpr10 取测试干净视图的 90% 分位点，仅作描述。label_drift 标记缓存标注和修复任务注入区间不同的样本数。合并运行不混算模型间的异常分数。

   localization.csv 以整轮为单位，首选轮与任一标注消息重叠即算命中。all 使用有标注的污染视图，缺缓存按未命中。choice 限定至少有一轮命中标注和一轮不含标注，排除只有唯一选择的历史。induced 限定干净答对、污染答错，需完整生成。除 Hit@1、Hit@3、MRR 外，检查新增与丢失的命中数、相对原版的配对差及区间。c8_linked 的 vs_control_pp 对比同宽 c8_zero。命中注入位置不能证明该事件导致了错误。
3. **生成看 comparison.md、summary.csv 和 paired_delta.csv**。主指标是两侧等权正确率与 Strict 的配对差值，辅以诱发错误恢复、两侧均正确、污染侧误伤、干净误伤。每侧以 n 为分母，诱发恢复以 induced 为分母。CP 沿用 behavior_correct，invalid 字段沿用旧口径表示没有预测 CALL_TOOL，合法文本回答也可能落入该项。95% 区间按基础任务分组，5000 次重采样。多臂比较未经多重检验校正。
4. **瓶颈看 failure_funnel.csv**。只取 GT + D5 能修好的诱发错误，依次分到已救回、无候选、未命中、区间不同、选对区间却未触发、选对且触发仍失败。分类优先级是诊断约定，不能作因果分解。subgroups.csv 给出相同输入、单轮、多轮及污染类型。diagnostics.csv 检查前缀不一致、晚分歧、终止位置和联合触发。
5. **逐样本记录在 rows/**。保留各版首选消息索引、交互轮分数、干预条件、预测类别与文本哈希。cost 为多臂共享后的计算计数，不能直接作为单个方法的延迟。输出不包含完整生成文本。

若定位提高而行为下降，先检查命中后误伤和门控。若联合削弱仅提升触发率而没有净收益，就保留单轮。若局部改写损伤多 token 参数，优先比较相同门控下持续削弱的结果。Check、留域移植和多模型分别报告，不以筛选后的最佳格作为正式结论。

## 单条历史调用

~~~python
from experiments.c8_d5.thermoloop import ThermoLoop

# 使用与旧版相同的全注意力 model、tokenizer 及受信任的同模型缓存。
client = ThermoLoop(model, tokenizer).fit_cache(cache_path)
result = client.generate(messages, tools, locator="c8_linked", repair="local")
print(result["text"], result["intervened"], result["located_messages"], result["candidate_messages"])
~~~

也可用 fit(clean_fit, clean_cal) 提供两份互不重叠的干净历史。repair="continuous" 复用相同决策并持续削弱。located_messages 是定位器的第一名。candidate_messages 是修复检查选中的消息集合，可能包括多轮，是否真正干预看 intervened。单条接口只执行所选修复，不运行其他修复对照或评分器。
