# ThermoLoop v3 实验协议

本轮固定比较 **v3_local 与 v2 的 c8_strict_tau15**。先定位一轮工具交互，再检查它是否改变模型原本准备输出的动作。若能找到可信的首次分歧，就只替换那个 token，然后恢复正常生成。这个处理可能保护后续字段，也可能无法改完多 token 实体。两种结果都会记录。

## 旧数据给出的三个问题

[六份 v2 汇总](../../results/c8_d5/thermoloop_v2) 对应 192 个基础任务，每个任务在 3 个模型上重复。分母有 576 对输入，包含 52 次原始模型干净正确、污染错误的情况。同域 C8 单条消息修复、整轮修复、Strict 分别救回 3、13、19 次。已知完整注入区间时，持续削弱救回 38 次。这是给定算子的对照，不能视为任何方法的性能上限。

- **定位**　原版按一轮内的最高消息分数排名。若调用看起来正常，回执对决策的影响却与该调用不相称，能否借助两者的关系提高定位命中率？
- **验证**　v2 在草稿前 64 个 token 中找任意翻转，在 KL 最大处判断熵变化。两者可以发生在不同位置。若早已发生分歧，后续强制喂回原草稿的预测未必代表模型会自然到达的状态。
- **修复**　原来持续削弱直到生成结束。若只改变第一处选择，能否保留后续仍有用的历史信息？若几条历史相互替代，单独削弱均无效，联合削弱能否让决策改变？

本轮尚无新的真实模型成绩。Pilot 与 Check 都参与过上轮分析，两批均用于开发复核。只将冻结设计后未用过的任务视为新增证据。

## 在 node01 上运行

从本分支**仓库根目录**执行。代码和大模型资源可以分开。以下用已存在的 commcp 环境和 steering-agent 资源树。模型文件、C8 原生缓存、CP 原始数据和官方评分器均从本地读取。只使用自己生成且可信的缓存。程序不执行模型生成的工具调用。

~~~bash
R="$HOME/icml2027/projects/steering-agent"
PY="$HOME/icml2027/.envs/commcp/bin/python"
RUN=experiments.c8_d5.run_thermoloop_v3
"$PY" -m "$RUN" --root "$R" --model qwen3_1.7b --batch pilot --regimes in out --full --out outputs/v3-17b-pilot
~~~

首轮直接跑上面一条即可。单卡可通过 CUDA_VISIBLE_DEVICES 选择。--regimes in out 同时评估同域与留出目标数据集训练。资源树里只有 CP 缓存时，只用 --regimes in。同一设置中各消融共享预填、草稿、反事实检查和相同的重新生成结果。首次启动生成 manifest.json。中断后在完全相同的命令末尾加 --resume，模型、代码或检测分数变化会拒绝混用旧记录。使用不同目录保存不同实验。

### 可选的快速检查

~~~bash
"$PY" -m "$RUN" --root "$R" --batch pilot --audit --out outputs/v3-align
"$PY" -m "$RUN" --root "$R" --batch pilot --limit 2 --regimes in out --full --out outputs/v3-smoke
"$PY" -m "$RUN" --root "$R" --rank-only --batch all --regimes in out --out outputs/v3-rank-all
~~~

--audit 检查分词、缓存、配对和 CP 删除注入区间的恒等关系。--rank-only 使用缓存，不加载大模型权重做生成，不能得到反事实重排或行为准确率。若要留出新数据，先将排名评估限制为 --batch pilot，不用 all 选模型。

### 第二批和跨模型验证

~~~bash
for MODEL in qwen3_1.7b qwen3_4b llama32_3b; do
  for BATCH in pilot check; do
    if [ "$MODEL" = qwen3_1.7b ] && [ "$BATCH" = pilot ]; then continue; fi
    "$PY" -m "$RUN" --root "$R" --model "$MODEL" --batch "$BATCH" --regimes in out --full --out "outputs/v3-$MODEL-$BATCH" || break 2
  done
done
"$PY" -m experiments.c8_d5.v3_report --out outputs/v3-pooled outputs/v3-17b-pilot outputs/v3-qwen3_1.7b-check outputs/v3-qwen3_4b-{pilot,check} outputs/v3-llama32_3b-{pilot,check}
~~~

- 按原规则用 17043 排序抽样。pilot 取前 96 个家庭，check 取接下来 96 个，both 取两批。fresh 取第 192 个家庭之后的剩余家庭，每个家庭一个代表，请先用 --audit 确认可用数。all 是全体原始行。同一任务可能有多个变体。fresh 只保证与前两批家庭不同，是否曾用于其他开发需另查。
- 每个种子单独输出，默认 42。汇总脚本拒绝重复模型与样本、混用种子、规则或数据。保留单模型、单批结论。模型重复和污染变体都按 family 一起重采样。
- --dataset bfcl 或 ipi 需 --batch all，可用 --bfcl 指向 BFCL 数据目录。沿用旧版的末轮首个可解析参考调用匹配，单列被排除条目，不等于官方多轮执行分数。留域训练按缓存 sid 排除目标测试家庭和跨域 fit/cal 重合家庭，排除数在 detector.json。InjecAgent 原有解析器不能可靠评价 ReAct，本轮不将它作为生成评测目标。
- 可用 --weights 指定模型目录。模型、分词器与 R4 缓存需对应。支持全注意力 Qwen3 与 Llama。--device cpu 供离线微型模型测试使用。

## 方法与对照

### 一　定位最可能改变动作的交互

继续使用干净历史训练的 C8。按原生消息结构将 Assistant 和紧接的 Tool 回执视作一个单元，独立消息可单独成组。校准过程中用缓存中的角色序列还原同一结构。C8 的输入仍为 8 个深度、每个深度 10 个经过长度校正的特征。

1. **c8** 保留原版整轮最大分数。
2. **pair** 在干净 fit 集为每个深度单独拟合带截距的岭回归。用调用轨迹预测其回执轨迹，多个回执取平均。输入输出按中位数与 MAD 缩放，惩罚系数为 0.1 倍训练轮数，截距不惩罚。用标准化预测残差的 log(1 + 残差平方) 在深度和特征上取均值。在独立干净 cal 上将其缩放至 C8 分数的量级，再和 C8 等权平均。单独消息仍用 C8。干净拟合少于 12 对或校准少于 8 对时回退到 C8，detector.json 标明 enabled。
3. **active** 最多检查 pair 前 3 个交互。能引起可信首次翻转的交互排在前面，组内保持原排序。只检查第一个翻转的熵方向，不通过则放弃，避免反复搜到一个熵下降的候选。--top-k 可设 1、2、3。

新评分不使用原始调用 ID、污染类型、GT 位置、数据集名称、长度或最近位置作为直接输入。模型内部轨迹仍可能携带这些信号。recent、longest、max_attention 分别按最近一轮、整轮长度、最后层注意力总量排序，只作对照。

### 二　检查真正的首次分歧

在同一草稿前缀上运行无偏置与削弱两次前向计算，使用相同的 Attention 实现。检查完整草稿，最多 192 个输出位置。提前结束时也检查预测 EOS 的步骤。多种终止符互换不算翻转。若无偏置重算到第一次分歧为止未能复现原始贪心输出，弃用该翻转。前缀一致只是一项数值检查，不能保证整个反事实自由生成和固定前缀计算完全相同。

先找首个最高概率 token 不同的位置 j，再判断该位置干预后预测熵是否不增。若单个候选都没有可信翻转且没有数值漂移，才试前两个、前三个联合干预。每条历史保留独立 token 区间，绝不跨过中间用户消息一并削弱。沿用 D5 的多区间偏置规则，每个区间根据原始注意力质量分别计算偏置，再一起归一化。共享偏置不承诺每个头或每个区间恰好缩至 15%。

### 三　保持候选和门控相同，比较修复方式

- **joint_continuous** 依照 D5 从头重新生成，始终削弱选中历史。
- **v3_local** 保留分歧之前的原始草稿，在首个分歧处采用反事实首选 token。随后用未修改的历史缓存和已改写的前缀重新计算生成段，解除削弱并自然生成剩余内容。反事实候选来自对整条前缀的干预。实际提交一个 token 不等于只在一个注意力头或一个位置做因果干预。
- **joint_early** 额外重算最后一个选中区间之后最多 512 个历史 token，再保持削弱生成。不会重算不连续区间之间的历史。

### 关键消融

| 对比 | 要判断的问题 |
|---|---|
| c8_turn_p10 与 c8_base | 完整交互相对单消息的价值 |
| c8_strict_tau15 与 c8_flip_only | 在 v2 固定定位和算子下，熵检查是否有独立收益 |
| pair_strict 与 c8_strict_tau15 | 只换静态定位分数 |
| pair_first 与 pair_matched_peak | 同一前向里测量首次分歧与 KL 峰值的区别 |
| pair_first 与 pair_first_64 | 同一前向中允许检查后续位置及 EOS 的增量 |
| rerank_first 与 pair_first | 允许改选前几名中真正影响草稿的一轮 |
| joint_continuous 与 rerank_first | 多轮共同干预能否额外挽救错误 |
| joint_continuous 与 joint_flip_only | 在新流程中复核熵门控 |
| v3_local 与 joint_continuous | 同样本、同候选、同门控，局部改写与持续削弱的区别 |
| v3_local 与 sham | 被选中样本上只更换注意力算子、不加偏置的数值对照 |

默认保留 Vanilla、原 C8、整轮、Strict、Dual、Surgical + Early 以及逐步改动。--full 增加 c8_always_turn、pair_matched_peak、pair_first_64、joint_flip_only、c8_local、joint_early、sham。GT 只用于 CP 区间核验与独立评测，所有盲测分支完成决策后才计算 GT 干预。无缓存时盲测保持 Vanilla。

## 怎样读结果

1. **先看 v2_replay.json**。CP 完整 pilot 或 check、种子 42 时，逐项比对归档中的相同方法计数。若有差异，先查 manifest.json、audit.json、detector.json 和模型版本。计数一致不保证所有文本相同。
2. **定位看 localization.csv**。单位为交互轮。对有标签的污染视图计算 Hit@1、Hit@3、MRR、首轮覆盖的标注消息比例。缺缓存按未命中。单独列出干净答对、污染答错的子集。命中注入区间不能证明选出了致错原因。
3. **生成看 comparison.md、summary.csv 和 paired_delta.csv**。主指标是两侧等权正确率与 Strict 的配对差值，辅以诱发错误恢复、两侧均正确、污染侧误伤、干净误伤。每侧以 n 为分母，诱发恢复以 induced 为分母。CP 沿用 behavior_correct，invalid 字段沿用旧口径表示没有预测 CALL_TOOL，合法文本回答也可能落入该项。95% 区间按基础任务分组，5000 次重采样。多臂比较未经多重检验校正。
4. **瓶颈看 failure_funnel.csv**。只取 GT + D5 能修好的诱发错误，依次分到已救回、无候选、未命中、区间不同、选对区间却未触发、选对且触发仍失败。分类优先级是诊断约定，不能作因果分解。subgroups.csv 给出相同输入、单轮、多轮及污染类型。diagnostics.csv 检查前缀不一致、晚分歧、终止位置和联合触发。
5. **逐样本记录在 rows/**。保留候选消息索引、分数、干预条件、预测类别与文本哈希。cost 为多臂共享后的计算计数，不能直接作为单个方法的延迟。输出不包含完整生成文本。

若定位提高而行为下降，先检查命中后误伤和门控。若联合削弱仅提升触发率而没有净收益，就保留单轮。若局部改写损伤多 token 参数，优先比较相同门控下持续削弱的结果。Check、留域移植和多模型分别报告，不以筛选后的最佳格作为正式结论。

## 单条历史调用

~~~python
from experiments.c8_d5.thermoloop import ThermoLoop

# 使用与旧版相同的全注意力 model、tokenizer 及受信任的同模型缓存。
client = ThermoLoop(model, tokenizer).fit_cache(cache_path)
result = client.generate(messages, tools, repair="local")
print(result["text"], result["intervened"], result["candidate_messages"])
~~~

也可用 fit(clean_fit, clean_cal) 提供两份互不重叠的干净历史。repair="continuous" 复用相同决策并持续削弱。单条接口只运行所选方案，不运行盲测对照或评分器。
