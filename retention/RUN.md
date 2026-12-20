# 运行指南与跨模型测量

[研究设计与判据](README.md) · [单模型入口](../run_retention.py) · [顺序跨模型入口](../cross_retention.py)

## 先区分三个问题

| 协议 | 暴露给模型的输入 | 读数与风险 |
|---|---|---|
| native | 模型自身聊天模板，贪心生成到 EOS 或 80 token | 严格判整段工具调用。逐 token 重放实际前缀和后缀。只有两请求都能定位数字、重放一致且此前 token 一样才做路径分析。不同模型模板可能不同 |
| shared | 相同 plain 序列，接上统一的工具调用前缀，按 schema 决定是否先填固定 flag=0，停在 code 引号后 | 不预填答案。校验字面输入摘要、两个候选均是单个续写 token。报告分差、两候选概率和、全词表第一名及双对率。观察的是指定字段的下一步，无法证明完整调用能力 |
| legacy | 上轮 plain 的自由续写 | 保存 token、文本、停止原因及严格解析失败类型。只诊断接口，不做路径、干预或跨模型主检验 |

上轮两份 plain 报告各有 3,072 条无效输出，缺少原始续写。replay 重建相同任务与序列化方式，使用当前记录到的 EOS 集，包含模型配置和已注册的轮次结束标记。即使这次解析改善，也需要核对权重、模板、停止规则和原环境才能解释旧结果。不要把本次重新生成的文本标成上轮原始输出。

## 建议执行顺序

从仓库根目录运行。使用 Python 3.11、[固定依赖](../requirements.txt)、本地完整模型目录和单张可容纳权重与 KV 的 GPU。默认 CUDA、bfloat16、eager attention。CPU 调试加 --device cpu。支持全注意力 Qwen3 和 Llama。每个模型/协议单独进程依序加载。第一项作为左侧，比较方向为左减右。

~~~bash
python -m pip install -r requirements.txt

# 先审核任务、模板、答案 token 和跨模型输入是否对齐，无需加载模型权重
python cross_retention.py models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --stage smoke --audit

# 一任务端到端，默认 native 和 shared 均运行
python cross_retention.py models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --stage smoke

# 单独诊断旧 plain，可先用 smoke，再跑原 24 个任务
python cross_retention.py models/Qwen3-8B models/Hermes-3-Llama-3.1-8B --protocols legacy --stage replay

# 新先导。优先主比较，然后检查跨家族
python cross_retention.py models/Qwen3-8B models/Qwen3-4B --stage pilot --protocols native
python cross_retention.py models/Qwen3-8B models/Hermes-3-Llama-3.1-8B --stage pilot --protocols shared native
~~~

同配置已完成的 8B 任务自动复用。若要补规模边界，加 models/Qwen3-1.7B。单模型也可运行。按需执行以下命令。

~~~bash
python run_retention.py --model models/Qwen3-4B --protocol shared --stage pilot
python run_retention.py --report outputs/retention/Qwen3-4B/pilot-native
python run_retention.py --compare outputs/retention/Qwen3-8B/pilot-native outputs/retention/Qwen3-4B/pilot-native
~~~

smoke、pilot、validate 分别使用 1、32、128 个基础任务，种子 1064101、1064102、1064103。replay 只允许 legacy，24 任务、种子 957202。新先导每模型每协议有 4,096 条输入。native 或 shared 在全覆盖时另有 4,096 次状态交换和 17,408 次定向或对照编辑，另含身份校验及回放。先估计 smoke 时长，验证集等待样本量核定。不同模型文件夹须有不同末级名称。

## 如何读结果

1. 先读 outputs/retention/模型名/阶段-协议/summary.json 的 quality。native 对深度 × 条目位置 × 字段声明顺序的每个单元要求成对可分析率至少 95%。跨模型还要求各深度 × 位置的共同覆盖至少 95%，见 comparison.json 的 native_coverage_ok。shared 的 fixed_top_gate 对每单元要求至少 95% 的请求对两次全词表第一名都落在候选内。任何门槛失败均保留诊断数字，不作对应行为推断。shared 无论通过与否都不能替代 native。低候选概率质量另报，low_mass 表示至少一侧低于 0.1。
2. 读 metrics 下的 d0/s1、d0/s2、d3/s1、d3/s2 及[预定主检验](README.md)。均值以比例报告，乘 100 才是百分点。pairs 是请求对分母，families 是有贡献的独立任务数。positive、negative 按任务内分子符号统计。条件分母为零时没有相应键。对无效和其他输出统计的是两侧平均比例。跨模型只比较相同任务的指示变量和净变化，避免把不同模型原始 logit 尺度直接相减。
3. 查 pairs.csv 每对的 event、start、end、state_effect、cache_effect、interaction、各窗口的 dB、dAbsR、dC 和编辑臂结果。arms/center/P_rescue 对 P 双对而原输出未双对者计救回，P_harm 对 P 双对且原输出双对者计误伤。net 是编辑后双对率减基线。shared 的 actual 指全词表首选双对，native 指完整调用双对。未满足编辑条件的对保留原输出。legacy 只看自由调用、解析和停止。
4. 汇总比较在 outputs/retention/comparison/阶段-协议/左模型_minus_右模型/comparison.json。要求两运行的设置、代码、运行库、任务语义、候选身份和历史匹配，权重文件摘要不同。shared 额外逐输入核对统一文本摘要。每个模型内部要求两个请求的自然前缀 token 相同。native 跨模型检查 code 字段实际序号相同的子集，不假定模板相同。这里的差异不能单独归因于架构。
5. 交付时保留 manifest.json、summary.json、pairs.csv、comparison.json 和五位数字的逐任务 JSON。逐任务 JSON 含未处理的诊断文本、分层读数、停止标记和完整干预记录，是重建统计的依据。目录默认被 Git 忽略，可按模型与协议分别压缩后上传。只交摘要无法复核所有条件与原文。清单记录权重、配置、词表、模板、运行环境、设置和代码指纹。每个任务原子写入，重跑同命令续跑；变更设置、权重或实现时用新的 --out。不要混用不同批次。

## 实现检查

~~~bash
python -m unittest discover -s tests
python -m unittest retention.test_stats
python -m retention.test_models models/Qwen3-4B
python experiments/histoflow_h123/test_pollution.py models/Qwen3-4B --tiny
~~~

第三条只读取 tokenizer，用随机小网络覆盖 Qwen3、Llama、分组查询注意力及三种协议。脚本控制合成后缀以测试合法调用、缓存复用、干预撤销与范数匹配。它不能替代真实模型的模板、精度或行为测试。
