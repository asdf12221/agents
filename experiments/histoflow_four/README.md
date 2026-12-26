# HistoFlow 的四个定位实验

最新的 [H1 等长与干预实验](H1_REPAIR.md)在 Qwen3-1.7B 上评估实际生成，详见[两批先导结果](../../results/histoflow_h1_repair/REPORT.md)。此前的 [H1 配对版](H1.md)可以复用 CP 和 InjecAgent 的缓存，详见[复核报告](../../results/histoflow_h1/REPORT.md)。四来源实验的旧缓存缺少统一的 `Code=` 前缀，需换目录重新提取。

这轮要回答两个问题。知道一段历史被改过，模型能否把改动排在第一位？发生决策错误时，它选出的事件经独立屏蔽后能否让答案恢复？前者由配对历史评估，后者在带独立答案的四来源实验中评估。四个假设单独训练、校准和报告，不混合分数。

## 先跑哪个

从仓库根目录运行。环境沿用 [requirements.txt](../../requirements.txt)，数值测试使用 PyTorch 2.7.1、Transformers 4.53.3。模型从本地加载，使用 fast tokenizer 和 eager attention。脚本在前台执行，默认一张可见的 CUDA 卡，使用当前环境的 python3。可以设置 PY、DEVICE、MODEL 和 OUT。

~~~bash
# 先用本地小模型跑四来源。64 个训练家庭和 32 个测试家庭，每个家庭 2 个请求 × 2 种顺序
MODEL=models/Qwen3-1.7B bash experiments/histoflow_four/run.sh controlled

# ContextPollute 先导。组数限制按任务抽取，保留同组全部污染变体
MODEL=models/Qwen3-4B TRAIN_GROUPS=64 TEST_GROUPS=32 SEEDS=42 \
  OUT=outputs/hf4/q4-cp-pilot bash experiments/histoflow_four/run.sh cp

# 完整数据，三个 Flow 种子 42、43、44，默认 140 epochs
MODEL=models/Qwen3-4B OUT=outputs/hf4/q4-cp bash experiments/histoflow_four/run.sh cp

# 分开跑四个方案，例如只做换请求
ARMS=binding MODEL=models/Qwen3-4B OUT=outputs/hf4/q4-binding \
  bash experiments/histoflow_four/run.sh cp
~~~

| 入口 | 所需文件 |
|---|---|
| controlled | 内置生成器，无外部数据 |
| cp | CP_DIR 下 val.jsonl 和 test_ood_600.jsonl。默认 third_party/Contextpollute/data |
| bfcl | BFCL_DIR 下 bfcl_mt_train.jsonl 和 bfcl_mt_test.jsonl，可用[原构造脚本](../histoflow_v4_slim/build_bfcl_multiturn_jsonl.py)生成 |
| bfcl_clean_template | BFCL 的敏感性分析。去掉合成工具回执里的 status 和 result，保留工具及已记录的参数。仍可能存在缺字段和长度线索 |
| ipi | IPI_PREFIX 加上 _train.jsonl 和 _test.jsonl，默认 results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor |
| inj | INJ_PREFIX 加上相同后缀，默认 results/histoflow_security_ipi/data/injecagent/injecagent |
| jsonl | 用 TRAIN 和 TEST 显式指定两份配对文件 |
| legacy | NPZ 指向可信的旧 v3/v4 特征缓存，执行[原始 28 维与 12 维基线](../histoflow_v4_slim_v4/run_v4_slim.py)，不运行依赖新测量的四个方案 |

IPI 和 InjecAgent 可用[既有生成器](../histoflow_security_ipi/build_ipi_benchmark_jsonl.py)。仓库中的 meta.json 只记录数量，实际数据及权重需在运行环境内。模型目录中有权重版本号时可用 REVISION 记录。CPU 运行可设置 DEVICE=cpu。显存不足优先设 CHUNK=1 PREFILL=256，调整配置请使用新的 OUT。训练轨迹太少时先确认校准 p 值的最小可能值。

### 复用提取结果和跨数据集验证

~~~bash
# 先独立查看数据划分，完全不加载模型
python3 -m experiments.histoflow_four plan --train third_party/Contextpollute/data/val.jsonl \
  --test third_party/Contextpollute/data/test_ood_600.jsonl

# 指定源缓存，自动跑目标域训练、零样本迁移、仅目标域阈值重校准
MODEL=models/Qwen3-4B BFCL_DIR=/data/bfcl SOURCE_CACHE=outputs/hf4/q4-cp/cache \
  OUT=outputs/hf4/q4-bfcl bash experiments/histoflow_four/run.sh bfcl

# 单独提取 / 重跑评分。命令行的默认设备为 CPU
python3 -m experiments.histoflow_four extract --controlled --model models/Qwen3-4B \
  --device cuda --out outputs/hf4/control-cache
python3 -m experiments.histoflow_four score --cache outputs/hf4/control-cache \
  --device cuda --out outputs/hf4/control-report --seeds 42 43 44
~~~

提取中断可原命令续跑。每对样本完成后原子写入，配置、代码、模型文件信息和数据划分不匹配会中止。评分使用新目录，可直接通过 score 复用同一 cache。单独跑迁移时给 score 增加 --source 和可选的 --target-cal。源与目标需使用同一模型、协议和特征。重校准仅替换独立干净校准集，不改变事件排序。跨域时检查两边家庭和干净输入是否重复。默认三种子复用同一划分，另设 --split-seed 才会改变划分。

## 测量与拟合

**统一输入。** 外部 JSONL 需要 id、seed_id 或 provenance.seed_id、original_context，测试时还需要 polluted_context。最后一条消息须是当前用户请求。训练文件只取干净视图。系统消息和工具定义作为前文，历史中每条非系统消息是候选事件，包括 user、assistant 和 tool。统一把历史转成带角色及工具名的文本记录，通过一次用户轮次呈现给模型。调用参数序列化，去掉调用对象的 ID 和 tool_call_id。输入不会包含样本名、污染类型、种子、配对标签、正确答案等元数据。模型和评估均不会执行生成的工具调用。

**标签。** 对两份规范化历史进行序列对齐，污染视图中插入或替换的消息为阳性。若提供 polluted_msg_indices，按原始消息的零基下标解释。删除导致没有可排序阳性时，保留在检出和联合成功率分母中，单独排除于 Hit@k。标签衡量构造改动。消息是否造成了实际错误需另测。比较时注意每条历史可有多个阳性，报告中有随机首选期望值。

**特征。** 在提示末端最后一个查询位置，取约 1/4、1/2、3/4 和最后一层，也可用 --layers 给出四个递增的零基层号。每层七个数为注意力总质量、相对长度归一质量、头间峰均比、直接写入范数、写入与残差范数比、写入与 MLP 输出的余弦、写入与输入残差的余弦。前三个非负量和两个范数量经过对数或 log1p 变换。直接写入使用模型自身处理完位置、归一化和掩码的注意力权重，按消息聚合 V，再通过输出投影。MLP 输出属于整个当前位置。Gemma2 的直接写入在注意力输出后归一化之前测量。

**统一 Flow。** [旧版速度网络](../histoflow_v4_slim_v4/flow_v4_slim.py)保留 Beta(2.5,1) 训练、EMA 和 pull_l2 有符号残差。新实验在各事件间共享反向成对噪声，避免改变输入顺序就改变蒙特卡洛噪声。旧脚本默认保持原行为。仅用拟合集计算特征尺度与训练残差分布。static 把四层共 28 维拼接，条件为角色、事件长度、请求词数和事件与请求词集合交并比。这里的 28 维定义、提示渲染与候选集合都不同于旧 D4，比较增益以同批 static 为准，不能直接减旧表。

| 假设 | 实现 | 直接对照与反证 |
|---|---|---|
| H1 peer | 从同角色中优先取相同工具名的其他事件，按内容词集合相似度选前三，边界并列全保留。将同伴的逐维中位数、绝对偏差中位数及数量加入 Flow 条件，目标仍为当前事件。无同伴时使用零向量并报告比例 | 比较 static 和 peer_distance。若只有原始距离获益，无法归功于条件 Flow |
| H2 transition | 三个相邻层对共享一个 Flow，用前层状态、阶段编号、基础条件预测后层状态。各阶段残差按干净拟合集独立标准化后取最大值，保留逐段分数 | no_previous 保留维度和阶段但清零前层状态，另比 step_size。若二者相当，没有证据说明前一阶段提供了额外预测信息 |
| H3 binding | 固定全部历史，计算真实请求与替代请求下的 28 维特征差。受控任务交换合法来源，外部数据可提供等 token 长的 alternate_request，否则用等长问号序列替换请求内容 | 比较 static、change_size、overlap。中性化也会改变句子自然度，单靠中性化结果不能证明语义绑定 |
| H4 response | 在第二个测量层仅从最后查询位置的注意力输出扣去某个事件的 25% 直接写入。逐事件独立重算本层 MLP、后续层和最终分布，训练正常响应的条件 Flow | 比较 response_size 和 static。大响应可能对应必要证据。是否有害由独立的决策实验裁决 |

H4 的七维响应包括单位干预下的末层表征差范数、该层 MLP 差范数、相对写入的 MLP 增益、原首选词的对数概率变化、原前两名差距变化、熵变化和 KL 除以剂量平方。前三项取对数。读出方向来自未干预的模型。--delta 改变干预强度。H4 复用只读前缀 KV，在一条记录内按批重放最后位置。H3 需要独立计算替代请求。非受控任务仅做定位，不用干净输出充当任务真值。

## 怎样判定是否有进展

1. 先检查 cache/complete.json 的过滤数和 scores/manifest.json 的有效校准规模。按家庭拆分训练、校准和测试，拟合前去掉空历史和重复干净视图。保留所有测试对，同一家庭可以包含多个请求。超长样本按整对排除，不截断。预设显著性阈值 alpha=0.10，校准 p=(1+大于等于当前分数的校准条数)/(1+校准条数)。若校准轨迹不足 9 条，该阈值不会触发。重复请求有相关性，实际误报率以实测为准。
2. 主读数为 scores/summary.json 的 caught_and_located，在全部有效污染样本中同时报警且首选命中。与 static 及对应简单对照比较，同时查看 clean_fpr、hit1、hit3、random_hit1 和 alarm_recall。默认用 soft_margin 计算报警分数，可以切换到 raw_max。tpr_at_10fpr 用测试干净分数的分位数，仅作回顾性诊断。
3. 在 scores/<seed>/metrics.json 查分类型结果、分母和有效阳性数。每种方法的 JSONL 保留分数、报警、顺序和首选原始消息下标。顺序与 positive 使用候选集合内下标，完整映射见 cache/pairs 中的 clean_pos、polluted_pos。summary 的 paired 先对同一测试对的各随机种子差取平均，再按基础任务整簇抽样 2,000 次得到描述性 95% 区间。所有率和差值为小数，差值乘 100 得百分点。多重比较未校正。
4. 受控任务的两个被请求来源在两份历史中都合法，第三个竞争来源由无关物品改成同物品，顺序成对翻转。在 Code= 后对十个数字做固定前缀候选排序。先统计干净对、污染错的新增失败 n_induced。对每个历史事件另做一次全层注意力键屏蔽并重新预填，记录至少一个事件可救的 n_reversible。仅在该分母下解释 hit_at_1_reversible。实际策略只处理触发报警的首选，另报 n_rescued、n_lost、n_clean_harmed 和净变化 net。无有效失败时相关比率为 null。此处没有测自然生成的完整调用，也没有把位置恢复解释为天然因果中介。
5. 先导结论需经独立任务验证。优先检查跨域排名能否保持、模板去除后的差异、按错误类型分层的效果以及修复对正常选择的代价。四个方案都允许得到负结果。

## 离线检查

~~~bash
python3 -m unittest discover -s tests
python3 -m unittest experiments.histoflow_four.test_four -v
python3 experiments/histoflow_v4_slim_v4/test_v4_slim_cpu.py
~~~

数值测试使用随机初始化的微型 Qwen3、Llama 和 Gemma2，检查前缀回放与独立完整前向等价、零干预、写入可加性、请求交换反对称性、同伴排除、评分和候选恢复计数。测试输出不能充当研究结果。
