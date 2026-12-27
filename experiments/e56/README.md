# E5 与 E6 · 改变干净历史，固定 HistoFlow C8 和 D5

我们想知道，定位器有没有把正常的跨轮复用误认成污染。E5 检验加入相近业务的干净历史是否有用。E6 检验提高重复调用、改参和重试的占比是否有用。分别训练，不叠加两个变化。这里的“干净”指未人为插入污染的原始轨迹，原始回复仍可能出错。研究对象是下一次工具决策前的历史事件。

## 运行

在 node01 的仓库根目录执行。沿用 `~/icml2027/.envs/commcp/bin/python`、`~/icml2027/projects/steering-agent`，可用 `PYTHON`、`RESOURCE_ROOT` 覆盖。需要该资源树下自己的可信 R4 缓存 `results/agentflow_traj/caches/<model>/cp.pt`、本地模型、`third_party/Contextpollute/data/{val.jsonl,test_ood_600.jsonl}` 和原评分器 `third_party/Contextpollute/training/eval/lib_pollute_metrics.py`。不需要作者未发布的训练集。

```bash
bash run_e56.sh
```

默认 Qwen3-1.7B、训练种子 42、90 epochs、96 个 pilot 来源。自动准备公共数据、检查划分、抽取特征、训练六次 C8、评估定位与生成。重复同一命令会复用已完成的步骤。运行完成以结果目录的 `complete.json` 为准。默认只在本地保存特征、权重及评分，不执行生成的工具调用。

可选分步流程如下。若想先排查资源，前两条足够。第三条是小规模程序检查，不能作为结果。第四条只训练与评分定位器，之后用完整命令继续生成。

```bash
STAGE=build bash run_e56.sh
bash run_e56.sh --audit
OUT=outputs/e56/smoke bash run_e56.sh --fit-limit 25 --limit 2 --epochs 1
bash run_e56.sh --fit-only
bash run_e56.sh
```

首次联网获取约 1.74 GB 原始分块，分块可续传。若已有本地完整源文件，用 `NEMOTRON=/path/tool_calling.jsonl APIGEN=/path/apigen-mt_5k.json STAGE=build bash run_e56.sh`。也可直接将已构造的 `histoflow-e56-pool.zip` 解压到仓库根目录，出现 `outputs/e56/pool/manifest.json` 后默认跳过下载。或用 `POOL` 指向同样的目录。该包仅在本地交付。所有方式都要核对数据校验和及构造脚本版本。若本地 CP 版本或构造代码不同，先核对来源，再用独立 `WORK` 重新构造。避免两个进程同时写同一工作目录。

确认 pilot 结果和实验选择后再跑后续批次及种子。换骨干时各自重抽特征。以下命令互相独立。

```bash
BATCH=check bash run_e56.sh
BATCH=fresh bash run_e56.sh
BATCH=all bash run_e56.sh
MODEL=qwen3_4b BATCH=pilot bash run_e56.sh
MODEL=llama32_3b BATCH=pilot bash run_e56.sh
for s in 42 43 44; do SEED=$s BATCH=check bash run_e56.sh; done
```

## 训练对照

| 组别 | 拟合历史 | 主要用途 |
|---|---|---|
| E0 | 当前骨干 R4 的原始 CP clean fit | 原版 C8 重跑。实际数量见 `audit.json` |
| E3 | 5,000 条随机 Nemotron | 等量比较 E6 |
| E3plus | E3 全部 + 1,000 条新的随机 Nemotron | 与 E5 同总条数 |
| E3repeat | 从符合五类规则的 Nemotron 中随机抽 5,000 条 | 控制重复调用本身的富集 |
| E5 | E3 全部 + 1,000 条隔离的 APIGen | 在一次 C8 拟合中合并两种来源 |
| E6 | 按五类行为分层抽 5,000 条 Nemotron | 改变重复调用的构成 |

主要检验为 **E5 对 E3plus** 和 **E6 对 E3**。E6 对 E3repeat 用于判断分层本身是否有贡献。E5 对 E3 同时改变了数据量。E5 采用合并训练，未引入第二阶段微调。六组共享同一份 R4 clean cal，各自按同一公式计算融合尺度和报警阈值。因此外部训练组仍然使用 CP 校准数据。E0 与外部组的训练规模也不同。

不更新大模型。统一使用目标模型原生聊天模板、保留工具定义、最多 8,192 个输入 token，在 8 个深度提取 R4 特征。没有系统文本时显式保留空系统边界，避免工具定义计入第一条用户事件。对话严格截止当前用户请求。大模型前向只读 `messages` 与 `tools`。下一条调用用于离线筛选与分层，不放入提示或 C8 特征。取最后一个满足条件的决策，每条来源至多一个前缀。拒绝无法配对、历史含并行调用或缺少历史调用回执的前缀。只针对新的训练源统一重建调用 ID。CP 测试沿用原始格式和历史缓存，已有格式捷径可能影响绝对表现。

定位器复用 [train_c8](../c8_d5/detector.py) 的 Flow Matching 与深度 NLL 等权融合、去显式长度特征及非用户范围。新增导出回调只保存参数和校准量。固定 epoch 数意味着不同历史长度仍会影响事件数和优化步数。构造时 E5 有 46,880 个候选事件，E3plus 有 39,564 个。不能把差异完全归因于业务领域。最终事件数和 token 开销见 `training.json`。

## 数据出处和可复查的隔离规则

- [NVIDIA Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1/tree/ea36074628ef1a48692015d15980d3b9525d0b46/data) 的 `tool_calling.jsonl`。读取 64 个分散的 24 MiB 窗口，仅取完整行，固定版本和分块摘要。这是固定子样本，不能视为全库均匀抽样。
- [Salesforce APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k/tree/abc4a517d67c541f85f6470cbd8fd3186b36830e) 的 `apigen-mt_5k.json`。按原始下标映射来源，去除 think 调用和对应回执。请遵循两份数据卡及上游使用条款。仓库只包含代码、校验值和统计。
- 参照 [ContextPollute 的划分脚本](https://github.com/WeAgentAI/ContextPollute/blob/7092220c72a297f0dd5973b1e0b2d70dcb66fb07/data_generation/1_split_seeds.py) 独立重建候选训练桶，排除六种留出工具作为目标。历史和工具列表仍可能出现这些工具。按编号和规范化用户序列核对 CP 原始历史，强制排除 val 的 257 个来源和 OOD 的 328 个来源，另排除相同用户序列、与 CP 完全相同且至少 40 字符的首条请求。检查 R4 的 UID、来源和干净历史摘要。该规则不保证语义近重复全部消失。
- 1,121 条验证记录与 600 条 OOD 记录都通过用户消息序列核对。重建训练桶却包含 176 个实际验证来源。它们均被强制排除。E5 是自建同域补充集。未取得官方同分布测试集或真实训练清单，无法认证与未发布划分完全隔离。未来获得新测试集时要先重新核对，必要时重新训练。
- `pool_audit.json` 是本地真实构造审计。95,485 条完整 Nemotron 记录保留 20,287 条，5,000 条 APIGen 保留 2,629 条。五个外部组在过滤前共用 10,193 条不同的入选前缀。抽取失败会按同一排序从候选池补足，各组同步重算，保留 E5 与 E3 的嵌套关系。总量不足直接报错。按实际成功的前缀报告，预选计数不可替代模型实测。

### E6 的行为代理

对下一次单工具调用和最近一次同名历史调用，按下表先后顺序，匹配第一条适用规则。比较双方都存在且非空的顶层参数，嵌套值按规范化 JSON 比较。无匹配者只参与通用抽样。标签仅控制采样，不能解释为已证实的真实继承、成功纠错或污染。

| 规则 | 含义 | E3repeat 预选 | E6 预选 |
|---|---|---:|---:|
| retry | 之前有明确错误标记，之后再次请求同工具 | 144 | 297 |
| entity_switch | ID、账号、地址等标识字段改变 | 493 | 980 |
| partial | 部分共有字段相同，部分改变 | 1,919 | 1,241 |
| overwrite | 共有字段全部改变 | 1,686 | 1,241 |
| inherit | 至少一个共有字段，所有共有字段不变 | 758 | 1,241 |

采样种子 17043。每轮从仍有样本的每类取一个，不重复、不复制稀有类凑足 1,000 条。E3repeat 与 E6 共享 3,877 条前缀，比较的是配比变化。训练 seed 控制 C8 的随机性，不能当作新增独立测试样本。

## 评测与结论边界

默认 pilot、check、fresh 在种子 17043 下依次选 96、96、136 个不同来源，每个来源一对历史。`both` 合并前两组。`all` 包含 600 对、328 个来源，含已有 pilot，不能当成独立复现。批次名不证明此前从未查看。为复用计算缓存整份测试的无标签预测，评价只对当前批次计算。

1. 主修复采用旧版 `strict`。将原始 C8 非用户分数按完整调用与回执取最大值。对第一名做旧版 `any_flip && dH_pk <= 0` 检查，通过后在完整贪心生成中使用 `exact_tau15`。该分支不要求 C8 报警。
2. 辅助报告 `fork` 和 `message`。前者只在前缀匹配且首次分歧处熵不升时替换一个 token，随后恢复原生生成。后者按原始 C8 消息报警 p ≤ 0.10 触发单消息 D5。每侧各组共享相同的自然草稿，最多生成 192 个 token。干净侧和污染侧独立推理。无缓存匹配时回退原始生成。
3. 主结果为真实生成的 `behavior_correct` 配对差值，并列报告干净误伤。定位命中仅说明选中了已标注的插入区间，不能单独证明其造成错误。诱发失败定义为自然生成时干净正确、污染错误。报告救回数以及同时保住干净正确的数量。
4. 以来源为单位配对重采样 4,000 次，输出按行计的百分点差与 95% 百分位区间。多个种子分别检查。区间未作多重比较校正，辅助对照按探索性结果解读。

默认结果目录是 `outputs/e56/results/qwen3_1.7b-pilot-s42/`。

| 文件 | 对应问题 |
|---|---|
| `manifest.json`、`audit.json` | 代码、模型、实际划分、输入边界和匹配情况是否一致 |
| `training.json` | 各组实际使用的来源、标签、token 数、替补和重叠 |
| `detection.json` | 当前批次已匹配缓存的 R4 单消息命中、事件 AUROC、误报和召回。Hit 分母为有正例的匹配记录。tpr10 为测试干净分数第 90 百分位的描述性指标 |
| `localization.csv` | 整批单消息与整轮命中、诱发失败中的命中、报警数。未匹配按未命中处理 |
| `generation.csv` | 自然生成及六组 × 三个修复规则的实际正确、无效输出、挽救与误伤计数 |
| `contrasts.csv` | 固定修复的配对差值、赢输次数、来源数和区间 |
| `rows/`、`summary.json` | 逐例诊断和汇总，不含生成原文 |

共享缓存放在 `outputs/e56/features/` 和 `outputs/e56/detectors/`。不要把原始数据、派生前缀、模型权重或中间缓存提交到仓库。使用 `python -m unittest experiments.e56.test_e56` 运行离线测试，随机小模型仅验证流程。
