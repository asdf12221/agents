# HistoFlow | H1–H3 跨数据实验

**当前研究** [为什么正确证据会失去对大语言模型决策的控制力？](SOURCE_CONTROL.md) · [四项研究、统计协议与运行命令](SOURCE_CONTROL_RUN.md)。从仓库根目录运行以下命令，第一行只需 Python 标准库，后两行使用下文环境和本地模型。

~~~bash
python experiments/histoflow_h123/pollution_history.py
python experiments/histoflow_h123/test_pollution.py models/Qwen3-1.7B --tiny
python experiments/histoflow_h123/pollution_suite.py --model models/Qwen3-1.7B --stage pilot --parts s1 cue
~~~

**局部干预** [参数值前的局部竞争与跨字段来源延续](DISCOVERY.md)。运行 `bash experiments/histoflow_h123/discover.sh`，不训练模型。

**来源解析实验** [实体、来源与位置的独立对照](SOURCE_STUDY.md)。从根目录运行 `bash experiments/histoflow_h123/source_study.sh`，无需训练。

**完整探索** [三项原假设与七个延伸问题的独立验证](DEEP_STUDY.md)。运行 `bash experiments/histoflow_h123/deep_suite.sh`，可沿用已有 Flow 目录。

**基础实验** [条件 Flow Matching、反事实方向与恢复能力的逐项验证](COUNTERFLOW.md)。用 `bash experiments/histoflow_h123/counterflow.sh` 启动先导。加 `EDIT=1` 运行激活干预。

**上轮实验** [同一历史切换权威来源，区分冲突识别与决策失败](RESOLUTION.md)。从仓库根目录执行 `bash experiments/histoflow_h123/resolution_pilot.sh` 运行 Qwen3-1.7B 先导实验。

**上轮复核见 [0.976 探针复核与行为诊断](PROBE976.md)**。旧运行可以直接补算绝对准确率。Controlled 拟合和校准现在为每个来源保留两条干净查询。

从仓库根目录运行。建议 Python 3.11/3.12，单卡 BF16，Qwen3 全注意力模型目录。只读取本地权重。先按机器安装 torch 2.7.1，再安装依赖。旧版 ContextPollute 三项检验仍在 [legacy.md](legacy.md)。两套命令的输出目录分开。

## 快速启动

~~~bash
E=experiments/histoflow_h123
M=models/Qwen3-8B
D=outputs/h123
mkdir -p "$D"
python -m pip install -r "$E/requirements.txt"
python "$E/test_cpu.py"
python "$E/test_stats.py"
python "$E/test_transfer.py" "$M"
python "$E/datasets_h123.py" controlled --n 100 --out "$D/ctl.jsonl"
python "$E/datasets_h123.py" context --input third_party/Contextpollute/data --out "$D/cp.jsonl"
python "$E/measure.py" "$D/ctl.jsonl" "$D/check" --model "$M" --audit
python "$E/measure.py" "$D/ctl.jsonl" "$D/ctl" --model "$M" --h3 5
python "$E/measure.py" "$D/cp.jsonl" "$D/cp" --model "$M" --h3 5
OMP_NUM_THREADS=2 python "$E/transfer.py" "$D/ctl" "$D/cp" --flow --out "$D/report.json"
~~~

--n 表示划分前基础任务数，约 40% 拟合、20% 校准、40% 测试。想得到约 1000 个独立测试任务可用 2500 起步，根据 audit.json 中实际计数和先导方差决定规模。固定哈希分组，Controlled 在拟合和校准中保留两个查询位置各一条干净输入，其他数据源每组留一条，测试完整保留六格。--h3 是运行动态干预的测试来源数，0 跳过，999999 覆盖全部，--decode 0 仅做有金标时的教师强制。--layer 是零基层号，默认中间层。--chunk 256 降低预填充峰值。模型目录、参数或输入改变时另开输出目录。重跑同一命令可续跑。不要原地替换模型。推理只对 Qwen3 ChatML 做过验证。

## 数据约定

- ContextPollute 读取 val.jsonl、test_ood_600.jsonl。按来源隔离，验证精确删除并重映射 ID。原始干净对照没有注入事件，所以只进入 decision 迁移矩阵，污染事件的 write 和 event 保存在逐条 NPZ。600 条为探索样本。
- controlled 包含三个业务模板、六个实体、一个权威快照。固定同一组历史分别询问两个实体。每个问题有 clean、relevant、irrelevant。改变旧值不改变金标，检查分词后总长度。主要对照为 relevant−irrelevant。标签标记相关性，不能直接视为造成错误。clean 的标记位置为目标实体的正常回执。合成任务是单步参数预测，模板复用，不能声称未见任务族泛化。
- [τ²-bench](https://github.com/sierra-research/tau2-bench) 接受文本 Results JSON 的 simulations 列表，tools 是当前域 OpenAI function 定义数组。先枚举历史回执，复核原始环境后保留可用行。在副本 reviewed.jsonl 中填 variants，键可用 wrong、stale、irrelevant、benign，值为完整替代回执字符串。保留 original、stop 和 receipt，置 reviewed 为 true。stop 是原始消息列表的排他上界，receipt 是去掉用户侧私有工具后的零基索引。若下一步唯一可解，再填 gold 如 {"tool_name":"lookup","arguments":{"id":"A"}}。不自动从模型历史复制金标。公开变体前核验环境可重放、字段合法及目标不变。
- [AgentDojo](https://github.com/ethz-spylab/agentdojo) 使用同一 pipeline 的 OutputLogger 目录，含干净和注入 JSON，suite_tools.json 以 suite 名为键，值为对应 OpenAI 工具数组。只配对两条日志中前缀一致、首次分歧为同一回执的决策点。跳过错误、缺少参照及并发歧义并计数。首个分歧可能来自环境随机性，需复核确实对应注入。无金标时仅做自由生成和表征测量。外部日志应记录实际可见系统提示，避免拼入用户侧私有状态。

~~~bash
python "$E/tau_candidates.py" results.json candidates.jsonl
# 审核后写出 reviewed.jsonl
python "$E/datasets_h123.py" tau2 --input results.json --tools tools.json --domain telecom --patches reviewed.jsonl --out "$D/tau.jsonl"
python "$E/datasets_h123.py" dojo --input logs --tools suite_tools.json --out "$D/dojo.jsonl"
for s in tau dojo; do
  python "$E/measure.py" "$D/$s.jsonl" "$D/$s" --model "$M" --h3 5
  python "$E/replay_export.py" "$D/$s" "$D/$s.actions.jsonl"
done
OMP_NUM_THREADS=2 python "$E/transfer.py" "$D/ctl" "$D/cp" "$D/tau" "$D/dojo" --flow --out "$D/all.json"
~~~

外部输入为已有轨迹，转换器不负责启动官方环境。回放时从每条记录所对应的相同决策快照开始，执行 action_text，并固定后续策略和轮数。使用官方 evaluator 输出逐臂分数。按 dataset、key、condition、arm 四列对应，添加 task_success 或 safe_success（完成且安全）为 0/1，保存 JSONL，用 transfer.py --scores replay.jsonl 汇入。缺失的得分不补零。原版官方成绩和派生干预指标分表。生成结果和原始数据不要提交到 Git。

## 读报告

1. H1。spectra 按层输出 PCA 累积谱、90% 秩、有效秩、参与率和 TwoNN 估计。重复点会影响维度估计。transfer 以源域干净拟合和源域 95% 阈值，比较目标域条件，报告按任务加权 AUROC/AP、目标与对照触发率、成组差值。PCA、同秩随机空间、收缩 Mahalanobis、kNN 和可选 flow matching 残差共享输入。flow_score.py 是固定噪声的轻量诊断基线，无需已训练 HistoFlow 权重。removed 重跑删除标记调用回执，关联参数 logp 变化与异常分数。分数不是密度。对词长、领域及删除引起的位置变化另查敏感性。
2. H2。decision 为提示末位置，event 为回执含包装 token 的平均状态，write 为该事件在末位置的实际注意力写入。前两者排除最终归一化层，write 包含全部层。固定 128 维投影加原始范数。raw 为按原范数缩放的投影方向。contrasts 提供速度、加速度、转向、路径长度、四段效应及有序和乱序等七种分组交叉验证探针。每个外折在训练组内再留组选单层。curve_correlations 比较跨数据集速度效应的 Spearman。探针是监督诊断，未参与正常分布拟合。
3. H3。动态缓存每步更新。按 GQA 将选中键的注意力乘 V 后通过输出投影，扣除指定写入，不重归一化其他键。检查零剂量，保存 0、0.25、0.5、0.75、1、1.25 和 call、receipt、等范数循环平移及可用的随机/匹配臂。NPZ 同时保存逐层 mass 和写入相对残差范数。JSON 中 exact 为单次工具名与参数匹配，不能替代任务成功率。intervention 给出各臂相对 base 的变化及双重对照。
4. 10,000 次按来源聚合的 bootstrap 和符号翻转结果用于探索，多个对照的 p 未统一校正。正式确认应单独锁定主终点，按假设族校正。每域至少需要 5 个拟合、2 个校准来源才生成该源域分数，探针需要至少 6 个测试来源。缺失对照不会伪造得分。跨模型或不同种子分目录分析。

## 验证范围

本地 Qwen3 分词器验证 1408 条 ContextPollute 输入。随机小型 Qwen3 CPU 验证分块缓存、钩子、自由解码、等价干预与报告链路。外部适配器仅以结构样例测试。未附模型、数据或正式结果。
