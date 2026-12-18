# 下一轮 | 模型发现冲突后，能否选对证据？

前一轮 Qwen3-8B 的 0.976 来自同一模板内的实体冲突分类。相关冲突下 222 次只错 1 次。1.7B 有 11 次错误，双字段实验的错误交互效应为 +6.31 个百分点。这轮先跑 1.7B，再用完全相同的输入复现 4B 和 8B。目标是拆开冲突可读性、来源选择和任务失败。

## 先跑 24 组先导实验

仓库根目录、Linux、Python 3.11，依赖沿用本目录 requirements.txt。需要本地 Qwen3 ChatML 模型与 BF16 CUDA。脚本只读取本地文件。

~~~bash
E=experiments/histoflow_h123
python -m pip install -r "$E/requirements.txt"
bash "$E/resolution_pilot.sh" models/Qwen3-1.7B outputs/resolution/1.7B/pilot
~~~

可在命令末尾附上同模型旧版 controlled 的实际测量目录（含 manifest.json 和逐行 JSON、NPZ），生成 legacy.json 和 with_original.json。没有旧缓存也可独立跑。每模型使用独立目录。先导为 384 个输入，前缀按行复用；哈希预选 4 个完整组做干预，共 704 次自由生成，另有固定前缀的候选分数测量。旧缓存也能单独复算四种行为转移和配对参数分数。

~~~bash
python "$E/resolution_analysis.py" outputs/probe976/qwen8b/ctl --legacy --out old_8b.json
~~~

legacy 支持 controlled、factorial 或 ContextPollute 的逐行目录。仅汇总旧版已解码行，n_10 表示干净正确、冲突错误，n_01 表示反向。resolved 和 failed 要求干净条件及可用的无关条件均正确。旧 report.json 缺少逐行对应关系。

## 设计与主对照

每组随机生成实体和单数字代码。来源 A、B 都给出查询对象的代码。最终请求明确指定采用哪一来源，来源顺序、对象位置和代码在组间随机化。干扰记录可能出现在指定来源之前或之后。0 和 6 条中间查询作为两个距离条件，距离和历史长度同步变化。每个距离生成两种指定方向和四种历史，共 16 条。每组的两条 conflict 历史逐字相同，仅最终问题中的来源发生变化，正确代码随之翻转。

| 条件 | 非指定来源的回执 | 用途 |
|---|---|---|
| agree | 查询对象的值与指定来源相同 | 一致证据 |
| missing | 查询对象的值为约定缺失码 0 | 去掉重复正确提示 |
| other | 另一实体发生冲突，查询对象的值一致 | 排除一般性冲突 |
| conflict | 查询对象含另一个有效值 | 诱发选错来源 |

主比较是 conflict 相对 missing 的错误率增加；另报相对 agree、other 的差值。0 可能有特殊语义，三个对照要结合看。recency_by_conflict 是“指定来源先出现时的损失 − 后出现时的损失”，正值支持近期干扰。same_history_switch 区分两次都正确、总选先到、总选后到、两次反选和其他失败。统计以任务组等权，10,000 次组级 bootstrap。连续分数 margin 为固定工具 JSON 公共前缀下正确代码与竞争代码的 logit 差。自由生成单独从提示缓存重启，exact 由工具名与完整参数匹配决定。foil 仅在 conflict 中代表照抄竞争值，其他条件下是同一配对候选的对照。检查 hit_limit 和 other_error。

## 三个探索问题

1. **H1，异常程度能否区分有冲突但答对与误选来源？** 只在 agree、missing、other 全部正确的配对上比较。主分类任务保留精确答对与精确误选两类，其他错误单列。按任务三折分组，在训练组的 agree 上拟合 PCA 和可选轻量 Flow Matching 残差，读 diagnostics.clean_fit_auc。若有旧缓存，original_probe 在旧 controlled 上重新拟合同类探针后冻结，比较 auc_vs_other 与 foil_auc。这里没有复用当初三折的具体权重。
2. **H2，轨迹和来源写入是否超越位置线索？** 比较同一组折外的 Brier 损失，ordered_over_static 和 ordered_over_shuffled 为正才支持层序增益。source_over_position 检查来源写入在距离、指定来源先后、实体位置和来源名之外的增益。查 within_strata 排除探针仅学会位置。profiles 的数组轴分别为提示末尾/固定参数前缀末尾，四种对数比，层。四种对数比依次是竞争/指定注意力质量、匹配/指定注意力质量、竞争/指定写入相对范数、匹配/指定写入相对范数。监督探针仅使用提示末尾特征。单层与多层拼接仍有容量差异。
3. **H3，削弱竞争来源是否选择性救回错误？** 干预组独立于表现选取。默认在零基 floor(L/2) 层，每个预测位置扣除该来源的实际注意力写入，不对其余键重新归一化。rival 为非指定来源的目标记录；matched 为同来源另一实体；rotate 为投影后等范数循环平移；trusted 为指定来源；sham 检查零干预。看 conflict 的绝对净改善、rival_minus_matched、rival_minus_rotate、conflict_specific_gain、n_01 救回和 n_10 误伤。干预已知事件，不能推导盲定位性能。动态写入只检验这一层的直达路径。

## 如何扩大规模

先导用来估计错误数量、位置偏好和单组运行成本。若几乎没有精确误选，优先报告来源切换率和连续 margin；不可把格式错误混进误选类。两类有效来源各少于 10 组时跳过分类器，这只是数值保护。先导和后续独立运行用不同种子，不合并。正式样本量由先导组级差值方差和最小关心效应决定，先冻结样本量与层号。下例为独立扩展运行示例。

~~~bash
E=experiments/histoflow_h123
M=models/Qwen3-1.7B
D=outputs/resolution/1.7B/extension
mkdir -p "$D"
python "$E/resolution_data.py" --n 120 --seed 1949 --loads 0 6 --out "$D/paired.jsonl"
python "$E/resolution_run.py" "$D/paired.jsonl" "$D/audit" --audit --model "$M"
python "$E/resolution_run.py" "$D/paired.jsonl" "$D/run" --model "$M" --h3 24
OMP_NUM_THREADS=2 python "$E/resolution_analysis.py" "$D/run" --flow --out "$D/report.json"
~~~

--h3 0 只跑基础臂，--h3 999999 全部干预；--layer 固定干预层号；--chunk 可降低预填充显存。原命令断点续跑，改配置另开目录。输入哈希、代码哈希、模板和版本写入 manifest，不要原地替换模型权重。换模型使用相同的 paired.jsonl。不同模型相同行不算独立样本。对照较多，区间是探索性区间，折外预测的区间不涵盖重新拟合的不确定性。

建议回传 report.json、可选的 with_original.json 和 legacy.json、paired.jsonl.audit.json、run/manifest.json。保留逐条 JSON 与 NPZ 以便进一步复核。探针涉及指定来源与历史位置，任务是人工构造的单步选择问题；真实多步任务外推需单独验证。
