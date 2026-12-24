# 请求切换时，后段 MLP 还在支持同一个值吗？

在本分支根目录可直接设置 `PKG=attention_mlp_checks`。新模型补实验尚未运行。

## 历史事件定位的补充复算

执行 `python attention_mlp_checks/audit_events.py`。数据来自 results/histoflow_t/各模型/pilot-action-action-four-snapshot-gain/four/events.json。每模型 64 个任务、512 次调用，所有调用都正确。以参数值生成前的局部 MLP 响应给四条回执排序，核对第一名是否为请求指定的回执，并列平分。六个测量层等权。signed 是该事件对应数字的投影减另外三者的平均投影。abs_signed 是逐层取绝对值后再平均。value_only_gap 使用已存的 gap。均为事后对照。

|指定事件 Hit@1，分母 512|局部增益|signed|abs_signed|value_only_gap|
|---|---:|---:|---:|---:|
|1.7B|64|20|500|511|
|4B|105|219|333|510|

局部响应强度包含增强和抑制。用独立的错误样本才能检验污染定位。建议在有多个合法竞争者的任务上，先固定排名，再逐事件弱化并重算完整调用，用救回、误伤和随机事件对照确认影响。不要把被复制的值直接用作因果标签。

这是一组独立的复算与补实验脚本。配合 asdf12221/agents 的 exp/feedback-dynamics 分支使用，参考快照 8ed7a0ceb6e5dee77dba5160c927b33cdd816b21。无需把脚本复制进仓库。所有模型权重从本地加载。程序只判工具调用文本，不执行任何工具。

## 先看现有证据

本次复算读取 results/competition/<模型>/pilot-natural/pairs.csv 和 results/controlprobe/<模型>/pilot-separate/pairs.csv。audit.json 内含相对路径及文件散列。两批均为 pilot，各 64 个基础任务，不能把每对请求当成独立任务。Competition 只在 Wide 零跳的预先分配子集上干预。ControlProbe 另设 Back，剂量与处理不同。统计按完整调用计分，两个相反请求都答对才算双对。同一语义下两种排列均双对才算跨顺序全对。

### 观察一　冲突的方向比是否冲突更有信息

固定两个值的顺序，在两次请求中分别把模型后段所有 MLP 写入投影到同一候选分差轴上。两个结果同号意味着 MLP 在两问都更支持同一值，异号意味着支持的值发生切换。注意力也同理。原 CSV 的 far_m_x 和 far_m_y 各按本题正确值减竞争值定义，两个轴的方向相反。因此原表里的乘积小于 0 才对应支持同一值。换成固定候选轴后则是乘积大于 0。固定分母为每次未编辑请求自己的最终 RMS，读数不包含后续重算。

|自然零跳，Wide|MLP 同推一值时双对|MLP 推不同值时双对|已双对中 MLP 两问都推对、Attention 两问都反向|
|---|---:|---:|---:|
|Qwen3-1.7B|21/899|104/125|13/125|
|Qwen3-4B|15/913|92/111|82/107|
|Qwen3-8B|66/615|378/409|230/444|
|Hermes-3-Llama-3.1-8B|79/538|400/473|28/479|

其中 Qwen 各 1,024 对，Hermes 1,011/1,024 对有可复放的自然前缀。MLP 写入本身进入最终分差，关联包含直接代数联系。4B 和 8B 的后段为从零计数的 L30–35，1.7B 为 L24–27，Hermes 为 L27–31。

8B 在 L29 后两问都偏同一值的 655 对里，后段 MLP 仍推同一值时双对 22/492，改推不同值时 137/163。L29 当时双正的 369 对里对应为 44/123 和 241/246。不同值并不保证方向正确。分层依据是候选读出，结果依据是完整调用。

### 观察二　同一种内部干预对不同状态有效

Competition 由同一历史下的两问和交换记录顺序后的两问构造写入差。各层的顺序成分等于原排列与交换排列的两问平均写入之差的一半。order_both 给 Attention 加半个顺序成分，给 MLP 减半个顺序成分。request 给当前问题的 MLP 加上本问减另一问写入差的四分之一。仅在生成 code 值的那一步改动，后续实时重算。

|Wide 干预，每模型 512 对|原始|只增强 Attention 顺序成分|只削弱 MLP 顺序成分|两项一起|反方向一起|增强 MLP 请求差异|
|---|---:|---:|---:|---:|---:|---:|
|1.7B|65|65|53|50|72|82|
|4B|57|87|169|201|22|111|
|8B|202|216|247|270|161|252|
|Hermes|246|251|257|263|215|255|

8B 原始 MLP 给两问推同一值的 325 对中，联合操作救回 70 对、破坏 3 对，增强请求差异救回 34 对、破坏 0 对。推不同值的 187 对中分别是 11/10 与 16/0。由此在同一批已记录干预臂上事后选臂，得 285/512。按输出是否一致选臂得 283/512，配对差 +0.39 个百分点，64 任务簇 bootstrap 95% 区间 [−0.78, 1.76]。该比较未证明内部读数优于输出。1.7B 的对应选择规则为 75/512，低于固定增强请求差异的 82/512。Hermes 仅编辑 502 对，其余回退。

另一批 ControlProbe 的 pm 是以匹配剂量增强 MLP 请求差异并减弱 MLP 顺序成分。8B Wide 跨顺序全对由 41/256 到 81/256，Back 仍为 0/256。此结果与上面的联合操作不同。零跳与三跳匹配的 256 对中，4B、8B 的正确候选分差随请求正确变化均由 256 对分别降至 127 和 133 对。这里仅测候选分数的方向。

## 复算已有 pilot

在仓库根目录执行，先将 PKG 换成解压后的脚本目录，运行环境沿用仓库依赖。复算脚本只需要 Python 与 NumPy。

~~~bash
PKG=/path/to/attention_mlp_checks
python "$PKG/audit_pilot.py" --repo . > audit_local.json
python "$PKG/test_checks.py" -v
~~~

## 下一轮直接检验

优先以 Qwen3-4B 看效应，用 1.7B 做反例检验。8B 有最显著的状态差别，资源允许时优先复核。建议先跑 smoke 再跑 pilot。以下命令把输出放到仓库同级的新目录。

~~~bash
PKG=/path/to/attention_mlp_checks
MODEL=models/Qwen3-4B
OUT=../paired_module_results
python "$PKG/run_followup.py" --repo . --model "$MODEL" --stage smoke --audit
python "$PKG/run_followup.py" --repo . --model "$MODEL" --stage smoke --out "$OUT"
python "$PKG/run_followup.py" --repo . --model "$MODEL" --stage pilot --out "$OUT"
~~~

- smoke、pilot、validate 分别为 1、32、128 个新任务，种子依次为 3881401、3881402、3881403。默认 CUDA，单模型运行。每任务有 Wide 零跳、Back 零跳、Wide 三跳三组。每组两种字段声明顺序和两种来源顺序，共 4 对，各组配平相同答案映射、目标和问题来源。不同任务轮换目标和映射。pilot 每个条件为 128 对、256 次调用、64 个跨顺序组合。没有三跳 Back 或无冲突控制，不能据此报告真实 Agent 可部署性或干净无损。
- 原生模板自然生成，四条输出到达同一 code 数字前缀且可精确重放才编辑。未匹配的行回退基线并计入总分。报告 matched 和 pairs。若 coverage 低于 95%，先查原因。逐任务原始输出保存为 00000.json.gz 等，汇总为 summary.json。相同参数可续跑，若代码或权重变化请换输出位置。
- 12 个实时臂。identity 是原样回放，zero_A、zero_M 分别将后段 Attention 或 MLP 输出清零，只改这个 token，允许后续重算。清零幅度不同，属于压力测试。order_A、order_M、order_both、request 复核已有操作。request_lock_A 在增强请求差异时将后段 Attention 写入逐层固定为未编辑值，后续 MLP 仍重算。锁定与清零回答不同问题。
- shared_M 取两问自然分支的 MLP 共同偏向，逐层沿候选差轴扣掉该分量。设 u_q 为按固定 token ID 排序的输出头差乘最终归一化权重，再除以该问题原始 RMS。每层 b 为两侧 u_q 与 MLP 写入点积的均值。实时修改量为 −b u_q / ||u_q||²。在线路径会重算，保留请求差异的等式只在固定直接读出下成立。reverse_shared_M 反向注入，random_M 使用同层、同范数、按输入确定的随机方向。
- logit_matched 仅在两候选 logits 上减去同样的总分差，logit_request 减去两问原始候选分差的均值。每次将改动平分到两个候选，保留其余词表与正常续写。都使用任务提供的无序候选集合。两候选与反事实请求可获得是本实验条件。
- M_gate 和 output_gate 都在 order_both 与 request 中选一。前者依据 MLP 是否同推一个值，后者依据两侧首选是否为同一合法候选且分差非零。同推一个时选 order_both。output_skip 在输出已经不同或无法判定时不编辑。均复用各臂实测输出，不叠加误计样本。gate 是离线选择规则，未测推理节省。
- 先看 Qwen3-4B Wide 零跳的 order_both 与原始行为，再看 1.7B 和 Back 的方向、误伤和跨顺序全对。8B 应单独核对 M_gate 相对 output_gate 的配对差，以及 MLP 同推一个值和推不同值时两种干预的差别。shared_M 相对 logit_matched 与 logit_request 都有增益才值得把内部编辑作为应用主线。request_lock_A 相对 request 若能增加正确调用且未扩大误伤，再定位具体头。三跳是范围检验。
- 结果同时包含单次完整调用正确、双对、跨顺序全对、单次与成对救回和误伤、无效及其他输出。区间按任务整簇抽样 5,000 次，种子 49031，属于未校正的描述性 95% 区间。独立确认应预先冻结主要比较，保持 validate 未见。已有 4B、8B pilot 不等于新实验结果。
- 本地仅用微型随机模型测试接口。随机权重不能自然稳定生成目标格式，--tiny 使用人工前缀检查实际 hook 和后缀解码。--audit 只检查输入。二者均不提供性能证据。

