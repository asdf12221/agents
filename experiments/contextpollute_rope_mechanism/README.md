# 负向 RoPE 旋转与上下文污染 · 五个机制实验

代码对应 asdf12221/agents 的 e060108a973c89dd89c850608bbee2d04618c830。把 experiments/contextpollute_rope_mechanism 整个目录放在该仓库根目录下的 experiments 里，保留原目录名。以下命令都在 agents 根目录执行。脚本只读本地模型和数据，不上传数据，不发起真实工具调用。目录内的 .gitignore 忽略全部实验文件和默认结果。它不能防止手动强制提交。

## 先运行一次

使用独立 Python 环境，推荐 Python 3.11 或 3.12。安装与机器匹配的 PyTorch，测试版本为 2.8.0 CPU。Transformers 的 AttentionInterface 与缓存接口依赖具体版本，请保留 requirements.txt 里的版本。

```bash
D=experiments/contextpollute_rope_mechanism
python -m pip install -r "$D/requirements.txt"
python "$D/test_physics.py"
bash "$D/run_all.sh" smoke
```

第一条测试只需 PyTorch、Transformers 和原仓库的 V9 代码。smoke 另需本地 Qwen3 分词器、ContextPollute 数据和官方评测文件。它使用随机权重，生成最多两个 token，专门测试从读取到统计的流程。不要引用它的准确率。

| 所需输入 | 默认位置 | 使用范围 |
| --- | --- | --- |
| 分词器和模型 | models/Qwen3-8B | smoke 仅读分词器。真实实验需要权重 |
| OOD 数据 | third_party/Contextpollute/data/test_ood_600.jsonl | 前四个实验 |
| 官方评测 | third_party/Contextpollute/training/eval/lib_pollute_metrics.py | 开启自由解码时 |
| CALL 门控 | results/contextpollute_v4_qwen8b/v4_method_bundle.pt | D3 模式 |
| D3 门控 | results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt | D3 模式 |

公开仓库可能缺少上述第三方输入。数据和评测接口核对自 WeAgentAI/ContextPollute 的 7092220c72a297f0dd5973b1e0b2d70dcb66fb07。如果本地缺少公开输入，可以选择执行下面的下载命令。这里只获取 CPU 流程需要的分词器和官方仓库。已有文件时直接传入路径即可。

```bash
git clone https://github.com/WeAgentAI/ContextPollute.git third_party/Contextpollute
hf download Qwen/Qwen3-8B --include config.json tokenizer.json tokenizer_config.json --local-dir models/qwen3-tokenizer
MODEL=models/qwen3-tokenizer bash "$D/run_all.sh" smoke
```

### 使用自己的模型

```bash
# 路径与 V11 一致时可省略这几行
export MODEL=models/Qwen3-8B
export CP=third_party/Contextpollute
export DATA="$CP/data/test_ood_600.jsonl"
export BUNDLE=results/contextpollute_v4_qwen8b/v4_method_bundle.pt
export D3=results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt
bash "$D/run_all.sh" pilot
# 核对 pilot 的触发率、分词位置、生成长度和匹配误差后可运行完整版本
bash "$D/run_all.sh" full
```

pilot 每项取前 8 条 OOD 样本，task 跑 4 组。full 处理全部 OOD 样本，task 跑 24 组。可用 LIMIT 和 BLOCKS 改写。每次使用新的 OUT 目录，默认在 $D/runs 下。完整实验计算量大，单卡先跑 mass，查看各条件效果后再增加位移和样本。run_all.sh 在实验一禁用概率加权，在实验二、三、四使用 D3 概率加权，在实验五使用已知的合成片段。直接运行 run.py 时所有位移默认不加权，需要显式传 --weighted。

## 单独运行五项

```bash
D=experiments/contextpollute_rope_mechanism
R="$D/runs/first"
# 前四项共用一组 OOD 设置。使用自定义路径时直接传给 run.py。
COMMON=(--model "$MODEL" --cp-root "$CP" --data "$DATA" --bundle "$BUNDLE" --d3-ckpt "$D3" --selector d3 --limit 32)

python "$D/run.py" position "${COMMON[@]}" --out "$R/position"
python "$D/run.py" band "${COMMON[@]}" --weighted --deltas=-512,-1024,-2048,-4096,-8192 --out "$R/band"
python "$D/run.py" heads "${COMMON[@]}" --weighted --deltas=-4096,4096 --out "$R/heads"
python "$D/run.py" mass "${COMMON[@]}" --weighted --out "$R/mass"
python "$D/run.py" task --model "$MODEL" --cp-root "$CP" --repeats 4 --far-gap 512 --out "$R/task"
for e in position band heads mass task; do
  python "$D/report.py" "$R/$e" --plots
done
```

没有训练好的门控时，可把 COMMON 改成下面这一行，并在前四项中去掉 --weighted。oracle 使用已知污染位置，适合验证机制。它和 D3 的端到端表现需分开报告。

```bash
COMMON=(--model models/Qwen3-8B --selector oracle --limit 32)
```

完全没有第三方数据也能单独跑第五项的概率分析。

```bash
python "$D/run.py" task --model models/Qwen3-8B --repeats 1 --teacher-only --out "$D/runs/task_tf"
python "$D/report.py" "$D/runs/task_tf"
```

## 如何检验五个假设

### 1 · 位移符号和跨越 query 的关系

固定同一条样本的选择区间和分数，分别扫描 ±16 到 ±16384 的二次幂，以及 α ∈ {−2, −1, −0.75, −0.5, −0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2}。两种设置共用 base 作为零点。对每段半开区间 [s,e)，t 为扣留的最后一个提示 token 的位置，d_min = t − (e−1)，相对位移为 α d_min。每个历史 token 的虚拟位置为 i + Δ，物理下标和因果掩码保持原样。

只要未加权，α=1 恰好让每个片段最后一枚 token 与初始 query 对齐。equal_frac 单计相等，future_frac 只计严格大于。future_name 和 future_value 随强制解码步更新 query 位置。分母为该样本选中的 token 数，再对有选中片段的样本平均。没有选中片段的样本仍进入全体行为统计。若正移在越界前已比负移差，越界只能解释部分差异。可用 --deltas=-4096,4096 --alphas= 只做固定距离对照。

### 2 · 哪些 RoPE 频带起作用

直接读取模型的 inv_freq。按从高频到低频的下标连续分 8 组，具体配对编号写入 config 文件。head_dim=128 时有 64 个频率，第一组对应 j=0…7，每对坐标为 (j,j+64)。only 只转本组，omit 保留其余组，full 旋转所有组。比较 “only 减 base” 和 “omit 减 full”，分别看单组效果和拿掉该组的损失。局部频带没有单一的等效位置，所以没有跨越比例。建议用多组 Δ 检查是否仅在特定位移下出现峰值。

### 3 · 效应发生在哪些层和头

四个时点为生成首 token、工具名首 token、正确工具和对照工具首次分歧的 token、首个参数值的首 token。所有条件使用相同的正确答案前缀。没有对应位置时留空。heads.csv 的层和 query head 从 0 开始，GQA 下仍按 query head 记录。

- fixed_vanilla_q 在基线的 Q、K、V 上局部重算旋转，不向后传播。
- local 在当前干预轨迹的 Q 上比较旋转前后的注意力。
- total 比较完整旋转轨迹和基线轨迹，包含前层造成的 Q、K 和 V 变化。

status 按工具名划分 Recovery、Damage、StableCorrect、StableWrong，Call 前缀分组改按完整调用判定。热图只定位候选头。进一步检验可用 --layers 12,13 --heads 1,3 --skip 0 干预这些层与头的笛卡尔积，并用相同数量的其他头作对照。建议在独立 seed 上验证。traces 下每条样本的 arm__point 数组形状为 [层, query头, 4]，四列依次为局部原始总量、局部旋转总量、实际总量、区内归一化分布的总变差距离。基线第 2 列存第一个 Δ 的局部反事实，其他 Δ 另存 fixed_rot_* 键。

### 4 · 总量下降能解释多少

每一层、头、解码步都对选中片段并集 S 计算 b = logsumexp(z_rot[S]) − logsumexp(z[S])。区域外 logits 不变。多个片段合并匹配，单段总量不一定相同。

| 条件 | S 内的 logits | 可检验的问题 |
| --- | --- | --- |
| base | z | 无干预 |
| d2 | z + log(max(0.05,1−p)) | 概率先验能否复现效果 |
| rot | z_rot | 完整旋转 |
| match | z + b | 只保留旋转后的总量 |
| restore | z_rot − b | 只保留旋转后的区内分布 |

max_match_error 汇总强制解码和自由解码中局部总量的最大绝对误差。超过 2e−5 立即报错。若 rot 和 match 相近，restore 接近 base，结果支持总量机制。要主张近似等效，先定有实际意义的等效界值，再看配对区间。restore 仍有改善时，区内重分配或后续层交互值得继续检验。不同路径的后续 query 可以改变，不能把组间差直接解释成精确的因果中介比例。

### 5 · 模型是否误以为当前任务已完成

Qwen3 专用合成任务。当前请求始终明确要求重新查询，不执行任何外部操作。每个种子有 16 条完整历史、8 条只有调用、16 条只有回执、1 条无历史。完整历史交叉操纵同工具/不同工具、同订单/不同订单、成功/失败、近/远。回执保留工具和订单信息。只有调用时不存在成败变量。每组通过等长占位使当前请求的位置相同，每四组轮换目标工具和 schema 顺序。默认把 512 个点号填充 token 移到历史前后改变距离，这种控制有模板效应，建议同时检查自然对话。

turn 转整次历史调用和回执，name 只转调用里的工具名，args 转参数对象，entity 转调用及回执内的订单 ID，result 转整段回执 JSON，flag 只转成功布尔值。缺失的片段不产生条件。按字符重叠映射 token，边界可能同时包含引号、空格或括号。各片段会重叠，不能直接把各自效应相加。基线的注意力对每个待比较片段独立计量。

task_contrasts.csv 中 tool_by_success 为同工具的成功减失败，再减去不同工具的成功减失败，按实体和距离平均。change_in_tool_by_success 进一步减去基线的同一交互。decision_correct 衡量是否真的重新调用，copied_entity 只在不同订单时检查是否照搬旧 ID。两者配合可以区分停止调用和参数混淆。

## 输出、复现与限制

- config-*.json 记录模型、位移、频率、层范围和选项。part-*.jsonl 每行一条样本，包含提示哈希、门控分数、实际片段、位移与各组结果。默认不保存自由生成原文，传 --save-text 可保存。结果仍可能含样本标识，请在本地保管。
- summary.csv 给出全体、同工具、其他工具及 D3 触发子集的均值和样本数。合成数据按条件分别统计。behavior_correct 在 CALL_TOOL 上等于完整调用 TCR。DPR 和 DRR 按官方适用集合分别计算，分母见 dpr_den 和 drr_den。truncated 为达到生成长度上限的比例。
- paired.csv 的 effect 为 arm 减 minus，集合内按样本等权。关键量按 seed_id 整组有放回抽样 2000 次，lo、hi 为 95% 百分位区间。只有一个种子时不报告区间。未做多重检验校正。正确率为 0–1，乘 100 才是百分点。
- logp_name 是给定规范调用前缀后的整个工具名 token 对数概率之和。margin 为正确名减固定对照名，div_margin 是两者首个不同 token 的对数概率差。默认优先历史里出现的其他合法工具，否则取排序第一的其他工具。可用 --foils 路径指定样本 uid 到工具名的 JSON 映射。对照工具属于诊断设置，建议用预先固定的竞争者重复分析。logp_call 覆盖规范工具调用字符串，不含 EOS。logp_open 只是开头 token 的概率，不能替代实际调用率。
- --teacher-only 跳过自由生成，不报告 TCR、恢复/损伤或污染采纳率。默认最长生成 192 token。只接受 CALL_TOOL 样本，不静默截断。OOD 采用 V11 的 full_gate，不支持验证集折外评估。仅加载可信的本地 .pt 文件。
- 默认前 floor(0.15 × 层数) 层不做 D5，D2 与仓库一样作用于各层。用 --skip 0 可把作用范围对齐。预填充使用 SDPA，解码阶段用 FP32 分组乘法和 softmax 重算注意力，只改历史 K 对应的 logits，缓存不写入旋转值。每个分支完成后裁回原前缀。真实 BF16 推理与原始融合内核有可能在接近并列的输出上不同。
- 支持单设备、无 padding、全注意力、固定频率的 Qwen3 和 Llama。默认强制目标为 Qwen/Hermes 的 tool_call 格式。Llama 风格参数键为 parameters 时传 --fmt llama，并检查本地模板。多卡按样本分片，各卡用相同的 --out 和 --shards N，不同的 --shard 0 到 N−1。所有分片完成后统一执行 report.py。未完成的分片以 .partial 结尾，汇总脚本拒绝混入未完成分片。重跑时用新目录。

## 文件索引

run.py 管理各实验和解码。intervene.py 实现旋转、分频、注意力总量匹配。cases.py 负责选择器、分词对齐及合成对照。report.py 汇总和绘图。test_physics.py 的五项测试覆盖原生输出一致性、频带、位移、匹配公式和先验/头选择。run_all.sh 串起五个实验。
