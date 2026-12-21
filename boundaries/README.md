# 循环平移为什么在不同模型和字段条件下反转？

[上轮结果与分母](../results/COMPETITION_PILOT.md) · [实现](heads.py) · [命令入口](../run_boundaries.py) · [回到自然机制主线](https://github.com/asdf12221/agents/tree/codex/bias-amplification)

## 问题和预期

上轮统一文本上，路由修正系数正移一位相对原位的候选双对收益在 Qwen3-4B 为 +39.45 个百分点，8B 为 −13.28 个百分点。匹配写入范数后方向保持。8B 的原生完整调用中正移相对无编辑救回 109 对、误伤 118 对。code 在前净 −32/256，flag 在前净 +23/256。上轮按 schema 拆分属于探索，本轮在新任务上检验。

第一问是原生调用的字段交互能否复制。第二问是移动系数经过哪些组和层段会改变收益。第三问是字段影响了生成修正量的计算，还是改变了接收修正量的状态。该实验独立于自然偏好研究，只编辑用于人工纠错的路由系数。原模型参数、查询头顺序和输出投影均不变。

## 一　冻结的四项主检验

使用与主线不重叠的任务种子，每任务两种数字映射、两种来源顺序、两种 schema，共八个请求对。schema 仅交换工具定义中 code 和 flag 的先后顺序。基线根据实际生成测完整调用，不能恢复原生成前缀的行保持基线。每个变体在两个 schema 都有相应行，交互项只记录在 code 行一次。

主模型 Qwen3-8B。每个指标为同任务、同一顺序和映射下 flag 在前减 code 在前，预测为正。主分析是原生完整调用双对率。净收益均以同一变体的未编辑或原位策略为对照。

|summary 键|每侧计算的量|排除的替代解释|
|---|---|---|
|wide/field_gain|正移 − 原位|原位分配与重分配没有差别|
|wide/field_net|正移 − 无编辑|收益仅源于原位策略退化|
|wide/field_match|逐层剂量匹配正移 − 原位|分配影响完全由增量幅度决定|
|wide/field_within|组内移 − 原位|交互必须依赖跨组移动|

每模型 pilot 512 对，交互 256 个配对，64 个基础任务。validate 为 192 个任务。按任务整簇重抽 5,000 次，种子 49031，四项 Bonferroni 双侧 98.75% 区间。只有 validate 主模型、至少 32 个贡献任务、两种 schema 自然重放及共同可编辑率 ≥95%、匹配方向均存在、各对最大实际剂量失配平均 ≤10% 时才判定。核对两侧原始方向，交互为正不等于两侧分别显著异号。其它分析为探索性 95% 区间。

同时报告 plus_rescue、plus_harm、full_flip、plus_invalid、plus_other、竞争答案修复和诱发。原生净收益有限但大量翻转时，分开报告救回与误伤。若原生交互未复现，固定前缀的差异只能作为受控接口效应。四模型做六个同任务配对比较。优先读 4B 减 8B 的 S_gain、plus_gain 和 field_gain，并核对 common_coverage、各 schema 有效任务数及固定前缀候选覆盖。

## 二　组内移动、跨组边界和层段

所有策略复用同一请求对的自然来源注意力比，按层估计原位修正系数。设 H 个查询头分为 G 个 KV 组。local 保持原位。within 将每组的系数循环正移一位。edge 将每组第一个位置的系数在组间循环正移一组。两者按顺序叠加后，程序要求排列与全局 roll(+1) 完全相同。以 32 头、8 组为例，within 和 plus 只相差 8 个位置。

|诊断|对照及解释|
|---|---|
|boundary|plus − within，已有组内移动时增加边界移动的效果|
|boundary_interaction|(plus − within) − (edge − local)，测两因素是否相互依赖|
|boundary_specific|将跨组旋转从每组第一个位置改到第二个位置，同样改变 G 个位置。plus 减 inner_within，另有匹配剂量的 match_specific|
|boundary_random|正移减四个固定随机组循环的均值，每次只更改各组首位。随机种子和真实排列写入清单|
|near_gain、far_gain|只在前半段或后半段重分配，另一段保留 local。time_interaction 为整体收益减两段单独收益之和|
|minus_gain|全局反移相对原位，检查方向性|

17 个原生编辑臂，包含 4 个匹配臂。按原位逐层输出增量的范数缩放其他路径已记录的增量并冻结回放。审计真实低精度相加后的剂量。显式重建 GQA 映射，最大相对误差超过 3% 即停止。原位和正移冻结回放须复现完整输出。查看 manifest 的 protocol_info，重复排列不算独立证据。所有比较使用同一头编号体系，无法从相邻编号推出功能邻近。

## 三　分开工具定义、已生成前缀和修正系数

每种原生工具定义下都强制两种助手前缀，C 为直接生成 code，F 为已生成 flag=0 再生成 code。分别在每个接收状态上应用自己和另一种前缀估计的系数，接收方注意力、V 及后续计算照常更新。M 先输出 mark=0，检查与 F 的 token 数相同。S 保留上轮统一纯文本的匹配前缀，用于跨模型复现。固定路径共 20 个条件，只统计数字位置，不视为自由调用。

- schema_effect 为同一前缀下改变工具字段顺序的平均效应，prefix_effect 为相同定义下改变已生成字段的平均效应，prefix_schema 是二阶差。
- mark_effect 与 flag_mark 对照额外前缀和特定字段。等长只能消除 token 数差异，不能排除语义或格式可接受性差异。
- receiver_effect 固定系数来源改变接收状态，donor_effect 固定接收状态更换系数来源，route_interaction 为二者的二阶差。每个单元的响应统一为正移相对原位的候选双对变化。若主要跟随 donor，再定位系数形成。若主要跟随 receiver，再看接收方写入和下游计算。
- 阅读 F_coverage、common_fixed、S_base_candidate。各条件共同候选覆盖低于 95% 时只作诊断。原生成功与固定读出不能混算。

## 运行

~~~bash
git fetch origin
git switch codex/head-boundaries
python -m pip install -r requirements.txt
bash run_boundary_suite.sh smoke
bash run_boundary_suite.sh pilot
~~~

默认加载本地 models 下 Qwen3-4B、Qwen3-8B、Hermes-3-Llama-3.1-8B、Qwen3-1.7B。可在阶段参数后按顺序给出模型目录。smoke、pilot、validate 分别为 1、64、192 个任务，种子 2153101、2153102、2153103。验证集单独启动，未做模型微调。AUDIT_ONLY=1 仅检查输入任务和配对。默认 OUT=outputs/boundaries，DEVICE=cuda。每模型先导最多 17,408 次编辑后的单请求生成，另有固定前缀和回放开销。

~~~bash
python run_boundaries.py --models models/Qwen3-4B models/Qwen3-8B --stage pilot
python run_boundaries.py --report outputs/boundaries/Qwen3-8B/pilot-heads
python run_boundaries.py --compare outputs/boundaries/Qwen3-4B/pilot-heads outputs/boundaries/Qwen3-8B/pilot-heads
python -m unittest boundaries.test_stats
python -m boundaries.test_models models/Qwen3-8B
python pack_control.py --out outputs/boundaries --stage pilot --dest head-boundaries-pilot.zip
~~~

每模型保存 manifest.json、pairs.csv、summary.json 和逐任务原始 .json.gz。comparison 下为配对报告。打包只包含紧凑文件，保留服务器原始记录供精确复查。代码与清单改变时请使用新 OUT。
