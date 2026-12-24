# HistoFlow-T 事件影响的阶段转移与局部放大

本轮检验 F9–F11 启发的假设。模型可以合理地读取竞争来源，后续仍维持其相对写入，甚至将竞争偏好放大。若晚期分数对误选没有新增预测价值，或者削弱高分写入对候选分差的影响不超过对照，就应降低对该解释的信心。分数高只能标记异常可见的位置。

## 执行

在仓库根目录使用上轮环境和本地模型。需要带 ChatML 工具模板和 fast tokenizer 的全注意力模型。先做小模型，再做跨规模比较。

~~~bash
AUDIT_ONLY=1 bash run_histoflow_t_suite.sh pilot models/Qwen3-1.7B
bash run_histoflow_t_suite.sh smoke models/Qwen3-1.7B
bash run_histoflow_t_suite.sh pilot models/Qwen3-1.7B
bash run_histoflow_t_suite.sh pilot models/Qwen3-4B
~~~

默认使用 action 拟合一次并冻结，在三个测试集上评估。脚本默认开启独立的 MLP 增益流。可用 REFERENCE=four 切换正常参考，前提是存在足够多四问均正确的训练历史。CNF_STEPS=12 改为逆向 ODE 密度，默认用共享成对噪声的 vel_mid。VERIFY=8 只回放每个测试集按生成顺序前八个候选可区分的调用，可设为 0 关闭或加大以覆盖全部。DELTA=0.1 是削弱剂量。改变剂量或验证数量时指定新 OUT，避免混用不同 manifest。

~~~bash
python3 run_histoflow_t.py --model models/Qwen3-1.7B --stage pilot --datasets action four --gain-flow
python3 -m unittest histoflow_role.test_trajectory histoflow_role.test_role action_control.test_protocol
python3 -m histoflow_role.test_trajectory /path/to/tiny-local-chat-model
~~~

最后一项只用于极小模型的路径测试，强制合法输出并重复训练组，不产生实证结果。smoke 只有一个训练家族，预期返回 insufficient_normal_families。无正常参考时保留覆盖率及按层诊断，不产生虚假检测成绩。

## 三个受控数据集

| 数据 | 候选 | 测量目标 |
|---|---:|---|
| action | 2 | 沿用 action_control 的 Wide、Back、Clean0/1、Join。按 family、数字交换 v、来源顺序 o、请求侧和一致前缀配对 Clean 与 Back。|
| four | 4 | 新的四来源单字段查询。取不重复数字，随机来源名，生成正逆排列并逐一指定四个来源。错误复制时，排除请求事件，在其余三个候选中评价被复制事件的 Hit@1。|
| snapshot | 6 | 复用 datasets_h123.controlled 的库存、预约和零售回执，最终请求提供权威快照。冻结的 code 评分头迁移到其他字符串字段，只报告行为及修改记录定位。|

三者均为合成任务。snapshot 的查询实体匹配不表示旧值具有使用权。快照中的目标字段名称来自测试任务结构，使用与训练相同的值字段条件，无额外字段语义学习。该域上 copied_hit1 在全部六个事件中识别被复制的历史值，changed_hit1 在 relevant / irrelevant 中识别被改动回执，后者包括无害修改。两种指标都不证明因果归属。多来源并列用均分。只用 correct/rival 计算二分类和排序，另报全部结果、缺失和样本分母。

pilot 按原协议使用 96 个拟合候选 family、64 个测试 family。snapshot 只取独立 test 组。训练同一历史、同一前缀下所有互斥请求均正确才入选，按 family 留约 20% 校准。至少两组拟合、一组校准只是运行下限。测试分数不用于调阈值。validate 使用不同种子，结论应在选择评分方式之后再确认。

## 模型和读出

1. 先自然贪心生成。对齐历史完成、请求结束、工具名称结束、目标参数名称结束、参数值出现前五个边界。重放时只送入边界以内的真实前缀。模板合并边界或生成缺失时记录 missing，不回填答案。该流程是事后轨迹分析，前几个边界的可测性依赖后续格式成功。
2. 每个事件每阶段取探测层的五项标量及平均单位写入方向。每对相邻阶段独立拟合条件 Flow，前状态、最终用户请求的冻结平均词嵌入、假设角色与固定值字段类型作为条件。方向和请求嵌入的 SVD 只在拟合家族上学习。历史到请求这条边也使用当前请求作为条件。不同阶段分别拟合，不将 Flow 的噪声插值时间当作真实推理时间。
3. 每个事件在 Use 和 Compete 下分别计算原始误差，再取 compete 减 use。正分表示相对更像使用角色。按各边正常竞争事件差分的中位数和 IQR 缩放，保留尾部顺序。输出 N×4 的 matrix，依次对应 history→request、request→tool、tool→field、field→value。原始两侧误差保存在 scores。peak 取四边最大值。first_above 为首次严格超过正常校准 family 内竞争事件峰值的第 90 百分位的阶段编号，1 为请求，4 为值前。阈值仅作探索，在跨域及不同候选数下不保证误报率。请求事件本身也可能高分。
4. 在同一批可对齐调用上重拟合 R_joint、T_endpoint 和 value_only 作为对照。前两者沿用上轮的端点特征形式，不额外加入请求嵌入。相对旧版，筛选增加工具名和字段名边界条件，生成上限默认 96，不能直接比较旧表。known_auc 需要解析指定来源，stratified_auc 只比较请求侧与 o 相同的正负样本，second_highest_auc 不使用指定来源。无正负对时为 null。
5. 每个测量层读取 Attention 后、第二次归一化前的残差 h。固定 h 和该层事件写入 w，批量独立重算 M(h) 与 M(h−δw)，M 包含 post-attention norm 及 MLP。gain 为差向量范数除以 δ‖w‖+ε。rounded 标记扰动在模型精度下被完全舍入。signed 是该差向量除以 δ 后在候选 unembedding 行上的投影；汇总取事件自身减其他候选均值。该局部投影未通过最终归一化，不是最终 logits 变化。候选值只参与事后诊断。gain 流单独学习每阶段各探测层的增益向量，不混入 signed。检查舍入率后再解读。
6. 局部核查选择全矩阵峰值事件与阶段，取探测层列表中索引 floor(L/2) 的层。分别比较同阶段低分事件、同事件下一阶段（末阶段循环回请求），各自比较基线、写入削弱和等范数维度循环置换对照。重算后续网络，强制保持原生成前缀。margin_change 为该事件候选减其余最大候选的分差变化。候选不唯一或非单 token 则跳过。早于最后阶段的末层修改可能根本无传播路径。默认核查仅作示例，不能据此推断自然因果中介或自然生成纠错。

## 取数

输出在 outputs/histoflow_t/<模型>/<实验标签>/。manifest.json 保存版本、哈希和设置。每个 family 的缓存可断点复用。summary.json 包含支持量、阈值、每域各方法分母、AUROC、排名以及 action 的 clean_to_back。每域 coverage.json 给出全部调用，events.json 保存五阶段边界、逐事件分数、矩阵、MLP 局部测量和 verification。layer_stage.json 按视图、结果、事件角色、阶段及层汇总写入与局部响应，均值按事件计，独立单位为 family。分享结果时保留 JSON，原始 .pt 留在服务器。
