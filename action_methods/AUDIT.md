# 六个来源控制方案的代码审计

本分支基于 `0cdf6e8` 和用户提供的 `action_methods_exp_mechanism_methods.zip`。保留六个方案及原有比较臂，未重复应用包内补丁。下述阈值和样本规模均来自代码。此处没有真实权重的效果结果。

## 影响实验解释的修复

| 位置 | 原行为和风险 | 当前处理 |
|---|---|---|
| common.py · antagonism_stats | M2 从 natural 得到 [1,1,H] 写入，直接矩阵乘法无法计算向量余弦。原测试只覆盖向量 | 将单个决策位置的写入展平。测试对比两种形状 |
| runner.py · collect_train_features_one | M3b 原分组缺 v 和 o。循环取训练伙伴时，同组末尾可能接到另一种来源顺序或值配置，错误约束不同目标一致 | 以 (family,v,o,view,side) 分组，只配同一请求的三个偏移 |
| runner.py 和 run_action_methods.py | 任一学习臂不足 8 条训练记录时，原实现复制基线作为整臂成绩 | 将未拟合方法列在 unavailable，排除其评分。直接调用评估器漏传模型会报错。训练记录单位分别为层、请求、增强行，均不能充当独立 family 数 |
| runner.py · summarize_methods / write_report | 原置信区间依赖输入顺序，重复记录可覆盖匹配表 | 按 family、v、o 排序，拒绝重复、不平衡、缺失网格或比较臂不符。保留各侧 mark 和配对资格，汇总边界覆盖 |
| run_action_methods.py | 旧缓存缺少超参数、依赖版本与模型权重校验，训练数据指纹写入后未核对 | 冻结配置、词表、模板、权重、脚本和 action_control 代码散列，检查训练文件及评估用检查点指纹。改变配置请换 OUT。限全注意力、静态 RoPE 的 Qwen3/Llama，至少七层 |

## 逐方案读法

- **M1** 在训练集基线答对的调用上，用后段 Attention 写入和层位置预测 MLP 写入。由零点积分四步，偏差超过训练分位数 90% 且余弦低于 −0.05 才拉回超出部分。训练时以高斯噪声为起点，零起点预测只是一种确定性估计。与 M6 直接比较时，门槛和修正方向都变了，无法单独归因给 Flow Matching。
- **M2** 训练只收双侧正确对。固定 code 探针前缀测两合法请求分布的 JS 和局部相位敏感度。默认候选 0、±32，局部偏移 ±4。选择请求响应不下降且效用提升的偏移。每侧还需异常分数超过训练 85% 分位、请求 JS 至少 0.02。触发后重跑请求后缀并恢复历史 K，从头贪心生成。需要配对请求和已知事件区间，计算成本含原始生成。分数是速度误差代理，未校准为概率。
- **M3** 重新预填整段历史，将第二个目标事件的虚拟位置起点移到第一个。nomask 仅改坐标，主臂额外屏蔽后事件对前事件的直接注意力。仍保留中间 token 的间接通路。两个臂都改变了位置，缺少只加掩码的对照。稠密掩码和整段预填的显存开销需实测。
- **M3b** 在训练正确侧，以未扰动的真实请求状态为终点，用中性选择符状态、真实请求 pivot 及真实与中性之差训练桥。增强时旋转覆盖探测和决策回放。零偏移的条件含终点差值，模型可能学会重构输入。低维重构也会改变子空间外分量。单凭修正幅度不能推断学到了去污染方向。
- **M6** 后段同层两写入余弦低于 −0.15 时，按强度削弱反向投影，与削弱整条 MLP 写入比较。余弦描述全向量几何，不能推断哪个来源正确。干净调用也可能受损。
- **M7** 把选择符换成单 token 占位符，比较真实与占位请求的 JS，自适应减去正投影或 logits。此 JS 与 M2 的双合法请求 JS 定义不同。占位符状态还携带格式、语义和共享历史，不能解释成纯布局先验。

## 分母与结果检查

`action_control/tasks.py` 生成独立训练和测试种子。训练仅 wide、back，要求两侧都生成 code 边界且此前缀一致。用训练答案筛选成功轨迹，因此三个学习方法依赖训练标签。测试时基线按实际生成评分。M1、M3b、M6、M7 沿用已生成前缀，在 code 值前干预一次后继续生成。缺边界的单侧保留基线，M2 该侧也不触发。M3 独立生成。eligible_pairs 只统计同前缀双边界对，不能当作实际干预次数。

| 阶段 | 训练 / 测试 family | 每测试视图请求对 / 调用 | back 跨序四次全对分母 |
|---|---:|---:|---:|
| smoke | 1 / 1 | 1 / 2 | 0 |
| pilot | 96 / 64 | 256 / 512 | 128 |
| validate | 256 / 192 | 768 / 1536 | 384 |

先核查 training.json 和 summary.json 的 unavailable，再读 back 的 both_correct 和 paired 中的 gain、loss、delta 及 5000 次 family bootstrap 区间。跨序按同一 family 和 v 匹配两个 o。matched 中 rescued 的分母为 induced_rivals，clean_harm 的分母为 clean_correct，flag_harm 的分母为 join_flag_correct。分母为零时比例未定义。逐例追踪见 test/*.json.gz 的 arms、boundaries、diagnostics 和 pairs.csv。比较臂的诊断并非全部独立记录，耗时也是整对合计。

## 离线验证

```bash
python -m unittest action_methods.test_methods action_control.test_protocol
python -m unittest discover -s tests
python -m action_methods.test_integration /path/to/local/chat-tokenizer
```

集成测试使用兼容任务模板的本地分词器、随机七层 Qwen3 和 Llama，强制合法输出并重复训练记录以走通拟合、加载与各臂前向。它不验证自然成功率、每个门控都触发、GPU 数值稳定性或真实规模吞吐。CLI 的 --audit 只生成任务元数据。正式结果仍需真实权重，建议先检查边界覆盖、未拟合列表与干净误伤。
