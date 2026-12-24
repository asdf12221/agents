# 研究进度

**exp/multisource-event-rescue**　[四来源定位与纠错](EVENT_RESCUE.md) 从 4795e9b 分出。主看 Back 全部完整调用的联合定位相对随机削弱收益，并核对一致历史正确后新增的竞争误选。小模型 pilot 待运行。入口为 run_event_rescue_suite.sh。

**exp/paired-module-checks**　[后段模块复算及补实验](attention_mlp_checks/README.md)从 8ed7a0c 分出。已有 Competition、ControlProbe 和四来源记录复算完成。模块干预新实验待跑。四来源两模型各 512 次全对，只能检验指定回执排名。

**当前分支 exp/feedback-dynamics**　从 af55143 分出。[实验协议](feedback_dynamics/README.md) 记录后段 Attention 与 MLP 在偏好减半、归零、换向、等强推对及推错时的响应，单独评估 Flow。生成记录保存在 outputs/feedback_dynamics。已完成离线与微型模型流程检查，真实双模型 pilot 待运行。先核对有效覆盖、实际干预幅度及具体方向，再解释各臂差异。

**上一轮 exp/histoflow-t-dynamics**　[五阶段 HistoFlow-T 协议](histoflow_role/TRAJECTORY.md) 从 8f74ff8 分出。上轮 [双模型 pilot](results/histoflow_role/) 已上传。新一轮按事件定位异常阶段，在双来源、四来源和多轮快照上检验，并区分 MLP 局部增益、候选投影和固定前缀干预。路径检查已通过，真实模型效果待测。

上轮 [R、T、CF、I 四路线协议](histoflow_role/README.md) 共用两来源任务，增加层段转移、相反请求条件和局部 K/V 扰动。比较时核对 CF_switch 的前缀筛选与各布局有效分母。I 只测固定前缀敏感性。

**前期分支 exp/histoflow-role-small-models**　[角色条件流实验](histoflow_role/README.md)实现[方法提案](docs/HISTOFLOW_ROLE.md)的两来源 code 检测。先核对各布局与来源顺序下的训练及校准支持。持续占优预测固定选择，尚无多来源因果定位结果。

**前期分支 exp/action-methods-v2-small-models**　[第二轮代码](action_methods_v2/README.md)基于 [V1 双模型 pilot](results/action_methods/) 的 26ecc7b，默认 Qwen3-4B、1.7B。V2 结果待跑。用 `ALPHA_SWEEP=1 bash run_action_methods_v2_suite.sh pilot` 启用四档对称位移。该扫描仅在处理请求后缀时临时旋转中前层 K，与 V1 M3 重算整段历史的操作不同。镜像平均能否抵消共同偏向仍需验证。

固定强度 M7 用全词表 logits 相减，比较 λ=1 和 1.5。T=1、3 的 JS 仅用于诊断。当前逐例输出缺少 F5 所需的候选原始分差，无法单凭 JS 确认低响应失败中保留了多大的请求信号。保留 `test/*.json.gz` 用于追踪各臂行为与诊断。

**前期分支 codex/agent-control-feasibility**　[四模型 pilot-345](results/action_control/) 已上传至 a701473。[F1–F15 研究复核](results/SOURCE_CONTROL_FINDINGS.md)记录了实验操作、分母与反证。Back 上 Direct 四模型均有净增，Qwen3 三个规模的跨顺序全对仍为 0/128，Hermes 为 51 → 61 /128。该换序指标为事后分析。三个预设主臂均未通过整套筛选。仍须独立验证来源命名和排列的影响，尚不能确定自然因果中介或统一可逆窗口。

**上轮 a5fc7c8**　[布局实验](layoutpath/README.md)已有[四模型 pilot](results/layoutpath/)。8B 的 512 对中，Wide 完整双对 243，Back 为 39。4B 和 Hermes 布局净效应反向。缓存换入仅作定位诊断，不能断言自然因果中介或统一的可逆窗口。循环移头已归档。

**最新复核 ae38cd8**　[四模型偏好与布局先导](results/CONTROL_PILOT.md)显示后段 MLP 放大人为偏好变化，Attention 平均抵消。8B 的 221 对布局诱发错误中，固定前缀 L24 已有 205 对共同偏晚，联合干预救回 10 对。去答案轴后原选择性不保持。原 hist_interaction 对称平均恒为零，改用四格重算。优先在 L24 前定位并检验 Back 上的直接锁定。移头字段交互主要跟随接收状态。两组均未正式验证。

**先导数据**　[三组因果检验](controlprobe/README.md)与[独立头边界实验](boundaries/README.md)的四模型结果都在 codex/head-boundaries。旧目录冻结。[复算表](results/LAYOUT_CORRECTED.csv)覆盖四格交互、双向转移和共同变化。

**最近复核**　[四模型 64 任务先导](results/COMPETITION_PILOT.md)中，8B 后段 Attention 平均向早、MLP 向晚，与原预测相反。增强 MLP 请求差分救回 50 对，削弱诱错 71 对。固定晚记录移动早记录会显著改变选择。下一步用独立任务检验布局、偏向形成和恢复之间的因果联系，控制答案信息。尚未正式验证。

**分支**　[主线协议](competition/README.md)和[独立移头协议](headshift/README.md)的先导均上传至 codex/head-permutation 的 8e515d7。统一文本正移收益 4B 减 8B 为 +52.73 个百分点，原生完整调用差为 +11.33 个百分点。独立复核字段交互和误伤。

**最近证据**　[四模型 64 任务先导复核](results/WRITEPATHS_PILOT.md)显示，去直接读出的秩四方向未稳定阻断人工救回。纠错路径中后段注意力写入使偏好相对向晚移动，后段 MLP 平均向早。4B 反转主要随头分配、符号和下游响应改变。一次循环移头在 4B、8B 反向，属探索观察。[原协议](writepaths/README.md)的正式验证未启动。

**最近证据**　[48 任务先导复核](results/RECOVERY_PILOT.md)按[原协议](recovery/README.md)重算，R2–4 通过，R1 共同失控仅 18 个任务。自然恢复与路由纠错均依赖后段 MLP，尚无同一回路或恢复专属性证据。4B 的反转主要随修正量来源变化。末层余量匹配后，曾双对的额外救回优势未获支持。

**上轮证据**　[32 任务先导复核](results/RETENTION_PILOT.md)按[四项检验](retention/README.md)复算，三项通过。零跳第一位共同 L24 双对的 56 对中，8B 比 4B 多双对 28 对，恢复和持续保持的净差分别为 18 和 10 对。4B 原生协议路由干预净增 17/128，固定后续 MLP 仅增 1/128，统一文本净减 13/128。尚未定位自然恢复的因果层段。Hermes 未通过全局覆盖门槛。

**上轮先导**　[24 任务复核](results/MECHANISMS_PILOT.md)显示，零跳第一位两模型 L24 共同双对的 47 对请求中，8B 最终完整调用双对 32 对，4B 为 11 对。局部注意力调节尚不能解释自然错误。Hermes 原生模板覆盖不足，统一 plain 两模型均无有效调用，跨家族机制未验证。

**更早的独立任务复核**　[当时的报告](results/PILOT_REVIEW.md)覆盖三个 Qwen3 规模的五项探索先导和十项主线先导。该批次 validate 已收到 8B 十项、4B 五项、1.7B 三项。

**上一轮动力学先导**　[32 任务复核](results/DYNAMICS_PILOT.md)按[四项判据](dynamics/README.md)核对了三个 Qwen3 规模。H1 的固定头交互与 H2 的两种数字读出分离均复现。H3 的实际正误翻转过少。H4 在 8B 相对单层有增益，与历史平均的差异不确定。L24 后零跳控制率的变化随模型与布局分化，属于新提出的假设，未在新任务中确认。

## 独立探索

在[分支探索索引](explorations/README.md)查看原有预测。8B 三跳联合跟随正确和错误提示的比例为 376/384 对 90/384。4B 和 8B 零跳的目标相位交换净位移均在 24/24 个任务上随布局反向，1.7B 为 0/24。两个现象是否共享机制尚未检验。固定目标坐标后 4B 和 8B 的布局分差反向，保留为反例。

## 已有证据和边界

[跨设置复核](results/FINDINGS.md)保留一条评测结论。需对同一模型和请求比较原始与受干扰输入，才能区分新增错误和原有错误。定位命中率不能替代这项比较。

[旧实验](results/source_study/)和[主线复核](results/README.md)均观察到分数向请求移动而选择不变，且绑定分差从零跳到三跳下降。下表采用 96 个任务的复核批次，限于当前模型家族和任务设计。

## 四项研究

| 研究 | 已观察到 | 还不能推出 |
|---|---|---|
| 1 · 竞争形成 | 三跳中把一致记录改为冲突，1.7B、4B、8B 各有 178、192、211 / 384 次从正确转选竞争值，逆向均为零 | 三跳必然放大冲突损失，或模型在一致时已经辨认出来源 |
| 2 · 信息使用 | 8B 三跳正确提示后，正确调用由 384 增至 612 / 768，错误提示后降至 153。请求末 L18 的来源移植主对比区间跨零 | 模型已在该层算对来源，只是没有使用 |
| 3 · 位置与写入 | 8B 三跳相位对齐净向早移动 +6.62，净正确率变化 +0.39 个百分点，区间跨零。零跳 L24 与 L25 的写入干预在 96/96 个任务中方向相反 | 位置偏好足以解释错误，或后一层自然抵消前一层 |
| 4 · 迁移 | 已上传的三来源和五来源设置中，严格输出均未匹配候选。存在首段代码正确的输出 | 可以据严格零分判断来源选择能力，或已有跨任务机制证据 |

## 下一步

1. 独立验证后段两类写入对来源偏好的相反影响，分离显式增量与上游变化带来的响应。
2. 核对头编号和 KV 展开，用多种预置置换、实际剂量匹配及自由生成检验移头效果。
3. 共享方向保留为反证。新增检验单独冻结，不改既有验证口径。[旧数据复算范围](results/README.md)。
