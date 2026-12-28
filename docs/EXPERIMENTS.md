# 从来源控制到污染修复，实验逐项回顾

[当前基线](../README.md) · [全部分支与提交](BRANCHES.md) · [方法对应实现](METHOD.md) · [逐模块消融](ABLATIONS.md) · [本轮生成统计](../results/dual_hr/README.md)

这里按问题组织实验。每条线索都要过两道检查。它测到了什么？它能否解释当前方法的一个具体选择？只在合成任务中成立的现象保留为动机。最终是否纳入基线，优先看同一批历史上的定位、完整生成与干净误伤。

| 原问题 | 实验改变了什么认识 | 当前方法的决定 |
|---|---|---|
| 哪段内容对决策最重要？ | 相关、被读取、被复制、能通过干预修好，是不同的事件集合。 | 先排序，再单独测试削弱后会发生什么。 |
| 在哪一层找污染？ | 同一个样本能在后段失去、保持或重新出现正确偏好。 | 保留跨层轨迹，同时测整体形态和中后段变化。 |
| 发现 Attention 和 MLP 对抗，能直接关掉一方吗？ | 方向随当前偏好和任务改变，抹掉整段计算也会破坏正常调用。 | 把写入方向用于观察，实际干预限定为一个历史区间。 |
| 该不该只改最后一步？ | 后续缓存可能已经读过错误记录，直接和间接读取的效果有差别。 | 在生成中抑制目标，同时有限重算后续缓存。 |
| 为什么还要检查工具格式？ | 减少候选偏差有时会破坏合法输出。 | 报告真实生成，用 schema 防止结构等级下降。 |

<a id="mechanism"></a>
## 一　先确认污染改变的是选择，还是仅改变了分数

**早期四项 Study。** [三模型、24 个共享基础任务的先导](../results/README.md)用一致/冲突、明确提示/占位提示、相位对齐/无关对齐、双来源/多来源四类干预。三跳时 Qwen3-1.7B、4B、8B 分别有 42、46、50 /96 次从正确转成竞争值。8B 加明确提示使完整调用从 98 到 162/192。相位对齐改变了候选偏好，未得到相对无关位置的稳定行为增益。外部三、五来源的严格匹配还受多 Token 输出与截断影响。此后，固定前缀分差、完整调用、因输入变化而新增的错误分开计数。

**读表约定。** 双来源对照把同一历史问两次，分别指定早、晚记录。两问都答对才算“完整双对”。“双正”仅表示两个固定前缀上的指定候选分差均为正。Wide、Back 是不同的历史布局。这里一对是两个相反请求，到了 ContextPollute 才换成同请求的干净/污染对。一个任务族可产生多次换序、字段和取值变体。

**为什么还要按模型定义诱发错误？** [旧数据的交集审计](../results/FINDINGS.md)在三模型都答对原文的 361 条中找到 125 条至少使一个模型出错。其中 95 条只影响一个模型，9 条三个都错。另一方面，[原始元数据](../results/dual_hr/README.md#metadata)中，仅靠重复调用 ID 就能指到 535/600 条注入。这个线索告诉我们数据是怎么构造的，却不告诉我们哪个模型会错。因此后续同时保留编辑标注命中和真实行为损害两项指标。

### 第一组　为什么要把“能响应请求”和“选对答案”分开

[操作、原始批次与 F1–F4](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#behavior) · [F5–F7](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#scores)

| 发现 | 操作和结果 | 对方法的含义 |
|---|---|---|
| F1 提示跟随 | 8B 三跳，对同一输入追加正确、错误或中性提示。两个块内位置各 384 次，中性答对 186、192，正反提示联合跟随却是 376、90。 | 单次准确率相近，背后的决策依据仍可能不同。追加提示本身也可能被当成新指令。 |
| F2 固定选晚 | 去掉追加提示，只换请求。8B 三跳第二位的 192 对全部两问选晚。单问正确仍有 50%，完整双对为 0。 | 单侧平均数会掩盖对请求的不敏感。后面坚持同任务成对计数。 |
| F3 布局与距离 | 8B 每布局 512 对，固定晚目标，早目标平均位置 319 → 568。问早时正确 304 → 20，问晚时 410 → 511。 | 不能只靠“离请求近”决定谁危险。 |
| F4 相位交换 | 只交换目标历史 K 的相位，保留 V 并扣无关位置对照。零跳下 4B 与 8B 各 24/24 个任务在两种块内位置呈反向，1.7B 为 0/24。 | 固定角度干预可能出现方向差，后来 D5 对照直接测注意力质量。 |
| F5 响应被共同偏向压过 | 令 x、y 为分别问早、问晚时请求目标相对竞争值的分差，S=(x+y)/2，R=(y−x)/2。双正要求 S 大于 R 的绝对值。4B Back 中 S>0 有 502/512，实际完整双对仅 68/512。 | 响应统计量不能直接替代最终调用正确性。 |
| F6 两种变化并存 | 8B 同任务匹配 512 对，Back 减 Wide 的 S 均值 −3.99，R +15.91。 | 既可能损失请求信号，也可能增加来源偏向，不能把所有错误归给一个模块。 |
| F7 换序交互 | 固定任务、字段和取值映射，比 A 先和 B 先。每模型 64 个任务、256 组。Back 下 S 差在 4B 为 +5.61，在 Hermes 为 +0.41，后者区间含零。 | 换序会影响响应本身，跨模型的方向和强度需要另验。 |

### 第二组　模型是在什么时候失去控制的

[动态与保持 F8–F9](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#trajectory) · [写入与推偏 F10–F11](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#modules) · [缓存路径与恢复 F12–F13](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#paths)

| 发现 | 实验和观测 | 如何使用这条证据 |
|---|---|---|
| F8 读出最终选择 | 16 个任务拟合、16 个任务测试。4B 三跳 1,024 条留出记录，从 L22 到 L24，读出模型实际选择的准确率 31.35% → 98.83%，读出正确值 21.19% → 50.78%。 | 能预测模型会说什么，并不保证能读出正确来源。 |
| F9 保持、丧失、恢复 | 4B 零跳第一位 512 对，L24 有 133 对双正，6 对保持、25 对恢复、102 对丧失。4B 和 8B 在中层均双正的同一 56 对中，最终完整双对为 18 和 46。 | 单次末层快照丢掉了过程差异，支持观察多层。天然分组不确定哪层造成失败。 |
| F10 相反写入 | 8B 1,024 对按 L29 偏好分组。偏晚的 412 对，后段 Attention 和 MLP 对 R 的平均写入为 −4.93 和 +11.38。偏早的 243 对为 +2.41 和 −5.61。其余 369 对未落入两组。 | 写入方向与当前领先项相关。即使 Attention 在反向写入，也不能由此称它在识别正确答案。 |
| F11 人工推偏 | 保持两来源总注意力质量，改变其相对分配。8B Wide 原本完整双对的 232 对中，推晚后早请求误选 37 次，锁回后段 MLP 为 5 次。推早方向为 35 → 2。 | 在该干预下，后段 MLP 参与了放大。自然出错也可能更早形成，不能把“锁回原值”当作线上可用的读心操作。 |
| F12 间接读取 | 在 Wide/Back 间交换历史缓存。8B Back 512 对，原固定前缀首选双对 37。只在处理请求后缀的第三层段读 Wide 历史为 78，只在预测数字时换入为 37，无关供体的后缀操作为 23。 | 后缀状态也会携带历史影响。换入范围扩大至前四段时合法候选覆盖只有 14/512。缓存混合不能证明自然中介，支持额外测试后缀重算。 |
| F13 局部回放 | 固定后段 MLP 取纠错轨迹，再切换其他部件。4B 的 1,024 对中，原始、完整纠错、仅回放后段 MLP 的完整双对分别为 97、216、256。 | 叠加更多纠错操作可能抵消收益。这个实验需要双轨迹，不能直接当成部署方法。 |

**追问自然恢复与人工纠错是否共享少数方向。** [WritePaths](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/WRITEPATHS_PILOT.md)在独立任务上拟合秩四子空间，先去掉数字读出轴，再对照等范数正交扰动。8B 的 143 对来自 52 个任务，去恢复方向与正交对照相比，自然双对 80 → 78，人工双对 81 → 83。大范围 MLP 写入差对两者都重要，但未定位到共享的特异低维方向。

**追问干预能否逆转错误。** [Retention](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/RETENTION_PILOT.md) 中 4B native 的 128 对，原始双对 13，半剂量减共同偏向 23，完整消减 30，反向增强 6，等范数随机 13。此处需要反向请求和已知来源范围。对照证明指定条件下能改变选择，尚不能提供无标注定位。

**独立的移头实验。** [Head boundaries](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/CONTROL_PILOT.md) 每模型 512 对。循环正移与原位比，原生完整双对在 4B 为 +9.77 pp、8B 为 −5.27 pp。统一文本和原生结果也不同。停止把固定移位当成通用修复。当前逐头抑制保留了头与其原始输出的对应。

### 第三组　怎样把受控现象转成在线操作

[F14–F15](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md#actions)以 Direct 和多个学习器比较单次实际调用。F14 只看原本两个请求给出同一合法候选、其他字段正确的 Back 输入。4B 的 221 个可重试对，Direct 救回 23 个。按另一半任务估计请求敏感度上四分位阈值后，选中 53 个，覆盖 21 个救回。1.7B 的分层一致率只有 0.556。这个后验切点不适合直接推广。F15 在 4B 的 256 对上，Direct 把完整双对由 35 提到 57，但同一任务换序后的四问全对仍为 0/128。**修好一个排列与恢复请求控制要分开报告。**

| 实验 | 试了什么、结果如何 | 取舍 |
|---|---|---|
| [Action methods 第一轮](https://github.com/asdf12221/agents/tree/056548d3dc60bf8ee6f33c11bf7b4eec0e4a0755/results/action_methods) | 4B 每布局 256 对。Wide/Back 双对基准 18/35。M1 对抗流、M2 流门控 RoPE、M6 MLP 阻尼均为 18/35。M3 并行 RoPE 为 0/60，M3b 桥接流为 12/32，M7 中性请求去偏为 26/41。 | M7 有局部信号。M3 在一种布局获益而在另一种失效，单独查看 Back 会选错方案。 |
| [Action methods v2](https://github.com/asdf12221/agents/tree/056548d3dc60bf8ee6f33c11bf7b4eec0e4a0755/results/action_methods_v2) | 同一 4B 口径，等化 RoPE 24/48，镜像 20/41，中层 CFG 26/30，MLP 增益 20/38，RoPE STN 24/49，神经控制器 39/49，逆 ALiBi 0/45。固定 M7 仅 1/0，Wide 和 Back 分别出现 287 和 349 个无效输出，每侧 512 次调用。 | 中性请求的概率差会受饱和影响，但固定扣除没有解决任务。保留输出有效性检查。 |
| [Feedback Dynamics 与优化版](https://github.com/asdf12221/agents/tree/8ed7a0ceb6e5dee77dba5160c927b33cdd816b21/results/feedback_dynamics_opt) | 4B 在 Wide、Back 各 128 对上，共同偏向累计增益为 0.873、1.592。在 512 个请求上，原始 Attention 与现有分差方向相反占 93.9%。优化报告中的迁移试验每布局 64 对，Flow 门控和始终阻尼均无救回。 | 可以定位反馈现象，尚不足以把增益跨 1 称作普遍相变。没有把全局阻尼引入基线。 |
| [配对模块检查](https://github.com/asdf12221/agents/tree/299b09b9b90cbb68a5050ea24f2f1d490750a966/results/paired_module_check) | 4B Back 零跳 32 任务、128 对。原始双对 12，`shared_M` 为 65，反向为 6，随机为 12。清零 Attention 为 0 并出现 81 个无效调用。 | 局部对比比关闭整类模块更有辨别力。成对差分实验使用额外信息。 |
| [多来源事件修复](https://github.com/asdf12221/agents/tree/d149b96cf97f1c9560d9c84ba0d6822c8c53d5a1/results/event_rescue) | 4B chain 的 256 次中，184 次选了竞争值。以被复制来源为标记，最近记录命中 160，写入范数 144，联合指标 126。相应干预救回为 4、3、2。1.7B 在多组中大量输出归为 other。 | 找到被复制的历史仍不代表削弱它能修复。需要报告触发、误伤及无效输出。 |
| [全局阻尼](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/attn_mlp_rebalance/REPORT_REBALANCE.md) 与 [层段扫描](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/explore_attn_mlp_3points/REPORT_3POINTS.md) | 4B 的 CP 探针 200 条，L20 干净与翻转组余弦为 −0.233、−0.241。另批 CP 150 条，4B 原生 72.67%，从一半层深开始的 `late_ge_50` 为 58.00%。 | 负余弦也存在于干净输入。固定层段处理整类写入有破坏风险。 |
| [局部片段和熵门控](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/attn_mlp_method_dev/REPORT_CAUSAL_PURIFY.md) | 对比整段硬遮罩、局部归因和异常子段处理。4B 的 CP wrong 子集 81 条，原生 74.07%，硬遮罩 76.54%，`subspan_hybrid` 83.95%。 | 混合回执中也有必要字段。该子组提供局部处理的动机，当前 Dual-HR 实际仍按整轮衰减。 |

<a id="localization"></a>
## 二　如何从检测一条异常消息，走到可修复的交互轮

### 2.1　早期检测、角色与阶段

- [旧 HistoFlow 与 PVM](https://github.com/asdf12221/agents/blob/6ae08066d433cdd401462eb3be4745f55b15b429/README.md) 和 [M 系列分模型记录](https://github.com/asdf12221/agents/tree/6ae08066d433cdd401462eb3be4745f55b15b429/results/story)比较随机、最近、统计距离、重构、密度和序列模型。在旧 OOD-600 的五模型宏平均中 V0、V6、V8、V10 的 Hit@1 依次为 72.73%、81.00%、77.93%、85.63%。同页另有 8B 的 LU05 行为 81.50% → 83.67%。特征、版本与计分单元不同，不能把旧定位率和当前修复率串成一次实验。
- [角色假设](https://github.com/asdf12221/agents/blob/cb09692f80e444a7e35870d996f8be18a7c794b5/docs/HISTOFLOW_ROLE.md) 与 [R、T、CF、I 先导](https://github.com/asdf12221/agents/tree/8ed7a0ceb6e5dee77dba5160c927b33cdd816b21/results/histoflow_role)分别检查角色匹配、跨阶段转移、条件对照和局部敏感性。4B Back 的 64 族、256 对、512 次调用中，221 次竞争误选、291 次正确。在 `vel_mid` 下，已知角色的危险识别 AUROC 依次为 0.909、0.921、0.861、0.616。去掉角色的单请求指标为 0.514、0.550、0.794、0.498。两类任务可用信息不同。基线不要求事先提供哪个来源正确。
- [HistoFlow-T](https://github.com/asdf12221/agents/tree/af55143717ee1a1c51820b1de2677518c9be8210/results/histoflow_t)把历史、请求、工具、字段、取值连成四段，比较阶段转移异常与局部响应。4B 的 action 2,560 次有 563 个竞争错误，但 four 512 次和 snapshot 384 次均全对。能测到编辑位置时也可能没有可供诊断的行为失败。正文不可将这些结果写成跨数据集错误检测成功。
- [Slim v1–v4](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/histoflow_v4_slim_v4/REPORT_V4.md) 逐步比较单点、稳健标准化、轨迹评分和 EMA。4B CP 600 条的 Hit@1 依次为 69.17%、81.67%、85.17%、83.67%，v3 → v4 的 TPR@10 从 68.50% 到 70.17%。[安全迁移](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/histoflow_security_ipi/REPORT_IPI.md)加入 BFCL-IPI 良性干扰和 InjecAgent 跨工具条件。排名、报警和联合命中各有自己的分母。

### 2.2　四个定位假设与 H1-Link

[四种操作](https://github.com/asdf12221/agents/blob/2bca4ee2e0ae4453526d49e8054ba44953d3562e/experiments/histoflow_four/README.md)使用统一的三种子比较。[4B 指标](https://github.com/asdf12221/agents/blob/2bca4ee2e0ae4453526d49e8054ba44953d3562e/results/histoflow_four/Qwen3-4B/cp/scores/summary.json)为 CP 600 条、328 个来源上的 Hit@1 种子均值，测标记消息命中。

| 设想 | 怎样判断 | 结果以及限制 |
|---|---|---|
| H1 同伴参照 | 按角色、工具和内容找相似事件，将稳健同伴统计送入 Flow | 56.4%，静态分数 49.5%。提示历史内参照有用。 |
| H2 层间转移 | 用前层预测后层，加入清零前层的对照 | 44.8%，清零前层 43.1%。独立收益有限。 |
| H3 请求绑定 | 保持历史，替换请求内容比较特征变化 | 40.1%。中性替换同时改变请求自然度。 |
| H4 写入响应 | 在指定层扣掉目标直接写入的 25%，重算之后的变化 | 23.7%。必要证据也会产生很大响应。 |

[H1-Link](https://github.com/asdf12221/agents/blob/2bca4ee2e0ae4453526d49e8054ba44953d3562e/results/histoflow_h1/REPORT.md)进一步把调用和回执作为关联事件。395 条、218 族的开发后留出中，4B 首位从 55.53% 到 76.54%，1.7B 从 51.14% 到 80.25%。最长调用就有 302/395，约 76.46%。两模型相对该规则的配对区间都含零。旧数据此前已见，结论按探索处理。

[等长与真实生成](https://github.com/asdf12221/agents/blob/2bca4ee2e0ae4453526d49e8054ba44953d3562e/results/histoflow_h1_repair/REPORT.md)进一步去掉一部分长度、位置可预测成分，错配搭档并对照强制处理最长调用。1.7B 两批等长任务中，竞争记录的先后能改变干预方向。追加 CP 48 组，原始正确 22，残差方法报警后正确 24，最长调用强制策略正确 27。由此保留配对结构，明确要单列长度和位置对照。

### 2.3　原生格式、跨域与训练分布

[AgentTraj R1–R6](https://github.com/asdf12221/agents/blob/4a72ecfabd5ed54c7a5d9a332af2371bf0d4cca7/results/agentflow_traj/REPORT_AGENTTRAJ_MVT.md)把模型原生模板和消息边界纳入提取，发现两个旧特征相减可以直接恢复相对长度对数。改为 10 维，比较 Flow、跨层 Student-t、集合参照和融合。4B 的 R4 Flow 在 4 个同域格的平均 Hit@1 为 74.2%，12 个一对一跨域格降为 53.3%。R6 的 k1 NLL 在相应两列为 74.7% 和 58.7%。这说明迁移损失值得单独测，不能把检测器直接换成另一版后沿用旧闭环数据。

[训练池 E0–E6](https://github.com/asdf12221/agents/blob/b93a4cdb827a8b4ad56aead3e9e79c347e311b6a/experiments/e56/README.md)和[修复跟进](https://github.com/asdf12221/agents/blob/b93a4cdb827a8b4ad56aead3e9e79c347e311b6a/experiments/e56_followup/README.md)改变干净拟合历史，控制校准与修复器。下面摘录已有本地复核 `E56-pilot-review.md`、`E56-followup-review-73f9471.md`。仓库分支公开的是协议与实现，服务器运行摘要尚未随这两套代码归档。下列计数按历史复核记录引用，数值独立复现待补。

| 1.7B pilot 拟合来源 | 首位 /95 | Strict 污染正确 /96 | 诱发救回 /16 | Fork 污染正确 /96 |
|---|---:|---:|---:|---:|
| E0，191 条 CP 干净历史 | 65 | 71 | 8 | 73 |
| E3，随机 5,000 条 Nemotron | 17 | 69 | 5 | 68 |
| E3plus，再加 1,000 条 Nemotron | 19 | 66 | 3 | 66 |
| E3repeat，5,000 条带重复调用标签 | 13 | 68 | 5 | 66 |
| E5，E3 加 1,000 条自建 APIGen | 55 | 66 | 4 | 67 |
| E6，按行为重采样 5,000 条 | 14 | 65 | 2 | 66 |

六组共用 41 条 CP 校准历史，原生污染正确 64/96。扩量和分布同时变化，不能只用训练条数解释结果。追加实验中，E5 Depth 在 Fresh 的 Strict 正确 90/136，E0 融合 84/136，最长调用 88/136。Check 上分别 64、67、68 /96。Fresh 的 E5 Depth 比 E0 多对 6 个，4 个来自减少误伤，诱发救回只净增 1 个。E0 Flow 在两批为 87/136、65/96。跟进批次代码为 `73f9471`，`b93a4cd` 修复了无回执历史的读取问题。修复前的结果不能充当续跑结果。

E6 比较插入回执与原有回执的异常分，按任务来源等权。Fresh 127 个来源、355 对回执，Check 90 个来源、278 对。E0 胜率为 83.6% 和 81.2%，E6 为 27.3% 和 39.2%。冻结网络只换中心及尺度后 E6 为 30.6% 和 41.0%。预处理能改变排序，单换预处理无法消除反转。训练来源和模型学习到的排序都需要单独核对。

<a id="versions"></a>
## 三　从 D5 到 ThermoLoop，为什么要分开试探和执行

| 阶段与来源 | 设置、观察和反例 | 留下的决定 |
|---|---|---|
| [D3 + D5](https://github.com/asdf12221/agents/blob/186189193aee66ad0129628a5a95bb9bf861d243/README.md) | 监督定位加 Key 负向 RoPE 移位。旧 OOD-600 的 1.7B、4B、8B 污染正确分别为 62.83→71.50、77.83→83.67、81.50→84.33%。训练监督、任务抽样和评价口径与当前 328 族不同。 | 历史影响可干预。该版保留为历史强对照，当前没有证明相同资源下已经超过它。 |
| [相位与 QK](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/cp_mech_probe/REPORT_CP_D5_MECH.md) · [重算与恢复](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/d5_gt/opt_v2/REPORT_D5_OPT_V2.md) | 4B 后段目标质量均值 4.38% → 2.82%。1.7B 恢复原 K 相对两阶段均保留老化，在两个 96 对批次分别低 8.33、9.38 pp。固定老化也让 4,366/36,864 个末位置头观测的目标质量上升。 | 测实测读取质量，避免把相位和读取强弱当成一一对应。 |
| [GT 干预](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/d5_gt/qwen3_1.7b_96/REPORT.md) · [算子 v2](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/d5_gt/opt_v2/REPORT_D5_OPT_V2.md) | 1.7B 首批 96 个任务，给真实区间。硬遮罩正确 71，原始 64，`mean_guard` 与 `exact_tau15_path` 各 75。后者救回 14/16 个诱发错误，污染侧同时改错 5。55 条超预算后缀中 path 相对 tail 多救回 2 个。 | 软衰减保留部分内容。GT 比较提供算子和预算的动机，不能当作在线定位结果。 |
| [原始 C8+D5 闭环](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_THERMOLOOP.md) | 三模型共 576 对。原始 P/C/B 为 342/358/306。单消息 C8 基础臂只救 3/52，GT 救 38/52。1.7B 首批 96 对中单消息 0/16，整轮备选处理 5/16。 | 检查定位单位、触发覆盖与执行时机。两种方案同时变更条件，不能归因到分组一项。 |
| [ThermoLoop v1–v2](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_THERMOLOOP.md) | 试探性衰减后，1.7B、4B、Llama 原生诱发失败的目标组分别 16、6、4 条，早期探针记录的平均熵变化为 −0.178、−0.119、−0.512。v2 Strict 在 576 对中救回 19/52，也有 8 个污染误伤、4 个干净误伤。 | 进入决策分歧处看熵。初期峰值探针和最终首分歧位置要区分。 |
| [v3：整轮、搭档与完整草稿](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_THERMOLOOP_V3_V4.md) | 同一批追查的 6 个完整命中却漏判的例子，分歧都在生成位置 68–77。984 对上移除 64 Token 截断，`flow_first` 诱发救回 24 → 33。 | 审计覆盖整条可用草稿，比较第一个有效分歧，避免拿已偏离的强制前缀替代自然生成。 |
| [v4：翻转限制与候选回退](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_THERMOLOOP_V3_V4.md) | 单轮历史缺参考，有的干净误伤仅在按头均值探针翻转 1 个位置，逐头上限探针却翻转 9 个。此批 984 对中 `fm_linked_v4_inert_veto_adapt` 同域 P/C/B 为 615/613/556。C8 双路径版本 IR 48/90。 | 少于两轮保留原稿，多处翻转谨慎处理，只有首名影响很弱时才考虑次名。 |
| [v4.5：同轮屏蔽、NC、Q2、SG](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_THERMOLOOP_V45_DUAL.md) | 同轮屏蔽让 NLL 的参照与 Flow 对齐。第二探针与主探针在同一位置冲突时不走备用接受，第二名需要排名资格，最终检查结构。这次独立运行的 v2m+Dual 同域 621/610/567，IR 42/85。 | 保留为 v5 同批重跑的对照。该历史计数不同于 v5 汇总里的同名方法。 |
| [v5：分开判断和执行](ABLATIONS.md) | 18 格定位、22 种开发组合、五个生成队列。Dual-HR 保留备用判断，最终均用逐头比例衰减；Clean 去掉备用判断。新批 984 对上两者分别恢复 38/83、36/83，CH 同为 5。 | 固定 Dual-HR 为后续参照。Clean 的简化有价值，保留并行对比。 |

**不要画跨版本原始准确率单调上升的曲线。** 相同 984 对的历轮 Vanilla 也会变。v4 为 580/613/523、诱发 90，v4.5 为 583/613/528、诱发 85，v5 为 585/609/526、诱发 83。三轮可能共享任务，却没有完全相同的生成结果和训练缓存。可信的版本差来自同批重放。

## 四　另一个值得保留的对照和未决问题

[历史继承与局部 MLP 响应](https://github.com/asdf12221/agents/blob/84f70fa9f335ee452022b9f9ca8ce486e1bdd492/results/implicit_history/REPORT_IMPLICIT_HISTORY.md)在草稿的工具、字段与参数位置测写入。三个模型合计 916 个有覆盖的任务与模型组合，`static` 首位命中 712，旧 C8 为 617，按父阶段条件化的 `inherit` 为 623，`amplify` 为 268。限定为 44 个显式参数回声时，`static` 的来源命中为 36，来源与阶段同时命中 13，实际修复 26。4B 干净误伤 15/328，旧 C8 为 8/328。该分支有 86 个诱发失败，使用独立的重排和修复条件，未与当前 Dual-HR 做同批替换。保留为定位强对照。

**现阶段可以写的发现。** 一方面，历史调用与回执在一起建模有价值，但异常排名还受到长度、词汇与训练域影响。另一方面，找到标记历史后，实际改写和成功恢复之间仍有差距。当前最清楚的负例是[多轮注入](../results/dual_hr/README.md#multi)和[外部调用](../results/dual_hr/README.md)。仅靠末端方向相反、GT 救回或一次跨布局增益，均不足以说明污染由单个模块产生。
