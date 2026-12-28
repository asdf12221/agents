# 历史实验与分支索引

[按实验问题阅读](EXPERIMENTS.md) · [当前基线](../baseline.json) · [复核范围](../results/dual_hr/README.md)

本次整理时的 39 个远程分支。提交号指向当时的文件或目录，便于回溯已发表在仓库的记录。`main` 一行指本次整理前的主线。不同分支会复用相同任务、结果和祖先提交。协议或源码只说明做法，不能据此宣布运行完成。


## 早期基线和比较设计

| 远程分支 | 固定版本 | 此处能查到什么 |
|---|---|---|
| `main` | [d3e320b](https://github.com/asdf12221/agents/blob/d3e320b8ef92edd2270a4ffbeabad6b279745f4d/results/README.md) | 整理前的论文基线。保留四项来源控制先导和跨模型配对分析。 |
| `exp/runtime-steering` | [1861891](https://github.com/asdf12221/agents/blob/186189193aee66ad0129628a5a95bb9bf861d243/README.md) | D3 定位、D5 虚拟老化、生成和迁移。早期调用对照。 |
| `codex/histoflow-m1-m10` | [6ae0806](https://github.com/asdf12221/agents/blob/6ae08066d433cdd401462eb3be4745f55b15b429/experiments/histoflow_story/LEDGER.md) | M1–M10 研究设计、五模型故事线。各项进度按实际结果文件更新理解。 |
| `codex/histoflow-h123-transfer` | [ba9af4b](https://github.com/asdf12221/agents/tree/ba9af4b64dc06a2305df33ee318419a392cc2124/results/source_control) | 主研究的多模型先导与迁移测量。 |

## 请求控制与内部计算

| 远程分支 | 固定版本 | 此处能查到什么 |
|---|---|---|
| `codex/exp-cue-control` | [e224bed](https://github.com/asdf12221/agents/blob/e224bed0d954d8d5ac2f3ec23f6e18d9d76ef884/explorations/CUE.md) | 固定历史，交换提示，量化跟随与误导。 |
| `codex/exp-layout-control` | [01635d1](https://github.com/asdf12221/agents/blob/01635d1720efc61c52c311fcd29bb78864a82039/explorations/LAYOUT.md) | 移除提示，比较请求、来源次序和历史布局。 |
| `codex/exp-phase-swap` | [aa56e06](https://github.com/asdf12221/agents/blob/aa56e06056a67846d7fb82b2a0d0b13c225534b6/explorations/PHASE.md) | 保持内容和 Value 不变，交换 Key 相位。 |
| `codex/evidence-explorations` | [0425b65](https://github.com/asdf12221/agents/tree/0425b652c9d08aacdda36d98b257d5a8f96ca51e/results/explorations) | 三组探索的模型输出和对照。 |
| `codex/request-control-dynamics` | [fe93f54](https://github.com/asdf12221/agents/tree/fe93f54b3f3796c250e4d2e9f10ac3f238768be7/results/dynamics) | 哪一层能读出答案，换请求时选择如何演变。 |
| `codex/request-control-mechanisms` | [ca09a29](https://github.com/asdf12221/agents/tree/ca09a29756b997f9de07211639cc1161c1ac78c2/results/mechanisms) | 区分读取、传递和输出阶段，核对跨架构接口。 |
| `codex/control-retention-reversal` | [8e8f1b0](https://github.com/asdf12221/agents/tree/8e8f1b0c9240f01fa98d104f1dda6735da835d99/results/retention) | 区分丧失、保持和恢复，完整消减与反向增强。 |
| `codex/recovery-pathways` | [0642a87](https://github.com/asdf12221/agents/tree/0642a873c9325e6baa538a9c70a52039dbda7f6f/results/recovery) | 局部替换和回放，检验恢复所依赖的部件。 |
| `codex/recovery-write-directions` | [0203346](https://github.com/asdf12221/agents/tree/0203346e00c9df60e16b80c82a47142b573c2117/results/writepaths) | 共享方向、对照子空间和逐部件回放。 |
| `codex/natural-competition` | [5f6d7f1](https://github.com/asdf12221/agents/tree/5f6d7f1528cf1c68da4c2161c4796da33ce15917/competition) | 自然前向中 Attention 与 MLP 写入的操作定义。 |
| `codex/head-permutation` | [8e515d7](https://github.com/asdf12221/agents/tree/8e515d712c8ef3d74ebbe75e9dbde5273dc9ccbc/results/headshift) | 移头可改变选择，另查剂量、顺序与接口。 |
| `codex/bias-amplification` | [f3d08d9](https://github.com/asdf12221/agents/tree/f3d08d99bcce713c340eb2bedc9eaec6cc7e41bb/controlprobe) | 人工加偏、布局拆分与去候选轴对照。 |
| `codex/head-boundaries` | [ae38cd8](https://github.com/asdf12221/agents/tree/ae38cd8f212783b443e71861d929e125e4aca8fe/results/boundaries) | 移头的组内与跨组、统一文本与原生生成对照。 |
| `codex/layout-reversibility` | [a5fc7c8](https://github.com/asdf12221/agents/tree/a5fc7c80237fbff5f796ba3adec3a705e6d193ca/results/layoutpath) | 后缀与直接读取交换、控制恢复的层段窗口。 |
| `codex/agent-control-feasibility` | [0cdf6e8](https://github.com/asdf12221/agents/blob/0cdf6e868a807cbaccc3a418405c09b8d15f7865/results/SOURCE_CONTROL_FINDINGS.md) | F1–F15 的完整操作、公式、反例、数据路径和重算方法。 |

## 从机制试探到候选方法

| 远程分支 | 固定版本 | 此处能查到什么 |
|---|---|---|
| `exp/mechanism-methods` | [26ecc7b](https://github.com/asdf12221/agents/tree/26ecc7b5b82bb994c13a669b961c9086c1b7fefc/results/action_methods) | 对抗流、Flow 门控、并行 RoPE、桥接、MLP 阻尼和中性请求去偏。 |
| `exp/action-methods-v2-small-models` | [056548d](https://github.com/asdf12221/agents/tree/056548d3dc60bf8ee6f33c11bf7b4eec0e4a0755/results/action_methods_v2) | 位置变换、增益、固定去偏和控制器的两种布局对照。 |
| `docs/histoflow-role` | [cb09692](https://github.com/asdf12221/agents/blob/cb09692f80e444a7e35870d996f8be18a7c794b5/docs/HISTOFLOW_ROLE.md) | 区分事件像在被使用、影响持续和实际有害三个概念，属于设计记录。 |
| `exp/histoflow-role-small-models` | [8f74ff8](https://github.com/asdf12221/agents/tree/8f74ff8eff781b91c934f6f1b7ee8406eec911a7/results/histoflow_role) | 角色已知、角色不可见、反事实与局部响应。 |
| `exp/histoflow-t-dynamics` | [af55143](https://github.com/asdf12221/agents/tree/af55143717ee1a1c51820b1de2677518c9be8210/results/histoflow_t) | 逐阶段转移与局部敏感性，在 action、four、snapshot 检查覆盖。 |
| `exp/feedback-dynamics` | [8ed7a0c](https://github.com/asdf12221/agents/tree/8ed7a0ceb6e5dee77dba5160c927b33cdd816b21/results/feedback_dynamics_opt) | 方向、增益、头与迁移的优化试验，同提交另有 feedback_dynamics。 |
| `exp/paired-module-checks` | [299b09b](https://github.com/asdf12221/agents/tree/299b09b9b90cbb68a5050ea24f2f1d490750a966/results/paired_module_check) | 配对模块编辑，对比清零、共享差分、随机和输出层对照。 |
| `exp/multisource-event-rescue` | [d149b96](https://github.com/asdf12221/agents/tree/d149b96cf97f1c9560d9c84ba0d6822c8c53d5a1/results/event_rescue) | 多来源复制、变值跟踪、随机参照和实际救回。 |
| `exp/causal-purify` | [d302948](https://github.com/asdf12221/agents/blob/d302948d43a8d7a25805ba08a5613bb4d2648594/results/attn_mlp_method_dev/REPORT_CAUSAL_PURIFY.md) | 从模块阻尼转向事件片段和反事实判断。 |

## 定位、历史修复与对照

| 远程分支 | 固定版本 | 此处能查到什么 |
|---|---|---|
| `exp/histoflow-v4-slim` | [d302948](https://github.com/asdf12221/agents/blob/d302948d43a8d7a25805ba08a5613bb4d2648594/results/histoflow_v4_slim_v4/REPORT_V4.md) | Slim 迭代、模块消融与跨域。与 causal-purify 指向同一提交。 |
| `exp/histoflow-four-hypotheses` | [e24455c](https://github.com/asdf12221/agents/tree/e24455c87f57fbc2d7e200e6bd29451f1bed400b/results/histoflow_four) | 同伴、转移、绑定、响应四种可疑程度的对照。 |
| `exp/histoflow-h1-repair` | [2bca4ee](https://github.com/asdf12221/agents/blob/2bca4ee2e0ae4453526d49e8054ba44953d3562e/results/histoflow_h1_repair/REPORT.md) | H1-Link、长度残差、错配与完整调用修复。 |
| `exp/agenttraj-mvt` | [4a72ecf](https://github.com/asdf12221/agents/blob/4a72ecfabd5ed54c7a5d9a332af2371bf0d4cca7/results/agentflow_traj/REPORT_AGENTTRAJ_MVT.md) | 原生轨迹提取、长度检查、分布和跨域定位。 |
| `exp/d5-replay-qk` | [22b9f48](https://github.com/asdf12221/agents/blob/22b9f4843e41faa49b0d189982d9c8ef5f7852cb/experiments/d5_replay/README.md) | 恢复 Key、固定和自适应移位的重算协议。 |
| `exp/d5-gt-repair` | [f91f9e5](https://github.com/asdf12221/agents/blob/f91f9e50d77a9bcebbdd5d28531e97a9e194da33/results/d5_gt/opt_v2/REPORT_D5_OPT_V2.md) | 已知区间干预，分开比较质量、形状、位置及回放预算。 |
| `exp/histoflow-c8-d5-loop` | [5095796](https://github.com/asdf12221/agents/blob/5095796430cd04e58b6478167b8d47d986c9e9c5/results/c8_d5/REPORT_THERMOLOOP.md) | 旧闭环、熵探针、v1/v2 触发条件与误伤。 |
| `exp/histoflow-inheritance-mlp` | [84f70fa](https://github.com/asdf12221/agents/blob/84f70fa9f335ee452022b9f9ca8ce486e1bdd492/results/implicit_history/REPORT_IMPLICIT_HISTORY.md) | 草稿位置的直接写入、阶段继承和 MLP 响应。 |
| `exp/histoflow-e5-e6` | [c259a1f](https://github.com/asdf12221/agents/blob/c259a1f1becce8f7ba87ff74886a0934aa95ecb6/experiments/e56/README.md) | 拟合历史规模、独立校准及训练来源变化，代码与协议。 |
| `exp/histoflow-repair-transfer-17b` | [b93a4cd](https://github.com/asdf12221/agents/blob/b93a4cdb827a8b4ad56aead3e9e79c347e311b6a/experiments/e56_followup/README.md) | E5 Depth、E0 Flow、E6 排序诊断与无回执历史处理。 |
| `exp/thermoloop-v3` | [e535a06](https://github.com/asdf12221/agents/blob/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5/REPORT_MODULE_ABLATION_V5.md) | v3 到 v5 的运行分支。当前固定代码与五队列数据的来源。 |

## 更早的实验从哪里查

- [旧入口的历史实验区](https://github.com/asdf12221/agents/blob/6ae08066d433cdd401462eb3be4745f55b15b429/README.md#历史实验)保留 V7–V13 的代码及结果链接，覆盖 D3、五模型评测、V10 外部对齐、V11 干净视图和 Paged-KV、V12 并发与 LongMemEval、V13 相位与注意力接口。它们分别回答定位、行为、资源开销和相位机制问题。吞吐或长记忆结果不能并入本轮工具调用正确率。
- [M 系列原计划](https://github.com/asdf12221/agents/blob/6ae08066d433cdd401462eb3be4745f55b15b429/experiments/histoflow_story/STORY.md)和[五模型记录](https://github.com/asdf12221/agents/tree/6ae08066d433cdd401462eb3be4745f55b15b429/results/story)同时保留。M1 测等长诱错，M2 匹配角色与位置后测内部差异，M3 处理改写和条件，M4 检验双分数交互，M5 比较定位基线。M6 比较位移方向与偏置，M7 检查报警门槛，M8 检查经过中间消息后能否恢复使用信息，M9 验证完整调用的净收益，M10 预留独立评测。早期登记簿中待跑条目与后来上传的报告分开看。例如 [4B 的 M9 配对文件](https://github.com/asdf12221/agents/blob/6ae08066d433cdd401462eb3be4745f55b15b429/results/story/qwen4b/fixed_paired.json) 已存在，不能据此认定 M10 也已完成。
- [整理前快照](https://github.com/asdf12221/agents/tree/76c16518cb921c5367dd85eae68c175e337676cb)保留更早版本。[跨设置复核](../results/FINDINGS.md)解释何时能把错误计为新增，旧检测分数和早期 benchmark 捷径只进入历史审计。
- [运行分支的全部结果目录](https://github.com/asdf12221/agents/tree/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6/results/c8_d5)包含最初闭环、v1/v2、v3 局部分析、v4/v4.5 以及 v5。主分支保留当前调用链和 v5 汇总，其他原始实验按表中提交读取。
