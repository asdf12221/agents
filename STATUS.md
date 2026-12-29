# 研究进度

**最新进展 — 全链路去 Trick 与去冗余化简 `ThermoLoop v6 Pure` 完成五模型 2,155 对（4,310 视图）+ 30 单元 Stage ① 完整四级因子验证（2026-12-29）**　系统清查并移除 `v5 Clean` 中全部疑似拟合数据集的魔法常数与冗余操作（新增 [run_thermoloop_v6_pure.py](experiments/c8_d5/run_thermoloop_v6_pure.py)、[bench_stage1_detrick.py](experiments/c8_d5/bench_stage1_detrick.py)，详见 [去 Trick 与去冗余化简报告](results/c8_d5/REPORT_V6_PURE_DETRICK.md)）。核心实证结论：（1）**永久删除 `early 512` 后缀 KV 重算与废弃 RoPE 旋转**（`replay0`，修复提速约 3×）：在全 5 模型 1,640 对 CP 上将跨域 `OUT` 反升 `+0.34pp` 至 **`+1.59pp [+0.98,+2.20]`**，`IN` 达 `+1.52pp` 且 5/5 模型在全量与 680 盲测 `fresh` 上全正；（2）**永久删除 Stage ① 遗留常系数 `weight=0.35 / 0.20*ref_corr / 0.35*aux`**：30 单元定位基准中 `v2m_role_pure_k2` 登顶 `75.66%`（5 模型 `CP-OUT +2.03pp` 至 `33.20%`），单模型 `fm_role_clean` 登顶 15 单元 LODO-OUT `71.74%`；（3）**删除 `cap05<5` 第二算子与第二遍前向、`Q2` 三条魔法条件与三算子混用，统一为单一逐头算子 `exact_tau15_head` + 单遍零超参 KL 加权热力学积分律（$\sum_t D_{\mathrm{KL}}(t)\,\Delta H(t) \le 0$）+ 纯因果优先 Top-2（`k2_pure`）**：全 5 模型 1,640 对达 **`IN +1.59~+1.62pp`（`IR 53→65/170` 升 23%）/ `OUT +1.40~+1.59pp`**（无 `SchemaGuard` 纯机制亦强显著 `+1.19 / +1.28pp`），在 8B 全量 656 对创下 **`IN +2.59pp [+1.45,+3.73]` / `OUT +3.58pp [+2.36,+4.88]`**（盲测 `fresh 272` `fm_role` 达 **`+3.49~+3.68pp`**），外部 `BFCL 237 / IPI 278` 零退化；（4）**单变量因子拆解证实浅层保护是真实结构机理而非 Trick**：全层 `first=0` 在 8B 表现最强，但会伤 28 层浅模型 `Qwen3-1.7B`（恢复 `f15` 后盲测 `fresh IN` 立刻从 `+0.74` 回升至 `+2.94pp, CH=0`），由此形成兼顾跨规模稳健（`f15`）与 8B 零层截断极简（`f00`）的统一极简方法。

**里程碑 — 8B 双家族大模型跨规模验证与剪枝化简完成（`Qwen3-8B` + `Llama-3.1-8B-Instruct`，五模型总计 1,640 对 CP = 3,280 视图，2026-12-29）**　在严格无量化 `bf16` 下将定型主方法 `ThermoLoop v5 Clean`（`v2m_lex_v5_clean_sg`）扩展至 **`Qwen3-8B`（36 层）** 与 **`Llama-3.1-8B-Instruct`（32 层）**，完成 8B 全四库轨迹提取、12 单元 Stage ① LODO 定位基准、384 对 `pilot+check` 剪枝探索与 **272 对 100% 留出 `fresh` 盲测验证**（新增 [extract_cache_mp.py](experiments/c8_d5/extract_cache_mp.py)、[bench_8b_locator.py](experiments/c8_d5/bench_8b_locator.py)、[run_thermoloop_v5_scale.py](experiments/c8_d5/run_thermoloop_v5_scale.py)，详见 [8B 跨规模验证与剪枝报告](results/c8_d5/REPORT_8B_SCALING_V5.md)）。核心结论：（1）**五模型 1,640 对（含 680 对留出 `fresh`）跨规模主结果强力成立**：`v2m_lex_v5_clean_sg` 全量达 **`IN 57.56% (+1.59pp [+1.04, +2.16])`**（5/5 模型全正，干净侧净增 `959→962`）/ **`OUT 57.23% (+1.25pp [+0.70, +1.83])`**（干净侧净增 `959→969`），在 680 对留出 `fresh` 夺得 IN/OUT 双料第一（**`+1.54pp [+0.66, +2.50]` / `+1.54pp [+0.66, +2.50]`**，`CH` 降至 `4 / 3`）；（2）**8B 两极机制区**：`Qwen3-8B` 进入高基线抗污染区（仅 `19/328` 诱发错误，逐头修复 `gt_decode_hr` 将 Oracle 诱发修复翻倍 `8→15/19`，`fresh` 上 `v5_clean` 达 `+1.10 / +0.74pp` 反超 Oracle `+8` 条），而 `Llama-3.1-8B-Instruct` 出现五模型最严重污染坍塌（`66/328` 诱发错误），`v5_clean` 零伤害大涨 `IN +2.59pp / OUT +3.81pp`；（3）**8B 盲测证实两项极简剪枝并诚实证伪 `f33`**：**剪除 `early 512` 后缀 KV 重算（`replay0`，提速约 3×）** 在 272 对盲测 `fresh` 跨 3 种定位器 6/6 全胜，8B 全量 656 对跃至 **`IN +1.60pp [+0.76, +2.44]` / `OUT +2.67pp [+1.60, +3.81]`（8B 全 24 臂 OUT #1，`Llama-3.1-8B OUT` 飙至 `+5.79pp, PH=0, CH=0`）**；8B 极简 Stage ① `fm_role`（删 `DepthNLL` 与 `lex_overlap`）在 8B 全量达 `IN +1.75pp / OUT +2.13pp`（但跨 1.7B–8B 仍以 `v2m_lex` 最稳健）；深度带 `f33 (0.33L)` 在盲测 `fresh IN` 失效，事后观察 **`f25 (0.25L)`** 为 8B 甜蜜点（`fresh +2.39 / +3.31pp`，8B 4/4 全正）；同时在 1,640 对尺度再次坐实 `cap05<5`、`Q2` 与 `SchemaGuard` 均不可删。

**里程碑 — 逐模块消融、剪枝与“严审精修”升级 `ThermoLoop v5 Clean` 全量验证完成（2026-12-28）**　围绕 `HistoFlow C8-linked v2m + ThermoLoop Dual + SchemaGuard` 完成三模块逐一消融与去冗余化简（Module ① 18 单元定位消融、Module ②③ 严格在 576 对 `pilot+check` 上完成 22 臂剪枝消融、最终全量 **984 对 CP 含 408 对 100% 留出 `fresh` + 外部 BFCL 237 / IPI 278** 端到端验证；新增 [turn_rank_v3.py](experiments/c8_d5/turn_rank_v3.py)、[run_thermoloop_v5_clean.py](experiments/c8_d5/run_thermoloop_v5_clean.py)，详见[逐模块消融与化简报告](results/c8_d5/REPORT_MODULE_ABLATION_V5.md)）。核心结论：（1）**剪除 Dual 分支、`NC` 规则及双修复算子路由切换**，升级为**非对称“严审精修”**（保守 head-mean `exact_tau15` 审计 → **单一逐头精准修复 `exact_tau15_head`** + `early 512` + `SchemaGuard`），结构更简且在 **408 对严格留出 `fresh`** 上双双跨入统计显著（`IN: +1.47pp [+0.37, +2.70]`, `OUT: +1.35pp [+0.12, +2.70]`，`CH` 减半 `4→2`），全量 984 对达 **`IN +1.73pp [+1.02, +2.49]` / `OUT +0.86pp [+0.15, +1.58]`**（干净侧首次净增 `609→610/612`，6/6 模型×域全正）；保留单行 `Dual NC` 的 `v5 Dual-HR` 进一步创 984 对新高 **`IN 62.45% (+1.78pp)` / `OUT 61.59% (+0.91pp [+0.20, +1.63])`**；（2）证实 `cap05<5` 级联否决、`inert_rank2 (Q2)`、`TurnMaskedNLL` 与 `SchemaGuard` 均不可删；（3）诚实揭示纯定位与端到端差异：删去 `lex_overlap`（`v2m_role`）虽升 `CP/out Hit@1 (+5.42pp)`，但端到端保留 `lex_overlap`（`v2m_lex`）在 `IN`/`OUT`/`fresh` 上全面胜出。

**里程碑 — 论文主方法 `HistoFlow C8-linked v2 + ThermoLoop v4.5 Dual` 全量优化验证完成（2026-12-28）**　围绕论文主方法 `c8_linked_v4_dual_inert_veto_early`，完成三模型 121 条逐 token 显微探针、Stage ① 18 单元定位基准及 **984 对 CP（3 模型 × `pilot/check/fresh`，`in` + `out` LODO）+ 外部 `BFCL 237 / IPI 278` 共 1,499 对（2,998 视图）** 全量验证（新增 [turn_rank_v2.py](experiments/c8_d5/turn_rank_v2.py)、[run_thermoloop_v45_dual.py](experiments/c8_d5/run_thermoloop_v45_dual.py)，详见[完整优化报告](results/c8_d5/REPORT_THERMOLOOP_V45_DUAL.md)）。四项零超参机制升级（Stage ① 对称整轮屏蔽/搭档条件化 `Depth-NLL`、Stage ② 同分叉 Dual 非矛盾律 `NC` 与中位数资格惰性回退 `Q2`、Stage ③ 单调零神谕工具 Schema 保护 `SG`）实现跨全量指标 Pareto 占优：984 对同域达 **`62.55% (+1.78pp [+1.02, +2.54])`**（污染伤害 `22 → 8` 降 64%、干净伤害 `9 → 6` 降 33%，`Llama-3.2` 从 `-1.83pp` 逆转至 `+0.30pp`），零样本跨域 LODO 首次实现统计显著正区间 **`61.64% (+0.86pp [+0.20, +1.58])`**（`CH: 10 → 4` 降 60%，纯机制无 `SG` 亦达 `+0.76pp [+0.05, +1.47]`），全部 6/6 模型×域组合均为正收益。

**当前分支 `exp/thermoloop-v3`**　[协议](experiments/c8_d5/THERMOLOOP_V3.md)和[入口](experiments/c8_d5/run_thermoloop_v3.py)已通过全部 11 项单元测试，并**完成全部 11/11 官方实测（3 模型 × `pilot/check/fresh` 共 984 对 + `1.7B` BFCL 237 / IPI 278）以及深度失败显微解剖与融合版 `ThermoLoop v4` 全量 984 对验证，详见[完整报告](results/c8_d5/REPORT_THERMOLOOP_V3_V4.md)**。核心结果：`fm_linked` 在零样本 LODO 定位大胜（`4B CP +20.5pp` 达 `38.0%`、`IPI out 97.8%`、`BFCL out 89.5%`）；v3 最佳臂 `flow_first` 在 984 对达 `61.69% (+1.02pp)`；融合 4 条无超参机制律（全视界同策 `dH_ft<=0`、`n_turns>=2`、`cap05<5` 级联否决、惰性 Top-1 单轮回退与 `adapt`）的 **`ThermoLoop v4` (`fm_linked_v4_inert_veto_adapt/early`)** 在 984 对达 **`62.40% (+1.78pp, P=615 反超 Oracle 610, CH=5–6/984)`**，在 408 对全新未见 `fresh` 达 **`+2.21pp (R/H=19/3, CH=2)`**，并将零样本 LODO 提升至 **`+0.46 ~ +0.71pp`**（`fresh out +1.23pp, CH=1`）。

**旧版结果**　[六份 v2 汇总](results/c8_d5/thermoloop_v2)复用 192 个任务共 576 对。同域 Strict 比 Vanilla 综合提高 1.39 个百分点，恢复 19/52 次新增错误。第二批整体和整轮修复的综合正确数相同。原[探索报告](results/c8_d5/REPORT_THERMOLOOP.md)提出熵方向假设，个例会逆转，跨域增益尚不稳定。两批均已参与探索。

**分支 `exp/d5-gt-repair`**　用户单独研究定位器，本分支仅使用完整 GT 注入区间。检验逐头限制污染段读取量与相同预算下选择后缀重算位置。[输入审计](results/d5_gt/README.md)已通过 600/600 条。首批固定 96 个基础任务，重算位置主比较有 55 条超预算历史。[实验协议](experiments/d5_gt/README.md)已固定，实测待汇总。以下保留父分支和原主线记录。

**分支 `exp/d5-replay-qk`**　沿用 [D5 初始探针](results/cp_mech_probe/REPORT_CP_D5_MECH.md) 和冻结的 D3，检验重算后恢复原始 Key 能否保留收益，以及按事件选老化幅度能否优于固定幅度。[实验协议与命令](experiments/d5_replay/README.md) 已就绪，真实模型结果待跑。以下保留原主线进度。

**当前阶段为核对先导结果。** 已收到 [Qwen3 三个规模的报告](results/README.md)。Study 1–3 共用 24 个基础任务，来源移植仅有 8B。尚未完成独立的正式验证。

**当前要裁决的问题**　改问另一来源时，分数可以跟着请求移动，实际调用却可能不变。误选时，模型是否已算出正确来源？若已算出，它能否用这部分信息改变调用？

## 已有证据和边界

[跨设置复核](results/FINDINGS.md)保留一条评测结论。需对同一模型和请求比较原始与受干扰输入，才能区分新增错误和原有错误。定位命中率不能替代这项比较。

[旧实验](results/source_study/)与[本轮先导](results/README.md)在三个 Qwen3 规模上都观察到分数向请求移动而选择不变，且来源绑定分差从零跳到三跳下降。两批任务设计相近，以下解释均限于先导。

## 四项研究

| 研究 | 已观察到 | 还不能推出 |
|---|---|---|
| 1 · 竞争形成 | 三跳中把一致记录改为冲突，1.7B、4B、8B 各有 42、46、50 / 96 次从正确转选竞争值，逆向均为零 | 三跳必然放大冲突损失，或模型在一致时已经辨认出来源 |
| 2 · 信息使用 | 8B 三跳明确提示正确来源后，正确调用由 98 增至 162 / 192。请求末 L18 的来源移植主对比区间跨零 | 模型已在该层算对来源，只是没有使用 |
| 3 · 位置与写入 | 三个规模的相位对齐都让候选分差偏向较早来源，相对无关位置对齐均未观察到准确率净提升 | 位置偏好足以解释错误，或相位对齐能修复来源选择 |
| 4 · 迁移 | 已上传的三来源和五来源设置中，严格输出均未匹配候选。存在首段代码正确的输出 | 可以据严格零分判断来源选择能力，或已有跨任务机制证据 |

## 下一步

1. 优先核查 Study 4 的逐条输出、停止位置与判分。保留严格指标和原始结果。若更改协议，另开批次。
2. 补齐本轮运行清单、逐条件配对与权重版本，复核重接读出与移植对照。现有报告的复算范围见[证据索引](results/README.md)。
3. 正式验证前用任务级方差和事先确定的最小效应核定样本量。主设置拟采用 Qwen3-8B、native、gap 6，主对比和多重比较按[协议](experiments/histoflow_h123/SOURCE_CONTROL_RUN.md)执行。
