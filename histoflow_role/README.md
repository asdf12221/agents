# HistoFlow R / T / CF / I

后续独立实验见[五阶段 HistoFlow-T 与 MLP 局部放大](TRAJECTORY.md)。以下保留双来源 pilot 的原运行方式。

## 本轮协议

默认运行四条路线。共用自然生成结果、事件区间、任务切分与正常参考筛选。每个变体单独拟合、校准和测试。固定前缀重放得到内部量，行为标签来自未干预的自然生成。只在 code 值出现前测量。

|路线|主实验与对照|能回答的问题|
|---|---|---|
|R|以实际请求的请求末尾和 code 前写入为联合目标。每层包含注意力质量、长度校正、相对质量、写入强度和相对强度，每阶段附加训练集 SVD 方向。|竞争事件的实际写入是否更像应采用的事件？|
|T|主实验用请求末尾写入作为条件，预测 code 前写入。T_early_mid 和 T_mid_late 将 code 前探测层按深度分三组，用前一组的五项标量条件预测下一组。|哪些阶段转移偏离同角色的正常演化？分组只覆盖已探测层，最早一组从全网约三分之一处开始。|
|CF|保留中性请求与实际请求增量的联合流。CF_switch 以相反请求下同一个事件的写入为条件，预测当前写入。|改变请求后，原本应退出的来源是否仍保持使用特征？切换对照需要两侧前缀相同。|
|I|单事件、全部探测层同时施加 K 相位 ±4 或 V 缩放 1±0.05。分别在请求后缀处理和 code 前最后一个 token 处理时临时干预。|同一历史事件的局部敏感性是否偏离正常角色？只测固定前缀响应，不能据此断言自然中介或纠错成功。|

I 的两种扰动在两个阶段分别计算词表 logits 中心差分，减去词表均值后保留未干预 top-8 坐标和全词表 RMS，共 36 维。每个有效请求有 16 次扰动测量，后缀条件还要重放前缀。所有读出只使用该次基准选定的坐标。方向投影与标准化均只拟合训练子集。T、CF_switch 的条件向量在加噪及逆向积分时保持固定。

每个变体输出四个评分器 vel_mid、vel_data、cnf_nll 和 latent_norm。优先看各布局内 cnf_nll 的角色已知误选 AUROC，再看无角色双使用和配对持续占优。比较 CF_switch 时按事件表取其他方法的同一配对子集，另报 switch_excluded_calls 和 missing_boundary。CF_switch 的单侧分数也依赖另一请求。禁止跨不同维度直接比较原始密度，或用测试集挑选最佳层段作为确认性结论。

输出位于 `outputs/histoflow_role/<模型>/<阶段>-roleflow-R-T-CF-I[-posctrl]/`，总表为 summary.json，另按 R、T、T_early_mid、T_mid_late、CF、CF_switch、I 分目录保存汇总及事件表。旧版目录保留。仅 CF 的特征与旧版一致，对比需核对任务、参数和支持集。只跑部分方法可用 `METHODS="R T CF" bash run_histoflow_role_suite.sh pilot` 或 Python 参数 `--methods I`。

Implements the two-source code-field detection subset of the specification in `docs/HISTOFLOW_ROLE.md` (`cb09692`), defaulting strictly to small models first (`Qwen3-4B` & `Qwen3-1.7B`).

## Key Components
- `features.py`: Pre-generation stage-aligned GQA-safe direct attention writes $w_{i,l,k}$, dual-channel counterfactual vector $Z_i = [X_i(q_0), X_i(q) - X_i(q_0)]$, and decoupled global risk signals (`mlp_attn_log_ratios`, $J_{\text{null}}^{(T=3)}$).
- `flow_model.py`: Train-only SVD projector, shared without explicit position inputs conditional velocity field $v_\theta(Z_t, t, r, c)$, antithetic paired-noise residual (`MID_GRID` & `DATA_GRID`), reverse-ODE conditional CNF log-density (with exact/Hutchinson divergence), and family-disjoint empirical percentile calibrator `RoleCalibrator`.
- `eval_role.py`: Same-order both-correct normal reference filter, `Wide -> Back` OOD transfer & layout-drift diagnostics, role-known rival-vs-correct AUROC, role-free single-query dual-use AUROC, role-free paired persistent dominance $\min(P_i(q_E), P_i(q_L))$ AUROC, and optional explicit position-conditioned control.

## Quick Start (Small Models First)

```bash
# 1. Smoke test on Qwen3-4B & Qwen3-1.7B
bash run_histoflow_role_suite.sh smoke

# 2. Pilot evaluation (primary without explicit position inputs + explicit position control)
bash run_histoflow_role_suite.sh pilot

# 3. Single-model run without position control
python3 run_histoflow_role.py --model models/Qwen3-4B --stage pilot

# 4. Fit and calibrate using only Wide. Evaluate all test views.
WIDE_ONLY=1 bash run_histoflow_role_suite.sh pilot
```

## 审计后的口径

- 本轮只评估两个已知候选区间和 code 字段。无角色版本仍依赖候选区间和互斥请求构造。未实现通用候选发现、四来源排序、因果标签或纠错路由。
- 默认用 Wide 与 Back 同序双对且前缀一致的训练轨迹。训练与校准按 family 分开。检查 summary.json 的 support、各顺序支持和独立任务数。至少需要两个训练 family 和一个校准 family 才拟合，最低支持不保证统计可靠。smoke 仅有一个训练 family，预期返回 insufficient_train_support。AUDIT_ONLY=1 只验证分词和任务网格。
- WIDE_ONLY=1 单独建立参考与校准集，输出另加 wideonly 标签。Wide 也可能失败，Back 也可能正确。主分支不显式输入位置，不能保证布局不变。位置对照使用相同训练种子与数据切分。
- 每个可用单侧独立评分。role_known_harm_auroc 是以已知竞争事件分数区分 rival 与 correct 的行为代理，role_free_single 使用两个候选分数的较小值。其他输出不进入二分类分母。缺边界、无效、其他和全量调用计数见各视图汇总。
- role_free_persist 只比较同前缀、值冲突的固定选早或晚与完整双对。Clean 两值一致，无法辨别来源切换。持续占优不能单独证明哪个请求受害。全局 JS 和范数比独立报告。没有正负两类时 AUROC 为 null。
- events.csv 和 events_pos.csv 分别记录主分支和位置对照。每行对应一个请求、事件和评分器。raw_gap 为竞争误差减使用误差，在 cnf_nll 下对应估计对数密度比。p_use 是角色校准百分位差。双高标作 ood。每种告警使用正常校准历史内的最大风险取第 90 百分位，再结合角色象限拒判。阈值与百分位共用校准集，仅作探索。alert_histories 按请求对去重，不按 CSV 行数计数。
- 若希望识别引入竞争后新增的错误，需要额外连接匹配 Clean 样本。当前 rival 标签不足以支持该因果结论。位置以外的信息也可能暴露来源顺序。报告 AUROC 时保留按布局和顺序的分析。

## 本地检查

```bash
python3 -m unittest histoflow_role.test_role action_control.test_protocol
python3 -m unittest discover -s tests
python3 -m histoflow_role.test_integration models/Qwen3-4B
```

最后一项使用本地分词器及随机小模型，强制合法输出，仅检查特征提取与序列化。
