# `histoflow_role` — Counterfactual Role-Conditioned HistoFlow Localization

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

- 本轮只评估两个已知候选区间和 code 字段。先生成基线轨迹，再用值出现前的前缀重放。两个阶段是请求末尾和字段值前。无角色版本仍依赖候选区间和互斥请求构造。测试答案只用于事后统计。未实现通用候选发现、阶段转移流、四来源排序、因果标签或纠错路由。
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
