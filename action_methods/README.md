# Mechanism-Driven Source-Control Methods (`action_methods`)

本模块基于 F1–F15 机理实验发现，实现了 6 个针对性干预方法（3 个零训练方法 + 3 个 Flow Matching 魔改方法），完全复用 `action_control` 的反平衡任务、5 视图配对评估（`wide`, `back`, `clean0`, `clean1`, `join`）、family-level bootstrap 95% CI 以及 Back 跨序全对（pilot 分母为 128）指标。

先阅读 [代码审计与结果口径](AUDIT.md)。学习型方法未拟合时会列入 `summary.json` 的 `unavailable`。

## 方法清单

| 方法 ID | 名称 | 类型 | 对应机理 | 消融臂 |
| :--- | :--- | :--- | :--- | :--- |
| `M1_antagonistic_flow` | Attn–MLP 拮抗解耦流 | One-Class FM（无 RoPE） | F10, F11, F13 | `M1_antagonistic_flow` |
| `M2_flow_gated_rope` | Flow 门控可逆 Suffix RoPE | One-Class FM + Suffix RoPE | F4, F12, F14 | `M2_flow_gated_rope` |
| `M3_parallel_rope` | 平行分支虚拟坐标 RoPE | **零训练** 纯 RoPE + 块掩码 | F1–F3, F15 | `M3_parallel_rope` / `M3_parallel_rope_nomask` |
| `M3b_bridge_flow` | 反事实桥接流 ($q_\varnothing \to q$) | 条件桥接流 + RoPE 扰动增强 | F5, F6 | `M3b_bridge_flow` |
| `M6_mlp_damping` | 拮抗门控晚期 MLP 软截断 | **零训练** 残差 Hook | F10, F11, F13 | `M6_mlp_damping` / `M6_mlp_damping_full` |
| `M7_neutral_debias` | $J_q$ 自适应反事实中性去偏 | **零训练** 反事实投影 | F5, F6, F14, F15 | `M7_neutral_debias` / `M7_neutral_debias_logits` |

## 快速运行

```bash
# 1. 运行本地单元测试（无需模型权重）
python3 -m unittest action_methods.test_methods

# 2. 先快筛 3 个零训练方法（M3 / M6 / M7）
METHODS="zero_train" bash run_action_methods_suite.sh pilot models/Qwen3-8B

# 3. 跑全套 6 个方法（含 M1 / M2 / M3b 训练与测试）
bash run_action_methods_suite.sh pilot models/Qwen3-8B

# 4. 四模型全套 pilot
bash run_action_methods_suite.sh pilot
```

输出位于 `outputs/action_methods/<模型名>/<stage>-<方法组合>/`，包含：
- `summary.json`：5 视图配对结果、95% CI、`cross_order_back`（跨序全对，分母见 quads）、以及 `matched` 洁净样本/join 误伤统计；
- `pairs.csv`：逐对逐臂原始明细表；
- `models.pt` / `training.json`：仅在包含 M1/M2/M3b 时保存的训练集权重与校准信息。
