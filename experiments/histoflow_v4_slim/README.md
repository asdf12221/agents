# HistoFlow v4-Slim（去冗余瘦身版）

直接基于你原来的 `contextpollute_histoflow_v4_dim_ablation` 做了精准减法，保留原版 `_SmoothVelNet` + Flow-CAD MAD 截断残差打分与现有 `v3_features_cache_<tag>.npz` 接口，只删掉有问题的部分：

| 原版 HistoFlow v4 (`V10`) | HistoFlow v4-Slim | 改动原因 |
| :--- | :--- | :--- |
| 3 分块 × 2 视图（6 个独立 Flow 网络） | **1 个统一 Flow 网络**（~28K 参数） | 彻底去掉工程堆料与双视图拼分 |
| Rank-Gauss Copula + Exact RK4 CNF NLL | **纯 MAD 截断速度残差**（免 ODE） | 更快、无 Jacobian 迹高方差 |
| 单向 `_CausalSeqContextNet`（只看 $h_{<i}$） | **无参数双向留一中位数** $\operatorname{median}_{j \neq i}(b_j)$ | 同时看见前后竞争事件，且抗单点污染带偏 |
| 默认 36d（含 14d 结构捷径 + PCA） | 默认纯白盒 `D4` 28d / `D1` 12d（可选 `--include-d5`） | 断开 Tool Call ID / 格式捷径风险 |
| `c_origin + c_current` 双时间拼权 | 单一决策上下文 `c_current` + Split Conformal | 去掉人工拼权，严格控死 Clean FPR |

## 直接运行（零额外 LLM Prefill）

```bash
# 1) 本地 CPU 单测
python3 histoflow_v4_slim/test_v4_slim_cpu.py

# 2) 直接跑你现有的 Qwen3-4B 缓存（小模型先验）
python3 histoflow_v4_slim/run_v4_slim.py \
  --cache results/detector_v3_master_ablation_qwen4b/v3_features_cache_qwen4b.npz \
  --out results/histoflow_v4_slim_qwen4b.json \
  --epochs 140 --seed 42
```
