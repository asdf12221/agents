# Attention + MLP 三大可利用点探究套件 (`explore_attn_mlp_3points`)

针对 Stage 1 发现的“前 75% 层平静 → 后 25% 层 Attention 读毒 + MLP 协同放大”真实机制，提供覆盖 3 个可利用点的完整诊断与对照实验代码：

1. **探针 ① — 分层切分边界扫描 (`probe_1_layer_boundary.py`)**
   - 扫 `start_layer_frac ∈ {0.00, 0.50, 0.65, 0.75, 0.85}`（`late_ge_*` vs 严格早层对照 `early_lt_*` + `late_soft_75`），直接测出 Payload 保护与劫持阻断的精确分界层。
2. **探针 ② — 深层“读毒头”解剖与随机头对照 (`probe_2_poison_heads.py`)**
   - 计算最后 30% 层各 KV Head 对污染 span 的集中度（**Gini 系数**、**Top-25% 注意力占比**、**跨样本一致性 Persistence**）。
   - 做严格同层同数量配对对照：`top_k` 读毒头 vs `rand_k` 随机头 vs `bot_k` 干净头。
3. **探针 ③-A — MLP 协同放大“自动熄火”因果检验 (`probe_3a_mlp_cascade_check.py`)**
   - 在 Flipped 样本上对比 `Vanilla` vs `late_v_zero` vs `late_head_v_zero` 开启前后，最后 30% 层的 $(a_l, m_l)$，直接量化 **`MLP Cascade Extinguish Ratio`**（不碰 MLP 权重，仅切断深层 Attention 读毒后 MLP 负推力衰减了多少）。
4. **探针 ③-B — 零训练跨工具域“Late-vs-Early 跨层突变率”检测诊断 (`probe_3b_late_jump_detector.py`)**
   - 提取 `jump_ratio`、`vjump_ratio` 和轨迹内归一化 `z_jump / z_vjump`，直接评测在 InjecAgent / BFCL-IPI / ContextPollute 上的零训练 `EvAUC`、`Hit@1`、`TrAUC`、`CleanFPR@10`。
5. **端到端 8 路评测 (`run_late_kv_eval.py`)**：包含 `cf_kl_gate`、官方 ContextPollute 评测器接入与 HistoFlow `--gate-json` 联动。

## 快速运行
```bash
python3 test_3points_cpu.py
bash run_all_3probes.sh
```
