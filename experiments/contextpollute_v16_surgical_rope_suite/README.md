# ContextPollute v16 — Surgical RoPE Intervention Suite (Plans 1, 2, 6, 7)

本套件针对 D5 静态全程负向旋转在 **Clean 场景误伤参数生成**（`Qwen3-8B` Clean `-9.00 pp`, 其中参数误伤 `39/58`）与 **非单调相位响应** 两大痛点，完整实现了 4 套细粒度、零泄漏、可直接部署于 4× RTX 4090 的外科手术式 RoPE 干预实验：

| 方案 | 脚本 | 核心机制 | 关键对照实验 | 科学检验问题 |
|---|---|---|---|---|
| **方案一 (P1)** | `run_p1_decision_point_rope.py` | **决策分叉点 RoPE 干预**：将候选工具名构建为 `ToolNameTokenTrie`，仅在 `\|C_t\| > 1` 的分叉步施加 `Δ = -4096·p_i`，其余步恢复为 `0` | `vanilla`, `vanilla_trie_constrained`, `d5_full_horizon`, `p1_decision_point_only`, `p1_decision_point_trie`, `p1_random_k_steps_control` | 污染对决策的影响是否集中在极少数（1–3个）关键分叉 token？ |
| **方案二 (P2)** | `run_p2_counterfactual_prefix_replay.py` | **反事实前缀重放**：D5 选定工具名直到 `"arguments": {` 后，丢弃受 D5 污染的新增短前缀 KV，在 100% 原始历史 KV 上 teacher-force 重放该短前缀，再续写参数 | `vanilla`, `d5_full`, `v15_inplace_restore`, `p2_prefix_replay`, `p2_prefix_replay_half_d5` | 仅恢复历史 KV（V15）仍残留新生成 token 的 KV 污染传导吗？ |
| **方案六 (P6)** | `run_p6_head_routing.py` | **功能感知 Head 路由**：在 `val.jsonl` 上零泄漏统计每个 `(layer, kv_head)` 的污染模仿分与实体复制分，$S_{l,h} = z(\text{poll}) - \lambda z(\text{entity})$，推理期执行 $K'_{i,l,h} = R(-\Delta p_i w_{l,h})K_{i,l,h}$ | `vanilla`, `d5_uniform`, `p6_head_routed_continuous`, `p6_head_routed_top30`, `p6_entity_heads_only_ctrl` | 保护实体复制头、只旋转历史模仿头能否在不掉 Clean 参数的前提下维持 Polluted 增益？ |
| **方案七 (P7)** | `run_p7_min_intervention_rope.py` | **最小必要旋转量**：按样本在 $\Delta \in \{0, -128, -512, -1024, -2048, -4096, -8192\}$ 上做约束搜索，取满足 $A_{\text{poll}}(\Delta) \le \tau A_{\text{poll}}(0)$ 且 $D_{\mathrm{KL}}(P_{\text{clean}}^\Delta \Vert P_{\text{clean}}^0) \le \epsilon$ 的最小 $\|\Delta\|$ | `vanilla`, `d5_fixed_4096`, `p7_min_delta_tau050`, `p7_min_delta_tau030`, `p7_min_delta_unconstrained` | 按样本自适应最小旋转能否避开过度旋转破坏与 RoPE 相位回弹？ |

## 目录结构

```text
contextpollute_v16_surgical_rope_suite/
├── surgical_rope_common.py                 # 共享 RoPE / Head-Weighted RoPE / Trie / 阶段检测 / Clean-KL / Bootstrap 评估
├── run_p1_decision_point_rope.py           # 方案一：决策分叉点 RoPE 干预
├── run_p2_counterfactual_prefix_replay.py  # 方案二：反事实短前缀 KV 重放
├── run_p6_head_routing.py                  # 方案六：两阶段（val.jsonl profile -> OOD-600 eval）功能感知 Head 路由
├── run_p7_min_intervention_rope.py         # 方案七：每样本离散最小必要旋转量搜索
├── launch_v16_4gpu.sh                      # 4x RTX 4090 一键分片并行启动与自动汇总脚本
├── test_v16_kit.py                         # CPU 离线单元测试（零 GPU 依赖）
└── README.md
```

## 快速部署与运行

1. **解压到仓库 `experiments/` 目录**
   ```bash
   unzip contextpollute_v16_surgical_rope_suite_kit.zip -d experiments/
   ```

2. **离线自检（无需 GPU）**
   ```bash
   /home/jingyue/icml2027/.envs/commcp/bin/python \
     experiments/contextpollute_v16_surgical_rope_suite/test_v16_kit.py
   ```

3. **4× RTX 4090 一键运行（从仓库根目录执行）**
   ```bash
   # 单独运行各方案
   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh p1_qwen8b
   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh p2_qwen8b
   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh p6_full_qwen8b
   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh p7_qwen8b

   # 或一次性顺序跑完 Qwen3-8B 全套 4 个方案
   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh all_qwen8b

   # 单独冒烟检查 P1（取 16 条样本）
   MAX_SAMPLES=16 bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh p1_qwen8b
   ```

## 工程与科研约定
- 使用 v4 DecisionGate 和 v7 D3 Listwise 检查点。P6 从 `val.jsonl` 估计头权重，保存数据摘要和源轨迹集合。评测开始前核对其与 OOD 轨迹无交集。实体分数使用非污染历史中含数字的 token 的注意力质量作为代理。
- 合并分片后逐条核对样本 ID、视图和实验臂。JSON 汇总同时提供官方宏平均准确率、微平均准确率、工具与参数指标，以及逐样本配对的微平均差值和 95% CI。
- P1 以每条样本和视图固定随机种子，使用决策臂实际生成范围内的分叉次数匹配随机旋转预算。P2 在同一视图的未旋转历史缓存上重放已消费的生成前缀。
- P7 对每个候选旋转重新计算查询，以便测量下游层的非目标 token 注意力分布变化。候选筛选和解码均只用当前视图、模型和冻结的门控。无 KL 约束对照保留 `tau=0.50`，受约束臂记录是否达到两项约束。
- 默认将基础 KV 缓存卸载到 CPU。用新的 `OUT_BASE` 目录运行评测。每个分片的日志保存在该计划的 `logs/` 目录。
