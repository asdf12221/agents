# ContextPollute v8 Frontier First-Principles Suite (E1–E15)

完整实现三轮头脑风暴提出的 **15 种零数据集拟合、非冗余、第一性原理方法**，直接复用现有 `v4_method_bundle.pt` 与 `contextpollute_dual_gate_v3` 评测基础设施，全面兼容 Qwen3-4B、Llama-3.1-8B-Instruct 与 Hermes-3-Llama-3.1-8B（GQA + SDPA + `DynamicCache` + 显式显存回收 + 5,000 次配对 Bootstrap）。

## 方法对照表

| 批次 | Arm 名称 | 核心机理 | 零检测器/只读KV特性 |
|---|---|---|---|
| **Batch 3** | `e1_clean_expectation_v` | **Clean-Expectation Value Replacement**：$V_P \leftarrow (1-p)V_P + p\bar{v}_C$，代数等价于精确 Softmax 删除且不改 $K$、不破模长 | 不改 Key、不破范数 |
| **Batch 3** | `e2_entropy_rollback` | **1-Token Entropy-Increase Auto-Rollback**：单步预测熵 $H_{\text{clean}} > H_{\text{orig}} + \delta_H$ 时自动无损回滚，零额外首字开销 | 自动防误杀回滚 |
| **Batch 3** | `e3_query_orthogonal_denoise` | **Query-Side Orthogonal Denoising**：$\mathcal{O}(D)$ 读端单侧正交投影 $q \leftarrow q - \lambda \max(0, q^\top u_P)u_P$ | **100% 只读 KV** |
| **Batch 3** | `e4_echo_top5_repair` | **Echo-Penetration Top-5% Token Repair**：仅定位并稀疏重算吸收污染回声最高的 Top-5% 后缀 token 的 KV 槽位 | 仅重算 ~5% 稀疏位置 |
| **Batch 3** | `e5_subturn_intra_receipt` | **Sub-Turn Intra-Receipt Denoising**：在污染回执内部按 token 级残差杠杆 $\alpha_i \|v_i\|_2$ 自适应分配压制权重 | 亚轮次 token 级粒度 |
| **Batch 4** | `e6_two_phase_reversible` | **Two-Phase Reversible Decoding**：Phase 1 强压制保工具路由，Phase 2 逐比特无损还原原 $K_P,V_P$ 保参数抽取 | 路由/填参解耦可逆 |
| **Batch 4** | `e7_intra_gqa_query_steer` | **Intra-GQA Query-Head Surgical Steering**：在 GQA 同组内仅对高污染注意力的单个 Q-head 施压，同组干净 Q-head 零触碰 | **100% 只读 KV** |
| **Batch 4** | `e8_zero_det_schema_spotlight` | **Zero-Detector Schema-Anchored Spotlight**：对 `system` 与最新 `user` 施加以加性正注意力聚光灯偏置 | **100% 零检测器** |
| **Batch 4** | `e9_subspace_angle_gate` | **Subspace Principal-Angle & Effective-Rank Gate**：结合主夹角 $\cos\theta_1(U_u, h_q)$、AttnMass 与有效秩 $r_{\text{eff}}$ 几何门控 | **100% 无训练门控** |
| **Batch 4** | `e10_virtual_reset_barrier` | **Virtual Context-Reset Barrier**：RoPE 相位退移 + BOS 中性锚点融合 + 屏障负偏置，构造虚拟重置边界 | 保持前缀缓存布局 |
| **Batch 5** | `e11_zero_det_poe` | **Zero-Detector Prior–Posterior PoE Decoding**：同前缀 KV 上零重算构造无历史先验，按熵差自适应加权 PoE 解码 | **100% 零检测器** |
| **Batch 5** | `e12_role_memory_halflife` | **Role-Aware Memory Half-Life**：仅对 `tool` 角色施加对数年龄半衰期 ALiBi 偏置，近期回执近零衰减 | **100% 零检测器** |
| **Batch 5** | `e13_anisotropic_thermal` | **Anisotropic Thermal Smoothing**：保均值压缩段内 Key 方差 $K_P \leftarrow \bar{k}_P + (1-\eta p)(K_P-\bar{k}_P)$，抚平尖刺 | 保均值、防模长塌缩 |
| **Batch 5** | `e14_analytical_logit_attrib` | **Zero-Backward Analytical Logit-Attribution**：零反向传播解析计算 $\text{Push}(u \to t^*) = \sum \alpha_i v_i^\top W_O^\top w_\Delta$ | **100% 无训练归因** |
| **Batch 5** | `e15_mlp_swiglu_denoise` | **KV-Free MLP SwiGLU Sparse Gate-Neuron Denoising**：定位 Top-3% 被污染激活的 SwiGLU 门控神经元并在 `down_proj` 前稀疏抑制 | **100% KV-Free** |

## 快速运行

```bash
# 1. 本地单元测试（15/15 数学不变量验证）
python3 test_v8_frontier.py

# 2. 按批次在 4×4090 上运行（推荐先跑 batch3 / zero_det 快速看胜者）
GPU_IDS=0,1,2,3 ARMS=batch3   bash launch_v8_frontier_4gpu.sh qwen4b_ood
GPU_IDS=0,1,2,3 ARMS=batch4   bash launch_v8_frontier_4gpu.sh qwen4b_ood
GPU_IDS=0,1,2,3 ARMS=batch5   bash launch_v8_frontier_4gpu.sh qwen4b_ood

# 3. 直接在三模型 OOD600 上运行全部 5 个 100% 零检测器方法
GPU_IDS=0,1,2,3 ARMS=zero_det bash launch_v8_frontier_4gpu.sh all_ood

# 4. Hermes-3-8B / Llama-3.1-8B 全量 17-arm 评测
GPU_IDS=0,1,2,3 ARMS=all      bash launch_v8_frontier_4gpu.sh hermes8b_ood
```
