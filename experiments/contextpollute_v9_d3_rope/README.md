# ContextPollute v9 Unified D3 + Isometric RoPE Time-Shift Suite

直接加载已经训练好的三模型 `d3_listwise_gate.pt`（OOD F1 `95.33% / 94.33% / 93.75%`）与现有 `v4_method_bundle.pt`，无需重新训练，完成 **10-Arm 核心消融实验**：

1. `polluted_vanilla`：未干预基线
2. `v4_d5_rope4096`：旧版线性探针 + D5 RoPE `-4096`（与 #5 精确配对消融 D3 门控升级收益）
3. `d3_v5_kv`：D3 门控 + v5 长度稀释 KV
4. `d3_d2_log_prior`：D3 门控 + D2 贝叶斯对数先验（**100% 只读 KV**）
5. `d3_d5_rope4096`：D3 门控 + D5 RoPE `-4096`（纯保模长正交旋转，**零 Value 修改**）
6. `d3_d5_rope16384`：D3 门控 + D5 RoPE `-16384`（更深虚拟时间老化，针对高 `rope_theta` / Llama-3.1-8B）
7. `d3_d5_plus_d2`：D3 门控 + D5 RoPE `-4096` + D2 对数先验（**零 Value 修改联合**）
8. `d3_d5_plus_e1`：D3 门控 + D5 RoPE `-4096` + E1 干净期望 $\bar{v}_C$ 替换（**打通强/弱双模态核心候选**）
9. `d3_d5_d2_e1`：D3 门控 + D5 + D2 + E1 三重统一 0ms 方案
10. `d3_d5_e1_e2_guard`：D3 门控 + (D5 + E1) + E2 单步熵增自动回滚守卫

## 快速运行

```bash
# 本地单元测试（5/5）
python3 test_v9_d3_rope.py

# 三模型 OOD600 一键 4 卡并行评测
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh all_ood

# 单模型或 val1121 严格 5-fold OOF
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh qwen4b_ood
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh llama8b_ood
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh hermes8b_ood
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh qwen4b_val
GPU_IDS=0,1,2,3 bash launch_v9_d3_rope_4gpu.sh hermes8b_val
```
