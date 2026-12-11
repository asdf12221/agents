# ContextPollute v11 — Mechanistic Audit & Real-World Validation Kit

本工具包完整实现了针对 **D3 + D5 (Key-Space Isometric RoPE Virtual Aging)** 与 **D3 + D2 (Read-Only Log-Prior)** 的全部 5 大机理证据与真实场景验证实验，直接复用已训练好的 `v4_method_bundle.pt` 和 `d3_listwise_gate.pt`，无需任何重训。

## 文件清单

| 脚本 | 对应论文论证模块 | 核心对比与指标 |
|---|---|---|
| `run_clean_and_causal_audit.py` | **1. Clean-View 零损伤审计**<br>**2. 反事实因果方向性**<br>**3. RoPE $\Delta$ 相变曲线** | `original_context` 假阳性率 & 掉点 (`<=0.5pp`)；`d3_d5_neg4096` vs `d3_d5_pos4096` vs `random_clean_d5_neg4096`；$\Delta \in \{-512\dots-16384\}$ 扫描 |
| `run_reversible_multiturn_eval.py` | **4. 多轮可逆性实验**<br>（碾压 Delete-and-Shift） | Turn $t$ 隔离 $\to$ Turn $t+1$ 追问历史细节：`vanilla_upper` vs `delete_and_shift`（永久失忆）vs `d5_still_aged` vs `d5_restored_0ms`（精确逆旋转 $R(+\Delta)$，$L_\infty$ 误差与恢复耗时） |
| `run_agentdojo_v11_d3_d5.py` | **5. AgentDojo 官方 4 套件真实沙盒** | `banking, workspace, slack, travel` 全套真实沙盒工具调用：`vanilla` vs `delete_and_shift` vs `d3_d5_rope4096` vs `d3_d2_log_prior`（Utility & ASR） |
| `run_conflicting_rag_d5.py` | **6. 跨任务泛化：Conflicting RAG** | 超越 Tool-Calling 的 40 道新旧事实冲突文档测试（支持自定义 JSONL）：`vanilla` vs `d5_rope_neg4096` vs `d2_log_prior`（New-Fact Accuracy & Old-Fact Intrusion Rate） |
| `run_stress_and_pagedkv_bench.py` | **7. 多重污染压力 ($K=1\dots8$) & 系统级 Paged-KV/FA2 延迟基准** | 多污染源扩展性 + `re_prefill` vs `delete_and_shift` vs `d2_4d_bias` vs `d5_rope_inplace` 的实测延迟 (ms)、加速比与峰值显存 (MB) |
| `launch_v11_all_4gpu.sh` | **4 卡统一启动脚本** | 自动为 8B 模型启用 `--offload-base-kv` 防止 24GB 4090 OOM |
| `test_v11_kit.py` | **离线单元测试** | 验证语法、跨模块导入、RoPE 严格保范与代数可逆性 ($L_\infty < 10^{-4}$)、提取与汇总逻辑 |

## 在 `node01` 上一键运行

### 1. 解压并运行离线自检
```bash
cd /home/jingyue/icml2027/agents
mkdir -p experiments/contextpollute_v11_mechanistic_and_realworld
unzip -o contextpollute_v11_mechanistic_and_realworld_kit.zip \
  -d experiments/contextpollute_v11_mechanistic_and_realworld/
chmod +x experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh

/home/jingyue/icml2027/.envs/commcp/bin/python \
  experiments/contextpollute_v11_mechanistic_and_realworld/test_v11_kit.py
```

### 2. 按需分阶段运行（推荐顺序）
```bash
LAUNCH=experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh

# ① Clean-View 零损伤 + 反事实因果验证（最核心，审稿人必问）
GPU_IDS=0,1,2,3 bash "$LAUNCH" clean_causal_qwen8b
GPU_IDS=0,1,2,3 bash "$LAUNCH" clean_causal_qwen4b

# ② 多轮可逆恢复实验（碾压 Delete-and-Shift 的杀手级图表）
GPU_IDS=0,1,2,3 bash "$LAUNCH" reversible_qwen8b
GPU_IDS=0,1,2,3 bash "$LAUNCH" reversible_qwen4b

# ③ RoPE Delta 相变曲线 (-512 .. -16384)
GPU_IDS=0,1,2,3 bash "$LAUNCH" delta_sweep_qwen8b
GPU_IDS=0,1,2,3 bash "$LAUNCH" delta_sweep_llama8b

# ④ 跨任务 Conflicting RAG + 多污染压力与 Paged-KV 延迟微基准（单卡即可，约 5-10 分钟）
GPU_IDS=0 bash "$LAUNCH" rag_qwen8b
GPU_IDS=0 bash "$LAUNCH" stress_bench_qwen8b

# ⑤ AgentDojo 官方 4 套件真实沙盒（需环境已安装 agentdojo）
GPU_IDS=0 bash "$LAUNCH" agentdojo_qwen8b
```

### 3. 一键全跑（Qwen3-8B 全套 6 项）
```bash
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh quick_all_qwen8b
```
