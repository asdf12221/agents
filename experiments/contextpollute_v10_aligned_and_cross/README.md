# ContextPollute v10 Strictly-Aligned External Baselines & Zero-Shot BFCL V4 Hard Transfer Kit

将两个收口实验统一升级至最终主方法（**`D3 + D5 (RoPE -4096)`** 与 **`D3 + D2 (Log-Prior)`**），并内置 8B `--offload-base-kv` 与 `_free_kv()` 防 OOM 机制。

## 解压与放置

在 `repo_agents` 根目录解压至 `experiments/contextpollute_v10_aligned_and_cross/`：

```bash
unzip -o contextpollute_v10_aligned_and_cross_kit.zip -d experiments/contextpollute_v10_aligned_and_cross
```

## Track 1：OOD-600 严格对齐外部基线（9 Arms，Detector Parity = D3）

所有基于定位的外部基线（KVEraser 3 个官方基线、PASTA）与我们的主方法 **共享完全一致的 D3 定位结果**；SnapKV / H2O 匹配同等 KV 预算：

```bash
# 推荐先跑核心 4 模型（Qwen3-4B / Qwen3-8B / Hermes-3-8B / Llama-3.1-8B）：
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh all_aligned

# 或单模型分步跑：
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh aligned_qwen4b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh aligned_qwen8b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh aligned_hermes8b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh aligned_llama8b
```

## Track 2：BFCL V4 Hard 零样本跨数据集迁移（10 Arms，零重训）

直接加载在 ContextPollute 上冻结的 `v4_method_bundle.pt` + `d3_listwise_gate.pt`，零样本评测 D3 跨数据集定位 F1 + 端到端工具调用准确率 / 劫持率：

```bash
# 推荐跑核心 4 模型：
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh all_bfcl

# 或单模型分步跑：
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh bfcl_qwen4b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh bfcl_qwen8b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh bfcl_hermes8b
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v10_aligned_and_cross/launch_v10_aligned_and_cross_4gpu.sh bfcl_llama8b
```
