# ContextPollute v9 Paper-Comparison & val1121 OOF Completion Kit

一键补跑与原论文 *When History Lies* (`arXiv:2608.06057`) 同模型对照（**Qwen3-1.7B**、**Qwen3-8B**）以及现有三模型（**Qwen3-4B**、**Hermes-3-8B**、**Llama-3.1-8B**）的 `val1121` 5-fold OOF 评测。

直接复用仓库中已验证的 `experiments/contextpollute_v4_methods/`、`experiments/contextpollute_v7_elegant/` 和 `experiments/contextpollute_v9_d3_rope/`，默认只跑 5 个核心 arm（`polluted_vanilla,v4_d5_rope4096,d3_d5_rope4096,d3_d2_log_prior,d3_d5_plus_d2`），比完整 10-arm 快约 **2 倍**。

## 解压与放置

在 `repo_agents` 根目录解压到 `experiments/contextpollute_v9_paper_compare/`：

```bash
unzip -o contextpollute_v9_paper_compare_kit.zip -d experiments/contextpollute_v9_paper_compare
```

## 推荐执行命令（4× RTX 4090）

### 1. 和原论文同模型硬碰硬对照（Qwen3-1.7B & Qwen3-8B）

```bash
# Qwen3-1.7B（28层: dec=L19, rcpt=L12,16）— 自动 fit v4 + D3 并跑完 ood600 + val1121 OOF
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh qwen17b_all

# Qwen3-8B（36层: dec=L24, rcpt=L16,20）— 自动 fit v4 + D3 并跑完 ood600 + val1121 OOF
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh qwen8b_all
```

> 若本地模型路径不是 `models/Qwen3-1.7B` 或 `models/Qwen3-8B`，直接在命令前覆盖环境变量即可，例如：
> `QWEN17B_MODEL=/path/to/Qwen3-1.7B QWEN8B_MODEL=/path/to/Qwen3-8B GPU_IDS=0,1,2,3 bash ...`

### 2. 补齐现有三模型的 `val1121` 严格 5-fold OOF

```bash
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh existing3_val
```

### 3. 一键全跑（1.7B + 8B + 现有三模型 val1121 + 自动生成对比表）

```bash
GPU_IDS=0,1,2,3 bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh all_paper_compare
```

### 4. 随时生成与原论文的 Markdown 主对比表

```bash
bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh summarize
# 输出至 results/paper_compare_table.md
```
