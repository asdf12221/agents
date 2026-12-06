# 换平台后继续实验

## 先核对已完成的结果

在仓库根目录运行以下命令。两个命令只读取已归档的数据，无需 GPU。

```bash
python results/cicm-observation-boundary-20261206/summarize_closed.py results/cicm-observation-boundary-20261206/closed8B.jsonl
node experiments/selection-replay/replay.mjs experiments/selection-replay/inputs
```

前者应输出 24 组、96 个双写世界。后者应重算 7 个任务、3 档预算的 21 行结果，与 [参考输出](../experiments/selection-replay/expected.json) 对照。SQLite 两次写对的验收数量见 [项目首页](../README.md)。

安装 NumPy 和 scikit-learn 后，可用 `python -m unittest discover -s experiments/stage1/tests -v` 验证 Stage 1 的模拟采集与完整分析链。模拟结果仅用于测试。

## 准备 GPU 环境

使用 Linux CUDA 环境，最多四张 GPU。以下 PACT 和 CICM 命令每次只暴露一张卡。模型和数据路径改成新平台上的绝对路径。模型权重从 Hugging Face 下载并记录快照 revision。CICM 脚本通过 `local_files_only=True` 读取下载好的模型目录。

- 文本模型为 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 和 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)。
- PACT 视觉语言骨干使用 Qwen3-VL-4B-Instruct。
- Stage 1 的确切包版本、数据发行版和输入哈希见 [reproduction.json](../results/alfworld-stage1-qwen3-8b/reproduction.json)。按新平台的 CUDA 版本安装 PyTorch 后，可用 `pip install -r requirements/stage1.txt` 安装该阶段其余依赖。配对 ALFWorld 使用另一套 [依赖记录](../requirements/alfworld-qwen3.txt)，建议建单独虚拟环境。
- ALFWorld 需要 `traj_data.json` 等原始游戏元数据及预编译 `game.tw-pddl`。按 reproduction.json 获取原始资产，用 `python scripts/download_alfworld.py --destination /path/to/ALFWorld` 安装预编译文件。设置 `export ALFWORLD_DATA=/path/to/ALFWorld`，其下应有 `json_2.1.1/train`、`valid_seen`、`valid_unseen`。`results/alfworld-stage1-qwen3-8b/ood_partition.json` 冻结原始游戏次序与文件哈希。

## 重跑 Stage 1 或 PACT

```bash
mkdir -p runs
CUDA_VISIBLE_DEVICES=0 python experiments/stage1/runtime_steering/alfworld_collect.py \
  --model "$QWEN3_8B" --alfworld_config experiments/stage1/config.yaml \
  --split eval_out_of_distribution --num_episodes 60 --max_steps 35 \
  --layers 12 16 20 24 28 32 --out runs/stage1
python experiments/stage1/runtime_steering/analyze_painpoints.py --run_dir runs/stage1

pact=results/pact-transfer-action-boundary-20261206
CUDA_VISIBLE_DEVICES=0 python "$pact/action_pilot.py" "$QWEN3_VL_4B" runs/pact
CUDA_VISIBLE_DEVICES=0 python "$pact/action_pilot_duplicate.py" "$QWEN3_VL_4B" runs/pact-dupe
```

原 Stage 1 把 60 个游戏分成 0、15、30、45 四个起点，每块 15 个游戏。也可顺序运行四块。每块使用 `--start_episode` 和独立的 `--out`，然后先创建合并输出目录，再用 `merge.py <输出目录> <四个分片目录>` 合并。重新采集会生成白盒分析所需的 `hidden_states.npz`。

配对 ALFWorld 的代码和轨迹保存在同一个实验目录。用 `build_split.py <数据集内 json_2.1.1 目录> <新划分文件>` 在新机器生成有效游戏路径，核对留出游戏 ID 和户型后再运行 `paired_kernel.py <划分文件> <模型目录> <输出文件>`。使用已有 JSON 划分时，先用 `scripts/rebase_alfworld_paths.py` 重定位旧路径。历史 `.pt` 中间产物可由对应拟合脚本重建。

## 重跑 CICM 独立双写

归档中的 `public.jsonl` 和 `write_holdout.jsonl` 是本次实验冻结的 CICM 派生输入。把它们复制到新输出目录，避免覆盖既有结果。上游数据为 [CICM](https://huggingface.co/datasets/JamesJunyuGuo/CICM)。

```bash
cicm=results/cicm-observation-boundary-20261206
mkdir -p runs/cicm
cp "$cicm/public.jsonl" "$cicm/write_holdout.jsonl" runs/cicm/
CUDA_VISIBLE_DEVICES=0 python "$cicm/cross_tool_loop.py" "$QWEN3_8B" runs/cicm/closed8B.jsonl --pairs 24
python "$cicm/summarize_closed.py" runs/cicm/closed8B.jsonl
```

## 继续探索的验收条件

在一个公开的工具环境构建配对任务。一个任务中，前序回执是后续动作的必要证据。另一个任务中，同类回执属于无关实体。以依赖更新跟随率、无关回执引发的改选率和数据库终态共同判定。开发集只用来选位置和强度，最终留出按实体或工作流分组。至少保留强提示、依赖感知字段过滤、等预算输出层对照和自然工具调用。每组新结果保留原始预测、配置、随机种子及失败轨迹。

同日的其他筛查目录用于回看已试过的思路。部分脚本引用各自的上游基准或历史运行，它们的结果可以回顾，独立 GPU 端到端重跑仍需相应输入。上述新平台 GPU 命令尚未在第二台机器实跑。
