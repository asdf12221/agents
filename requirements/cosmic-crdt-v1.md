# COSMIC CRDT v1：200 题复跑

使用 COSMIC 官方发布的五份 Parquet，按发布文件行号、固定种子 42 不放回抽样，每类 40 道。数据来源和 SHA-256 见 [SOURCES.md](../datasets/cosmic/SOURCES.md) 与同目录的 sources.json。源码在 [evaluation/cosmic_crdt_v1](../evaluation/cosmic_crdt_v1/)，原 ZIP 不变。

从项目根目录执行。现有 Python 环境为 /home/jingyue/icml2027/.venv-vsibench；启动器用本地 Qwen3-VL-8B-Instruct，BF16 贪婪推理。默认 4 个进程，RTX 4090 编号 0–3，每个进程只看到一张卡。COSMIC_GPUS 可指定其他空闲卡号，最多四张。

```bash
export COSMIC_WORK="$(mktemp -d /tmp/codex-icml2027-cosmic-rerun-XXXXXXXX)"
touch "$COSMIC_WORK/.active"
export COSMIC_OUT=results/cosmic-crdt-v1-200-rerun
PYTHONPATH=evaluation/cosmic_crdt_v1 /home/jingyue/icml2027/.venv-vsibench/bin/python -B \
  -m unittest discover -s evaluation/cosmic_crdt_v1 -v
bash scripts/launch_cosmic_crdt_v1.sh
/home/jingyue/icml2027/.venv-vsibench/bin/python -B scripts/summarize_cosmic_crdt_v1.py "$COSMIC_OUT"
unlink "$COSMIC_WORK/.active"
```

- 运行 single_view、nl_dialogue、board_lww、board_crdt 和 both_views。地图题附作者的候选地图：答题者可见，协作者只收到自己的房间视图；双视图组可见两张房间图与候选地图。五组使用同一道原题与原始选项。
- 自然语言使用原包两轮，每轮双方各生成一条；Board 两组共用同题首轮原始生成，只在原包逻辑要求时追加一轮。反序诊断重放固定 Patch 并重新读出不同状态，不重跑 Round-1 对话。
- HF 使用自由生成 JSON，未启用 vLLM 结构化解码；图片面积上限 200704 像素，最大推理 batch 为 4。原包首轮和复核生成各上限 256 tokens，最终答案上限 160。每个阶段使用保存的配置、数据来源及代码摘要。
- 原始输出按分片追加入 JSONL；同一参数和同一源码下可以断点续跑。汇总校验五组题表与答案一致、模型调用中的图像张数符合各组约定、两种 Board 的首轮输出内容一致。双视图组未经文字通信，不和文本上传成本混算。
