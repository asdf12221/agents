# SpatialCRDT v4 Step 2 / EgoTeam：复现同步视频试点

在工作区根目录运行。使用 Qwen3-VL-8B-Instruct、xgrammar 0.1.29、FFmpeg 和 RTX 4090。每个规模独立运行，每进程仅可见一张 4090。各进程共用同一冻结题面和逐层增加的图像序列；三张卡足够。具体配置和源码哈希保存在每个分片的 `config.json`。

```bash
data=datasets/spatial-crdt-v4-egoteam-clips
src=evaluation/spatial_crdt_v4_step2
run=results/spatial-crdt-v4-egoteam-reproduction
model=/path/to/Qwen3-VL-8B-Instruct
task=$(mktemp -d /tmp/codex-icml2027-egoteam-v4-XXXXXXXX)
touch "$task/.active"
export TMPDIR="$task" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
export PYTHONPATH="$task/grammar-env"

# 分别使用 n=2、3、4；并行运行时为每个进程换不同空闲物理卡。
n=2
CUDA_VISIBLE_DEVICES=0 python scripts/run_spatial_crdt_v4_step2.py \
  --dataset egoteam --source "$src" --model "$model" \
  --manifest "$data/agents-$n.jsonl" --output "$run/agents-$n/shard-0" \
  --jobs 6 --hf-schema-batch 2 --schemas discrete_bearing \
  --modes single_view centralized_concat crdt_raw crdt_audit_only spatial_crdt_full

# 三路均已完成后汇总。
python scripts/summarize_spatial_crdt_egoteam_clips.py \
  --root "$run" --data "$data" --source "$src" --tokenizer "$model/tokenizer.json"
```

按需重新抽帧时，运行 `scripts/prepare_spatial_crdt_egoteam_clips.py`，指定 `--manifest datasets/spatial-crdt-v1-egoteam-pairs/views-4.jsonl`、`--videos "$data/videos"` 与新的 `--out`。评测运行时不要改动清单、源码或分片。任务结束再移除本次临时目录的 `.active`。
