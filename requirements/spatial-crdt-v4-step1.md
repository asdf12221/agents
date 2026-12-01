# SpatialCRDT v4 Step 1 复现

在项目根目录运行。执行代码为 [原包副本](../evaluation/spatial_crdt_v4_step1/)，原始 `spatial_crdt_v4_step1.zip` 的 SHA-256 为
`1303d72af61df73d53998170afa2f9a704d18fc3939a5f7a7d2a20a0f02546de`。包内 README 沿用 v3 文案，本页记录 v4 Step 1 实际执行方式。

| 阶段 | 本地冻结清单 | 样本 | 模型目录名 |
|---|---|---:|---|
| VSI-Bench | `datasets/vsi-patch-pilot-20261201/vsi/samples.jsonl` | 40 | `Qwen3-VL-4B-Instruct` |
| Rendered-GT | `datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl` | 40 | `Qwen3-VL-8B-Instruct` |
| MaRiO | `datasets/spatial-crdt-v1-mario200/mario/samples.jsonl` | 200 | `Qwen3-VL-8B-Instruct` |

样本来源、预处理及切分参见 [VSI](../datasets/vsi-patch-pilot-20261201/SOURCES.md)、[Rendered-GT](../datasets/spatial-crdt-v2-rendered40/SOURCES.md)、[MaRiO](../datasets/spatial-crdt-v1-mario200/SOURCES.md)。公开仓库包含样本 ID、答案字母、分片配置和输入哈希；使用自己的官方数据与本地模型。绝对图片路径的变化会改变 JSONL 哈希。对照逐题 ID、标签与图片哈希可核验重建结果。

若没有冻结清单，先按发布的有序 ID 重建（VSI 需 `ffmpeg` / `ffprobe`，
MaRiO 需 `pyarrow` 及来源表列出的三个原始 parquet）：

```bash
inv=results/spatial-crdt-v4-step1-20261201
python3 scripts/prepare_spatial_crdt_pilot.py vsi /path/to/VSI-Bench \
  datasets/vsi-patch-pilot-20261201/vsi --ids "$inv/vsi40-inputs.json" --frames 6
python3 scripts/prepare_spatial_crdt_pilot.py mario /path/to/MaRiO/parquet \
  datasets/spatial-crdt-v1-mario200/mario --ids "$inv/mario200-inputs.json" --normalize-answer
python3 evaluation/spatial_crdt_v4_step1/scripts/generate_rendered_gt_bench.py \
  --num-scenes 40 --seed 42 --output-dir datasets/spatial-crdt-v2-rendered40
```

用 `python3 scripts/hash_spatial_crdt_v4_inputs.py <manifest> --out <output>` 重算
有序图像与题面字段的哈希。图片编码器版本变化也会影响图片文件哈希。

本轮使用 Python 3.10、PyTorch 2.14.1、Transformers 5.20.2、xgrammar 0.1.29、
Pillow、NumPy、accelerate、tokenizers、jsonschema。图表使用 Matplotlib。共享后端以
HF 推理配合 xgrammar 掩码，每卡独立加载一个模型，每题串行对照并缓存完全相同的生成请求。未启动 vLLM 服务。分片记录环境版本、本地模型配置、代码及输入清单哈希。

```bash
task=$(mktemp -d /tmp/codex-icml2027-spatial-v4-XXXXXXXX)
touch "$task/.active"
export TMPDIR="$task" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export SPATIAL_V4_PYTHON=python3
export SPATIAL_V4_MODEL_ROOT=/path/to/Qwen3-VL-models
py="$SPATIAL_V4_PYTHON"
src=evaluation/spatial_crdt_v4_step1
out=results/spatial-crdt-v4-reproduction
mkdir -p "$out/logs"
PYTHONPATH="$src" "$py" -m unittest discover -s "$src/tests" -v
"$py" "$src/scripts/run_eval.py" --dataset synthetic --num-samples 30 --backend mock \
  --output-dir "$out/original-synthetic"
"$py" scripts/probe_spatial_crdt_v4.py --source "$src" --out "$out/protocol-probes.json"
"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
bash scripts/launch_spatial_crdt_v4_hf.sh "$out" "$task" all
```

服务器在物理 GPU 1–4 上运行；若本地设备编号不同，先检查空闲 RTX 4090 并调整 launcher 的 `gpus`。保持独立进程每个只可见一张卡、总计不超过四张。评测不会覆盖已存在分片。若中断，用新的输出路径和相同的 `--start/--end` 单独重跑失败分片；不要将不同源码产生的轨迹拼在一起。生产结果不会混入 `--partial` 的统计。

```bash
for spec in vsi40:40:4B rendered40:40:8B mario200:200:8B; do
  IFS=: read -r case_id n backbone <<< "$spec"
  "$py" scripts/summarize_spatial_crdt_v4.py "$out/$case_id" --source "$src" \
    --expected "$n" --tokenizer "$SPATIAL_V4_MODEL_ROOT/Qwen3-VL-${backbone}-Instruct/tokenizer.json" \
    --out "$out/$case_id-summary.json"
done
MPLCONFIGDIR="$task/matplotlib" "$py" scripts/plot_spatial_crdt_v4.py "$out"
```

若有原始 v3 轨迹，可在汇总时添加 `--v3 results/spatial-crdt-v3-20261201/${case_id}-grammar`，
只以匹配题 ID 和相同评测条件做历史配对。运行结束、进程退出后，移除该任务目录的 `.active`。
