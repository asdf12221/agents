# SpatialCRDT v4 Step 2 复现

在项目根目录执行。运行的是 [原包副本](../evaluation/spatial_crdt_v4_step2/)，ZIP SHA-256 为
`728a2d4a6033327da804648b31fe753130209cb953fb8a88c5451dcd03219736`。原包 README 使用旧版文案，评测请使用下面的入口。

数据、模型、预处理和有序题 ID 沿用 [Step 1](spatial-crdt-v4-step1.md)。本轮重新计算全部题面字段和有序 RGB 的哈希，与 Step 1 发布清单逐字节相同。复现时先按 Step 1 的命令准备好本地冻结的 VSI-Bench 40、Rendered-GT 40 和 MaRiO 200 清单；用本轮发布的 `*-inputs.json` 校验图像和题序。

```bash
task=$(mktemp -d /tmp/codex-icml2027-spatial-v4s2-XXXXXXXX)
touch "$task/.active"
export TMPDIR="$task" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export SPATIAL_V4_PYTHON=python3
export SPATIAL_V4_MODEL_ROOT=/path/to/Qwen3-VL-models
export SPATIAL_V4_GPU_IDS="1 2 3 4"   # 替换为四张空闲 RTX 4090 的物理编号
py="$SPATIAL_V4_PYTHON"
src=evaluation/spatial_crdt_v4_step2
out=results/spatial-crdt-v4-step2-reproduction
base=results/spatial-crdt-v4-step1-20261201
mkdir -p "$out/logs"

PYTHONPATH="$src" "$py" -m unittest discover -s "$src/tests" -v
"$py" "$src/scripts/run_eval.py" --dataset synthetic --num-samples 30 --backend mock \
  --output-dir "$out/original-synthetic"
"$py" scripts/probe_spatial_crdt_v4_step2.py --source "$src" --out "$out/protocol-probes.json"
"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
bash scripts/launch_spatial_crdt_v4_step2_hf.sh "$out" "$task" all

for spec in vsi40:40:4B rendered40:40:8B mario200:200:8B; do
  IFS=: read -r case_id n backbone <<< "$spec"
  "$py" scripts/summarize_spatial_crdt_v4_step2.py "$out/$case_id" --source "$src" \
    --expected "$n" --tokenizer "$SPATIAL_V4_MODEL_ROOT/Qwen3-VL-${backbone}-Instruct/tokenizer.json" \
    --step1 "$base/$case_id-summary.json" --out "$out/$case_id-summary.json"
done
MPLCONFIGDIR="$task/matplotlib" "$py" scripts/report_spatial_crdt_v4_step2.py "$out"
```

HF + xgrammar，每进程只见一张 RTX 4090。默认每卡最多批量 4、允许 8 个待调度样本。VSI 跑 5 条件、Rendered-GT 跑 8 条件，MaRiO 跑 6 条件。
每次调用只在本题内复用逐字相同的生成请求。若分片中断，以新输出目录和同样的 `--start` / `--end` 单独重跑；不要混合源码、提示或后端配置不同的轨迹。不同路径会改变清单本身的哈希；汇总器会严格核对历史配对的清单哈希。若路径变了，经逐题输入清单核验后，在本地相同路径布局上先重跑 Step 1 再配对。任务进程退出后再移除该目录的 `.active` 标记。

公开结果包含脱敏的逐题评分、审计计数、配置和图表。原始提示、模型回答和 RGB 不上传。
