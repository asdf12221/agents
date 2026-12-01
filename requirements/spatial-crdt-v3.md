# SpatialCRDT v3 复现

从 `本仓库根目录` 执行。原包在
`/path/to/spatial_crdt_v3.zip`，SHA-256
`452c8cc6286915723c878224627d923abfbb9c11f71a582f0a8c0477b351953a`。
修订源码放在 `evaluation/spatial_crdt_v3_fixed/`。冻结清单沿用 v2，实际运行的清单、
Python/VLM 后端、包源码、模型配置及位姿产物哈希记录在分片的 `config.json`。

```bash
task=$(mktemp -d /tmp/codex-icml2027-spatial-v3-XXXXXXXX)
touch "$task/.active"
export TMPDIR="$task" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
py=python3
export SPATIAL_V3_PYTHON="$py"
out=results/<new-campaign>
zip=/path/to/spatial_crdt_v3.zip
mkdir -p "$out/logs"
unzip -q "$zip" -d "$task"
original="$task/research/spatial-crdt"
fixed=evaluation/spatial_crdt_v3_fixed
PYTHONPATH="$original" "$py" -m unittest discover -s "$original/tests" -v
PYTHONPATH="$fixed" "$py" -m unittest discover -s "$fixed/tests" -v
"$py" "$original/scripts/run_eval.py" --dataset synthetic --num-samples 30 --backend mock \
  --output-dir "$out/original-synthetic"
```

模型使用已有 Qwen3-VL-8B-Instruct 与 4B-Instruct 权重；HF + xgrammar，每个进程
只可见一张 4090。Python 3.10、PyTorch 2.14.1、Transformers 5.20.2、xgrammar 0.1.29。
本轮复用 v2 的隔离 xgrammar 安装；可用 `"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29` 重建。
VGGT 从作者代码本地副本（本轮 HEAD `123e7b9b3dd8ca9d292ab71d84bd44b486827aaa`）和本地 safetensors 读取，无网络调用。位姿缓存通过图像 SHA-256 核对，
强门槛复用 `scripts/run_spatial_camera_pilot.py` 的正反序稳定性和 SIFT 几何验算，与原包默认的深度置信度门槛不同。

```bash
vgsrc=/path/to/vggt
vgweights=/path/to/VGGT-1B/model.safetensors
render=datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl
mario=datasets/spatial-crdt-v1-mario200/mario/samples.jsonl
common=(--vggt-source "$vgsrc" --vggt-weights "$vgweights")
CUDA_VISIBLE_DEVICES=1 "$py" scripts/run_spatial_camera_pilot.py extract "${common[@]}" \
  --data "$render" --limit 40 --output "$out/pose-render40" >"$out/logs/pose-render40.log" 2>&1 &
pose_pids=("$!")
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$((i+2)) "$py" scripts/run_spatial_camera_pilot.py extract "${common[@]}" \
    --data "$mario" --limit 200 --shard "$i" --shards 3 --output "$out/pose-mario200" \
    >"$out/logs/pose-mario200-$i.log" 2>&1 &
  pose_pids+=("$!")
done
for pose_pid in "${pose_pids[@]}"; do wait "$pose_pid"; done
"$py" scripts/spatial_crdt_v3_geometry.py --source "$fixed" --dataset rendered_gt \
  --manifest "$render" --pose-dir "$out/pose-render40/vg" --out "$out/render40-pose.json"
"$py" scripts/spatial_crdt_v3_geometry.py --source "$fixed" --dataset mario \
  --manifest "$mario" --pose-dir "$out/pose-mario200/vg" --out "$out/mario200-pose.json"

export SPATIAL_V3_MODEL_ROOT=/path/to/Qwen-models
bash scripts/launch_spatial_crdt_v3_hf.sh "$out" "$task/grammar-env" 1 2 3 4
```

最后四个参数是四张空闲的物理 4090 编号，先用 `nvidia-smi` 核对。模型加载进程不会
和本任务的位姿提取阶段叠加。每张卡独立运行渲染 10 题、VSI 10 题、MaRiO 50 题；
每题在各位姿条件下复用相同图片、相同首轮 Patch 请求和相同原始输出。基线只在 `none`
条件运行。渲染上运行 `none / gt_oracle / identity / vggt_raw / vggt_gated`，
MaRiO 运行 `none / vggt_gated`，VSI 运行 `none` 的三组 CRDT。全部采用离散 Patch。
`gt_oracle` 仅限渲染集，其角色是相机位姿的理想对照。真实图片位姿不假设公制尺度。

```bash
# 若拥有 v2 的逐题轨迹，可用 --v2 添加历史配对
for case_n in rendered40:40 vsi40:40 mario200:200; do
  case_id="${case_n%:*}"
  n="${case_n#*:}"
  python3 scripts/summarize_spatial_crdt_v3.py "$out/$case_id-grammar" --source "$fixed" \
    --expected "$n" --out "$out/$case_id-summary.json"
done
```

系统 Python 的 `jsonschema` 用于独立复核完整 Patch schema。只有同题、同条件才用
配对检验。VSI 的 v2 无本地语法约束，与当前版比较只能作为历史对照。
完成所有运行并确认 GPU worker 已退出后，将本轮 `.active` 标记移除。

可选的论文图和逻辑载荷统计：

```bash
MPLCONFIGDIR="$task/matplotlib" "$py" scripts/plot_spatial_crdt_v3_geometry.py "$out"
MPLCONFIGDIR="$task/matplotlib" "$py" scripts/analyze_spatial_crdt_v3_payload.py "$out/mario200-grammar" \
  --source "$fixed" --expected-n 200 --output "$out" \
  --tokenizer $SPATIAL_V3_MODEL_ROOT/Qwen3-VL-8B-Instruct/tokenizer.json
```

载荷脚本离线复现完整阶段、严格核对提示与选项。集中式 VGGT 另记对等 RGB 代价（假设几何服务位于主节点），不把只统计 Patch 的量当作总带宽。

原 ZIP 仅用于对照，修订版已包含在本仓库。仓库不分发数据图像、模型权重或包含题目原文的推理日志。逐题 ID、标签、分片配置和输入哈希随报告发布。数据准备参见 [MaRiO](../datasets/spatial-crdt-v1-mario200/SOURCES.md)、[VSI-Bench](../datasets/vsi-patch-pilot-20261201/SOURCES.md) 和 [Rendered-GT](../datasets/spatial-crdt-v2-rendered40/SOURCES.md)。评测依赖 jsonschema；作图依赖 Matplotlib；位姿提取依赖 VGGT、OpenCV、safetensors、NumPy；Qwen 推理依赖 PyTorch、Transformers、Pillow、accelerate、xgrammar。
