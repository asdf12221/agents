# 复现 SpatialCRDT v4 六组对照

从项目根目录运行。使用冻结的 Qwen3-VL-8B-Instruct BF16、xgrammar 0.1.29、匹配的 torch/transformers（见各分片 config.json）。汇总需要 jsonschema、tokenizers，画图需 matplotlib。评测不依赖 vLLM 或训练，也不需要下载 Habitat 环境。

本文复现历史 v1 gate（其 A/B 门槛饱和至 1.0）。新实验见 [log-odds 门控与顺序审计](spatial-crdt-v4-protocol-audit.md)。

数据准备见 [EgoTeam 来源清单](../datasets/spatial-crdt-v4-egoteam-clips/SOURCES.md)、[EgoTeam 抽帧步骤](spatial-crdt-egoteam-clips.md)和 [Rendered-GT 来源清单](../datasets/spatial-crdt-v2-rendered40/SOURCES.md)。启动器默认读取这两处本地 manifest。代码与报告分发包不包含作者题目、视频、权重或图像；取得合法副本后按这些路径准备。模型位置可用 SPATIAL_FAIR_MODEL 设置。

~~~bash
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
task=$(mktemp -d /tmp/codex-icml2027-fair-baselines-XXXXXXXX)
touch "$task/.active"
out=results/spatial-crdt-v4-fair-reproduction
model=/path/to/Qwen3-VL-8B-Instruct
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR="$task"
"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
"$py" scripts/check_spatial_crdt_fair_controls.py
PYTHONPATH=evaluation/spatial_crdt_v4_step2 \
  "$py" -m unittest discover -s evaluation/spatial_crdt_v4_step2/tests -q
mkdir -p "$out"

# 复用已经登记的阈值；若另行校准，使用下面的命令替换 cp 并写入新 campaign。
cp results/spatial-crdt-v4-fair-baselines-20261201/commcp-qwen-calibration.json "$out/"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$task/grammar-env" "$py" scripts/calibrate_spatial_crdt_commcp_qwen.py \
#   --source evaluation/spatial_crdt_v4_step2 --model "$model" \
#   --fixture datasets/commcp-relevance/objects.tsv --out "$out/commcp-qwen-calibration.json" --legacy

SPATIAL_FAIR_TMP="$task" SPATIAL_FAIR_BASE="$out" SPATIAL_FAIR_MODEL="$model" \
  SPATIAL_FAIR_PY="$py" SPATIAL_FAIR_GPUS="0 1 2 3" SPATIAL_FAIR_LEGACY_GATE=1 bash scripts/launch_spatial_crdt_v4_fair.sh
"$py" scripts/summarize_spatial_crdt_v4_fair.py --root "$out"
MPLCONFIGDIR="$task/matplotlib" "$py" scripts/report_spatial_crdt_v4_fair.py "$out"
~~~

按需用 SPATIAL_FAIR_CASES 选子集；每个评测进程单独占一张 4090，不超过四张。支持 SPATIAL_FAIR_START、SPATIAL_FAIR_END（右开）和 SPATIAL_FAIR_SHARD 分片；避免覆盖已完成分片。在本机虚拟环境没有 jsonschema 的情况下，汇总使用系统包路径 PYTHONPATH=/usr/lib/python3/dist-packages（所校验的 schema 特性也受 Draft 7 支持）。任务结束后移除临时目录的 .active 标记。

六组与 Raw 诊断同时运行，Raw 需要在 LWW 与 CommCP 前面。Raw、LWW 和 Full 共享 Round-0 Patch；CommCP-style Gate 在本地按候选对象打分后再上传。几何外参关闭，最终回答使用相同 JSON 语法约束；NL 发言不施加 JSON。Qwen 分词器统计实际上传文本，图像传输使用原文件字节。参考协议及适配说明可见 [实验报告](../results/spatial-crdt-v4-fair-baselines-20261201/report.md) 和 [原 CommCP 复现记录](../results/commcp-20261201/report.md)。
