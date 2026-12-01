# 复现 AIM 固定 T+G 补测

从项目根目录运行。沿用 [六组对照](spatial-crdt-v4-fair.md) 使用的 EgoTeam 2/3/4 机与 Rendered-GT 清单、Qwen3-VL-8B-Instruct BF16、torch/transformers，以及每张卡一个推理进程的设置。需安装 xgrammar 0.1.29、jsonschema、tokenizers、matplotlib。没有训练步骤。

~~~bash
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
task=$(mktemp -d /tmp/codex-icml2027-aim-tg-XXXXXXXX)
touch "$task/.active"
out=results/spatial-crdt-v4-aim-tg-reproduction
model=/path/to/Qwen3-VL-8B-Instruct
"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
AIM_TMP="$task" AIM_PY="$py" AIM_MODEL="$model" AIM_OUT="$out" \
  AIM_GPUS="0 1 2 3" bash scripts/launch_spatial_crdt_aim_tg.sh
PYTHONDONTWRITEBYTECODE=1 "$py" scripts/summarize_spatial_crdt_aim_tg.py --root "$out"
~~~

虚拟环境若缺 jsonschema，启动推理前将它安装到该环境或临时 grammar-env。不要在推理时把整个 /usr/lib/python3/dist-packages 插到 PYTHONPATH 前面，否则旧版 jinja2 会覆盖推理环境的版本。可用 AIM_CASES 选择子集，为每个子集分配一张空闲 GPU（最多 4 张）。每个子集独立落盘，已有子目录不会被覆盖；评测结束后移除临时目录的 .active 标记。汇总需要四个完整子集及上轮的 summary.json、per-question.tsv 和各子集 config.json；可用 --prior 指定路径。

[补测报告](../results/spatial-crdt-v4-aim-tg-20261201/report.md) 记录作者协议、适配区别、逐题比较和通信成本。这里只依赖自己的适配代码，无需安装作者仓库。
