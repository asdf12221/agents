# 复现 v4 门控、到达顺序、几何复核审计

使用冻结 Qwen3-VL-8B-Instruct、原 v4 Step 2、离散方位 Patch 和 xgrammar 0.1.29。每进程仅见一张 RTX 4090，整次最多四张；无训练。模型/数据/旧轨迹格式见[六组对照](spatial-crdt-v4-fair.md)。先完成旧对照，保留本地每个分片的 `config.json`、`done.json` 和 `traces.jsonl`，才能重放同一批 Patch。若模型改用了另一条路径，需让两次运行记录的模型路径一致。

~~~bash
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
model=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-8B-Instruct
task=$(mktemp -d /tmp/codex-icml2027-v4-protocol-XXXXXXXX)
touch "$task/.active"
mkdir -p "$task/logs" "$task/downloads"
out=results/spatial-crdt-v4-protocol-reproduction
old=results/spatial-crdt-v4-fair-baselines-20261201
dev=datasets/spatial-crdt-v4-egoteam-clips
expansion=datasets/spatial-crdt-v4-egoteam-audit-expansion-reproduction
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1
"$py" -m pip install --no-deps --target "$task/grammar-env" xgrammar==0.1.29
PYTHONPATH="$task/grammar-env" "$py" scripts/check_spatial_crdt_v4_protocol_audit.py

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$task/grammar-env" HF_HUB_OFFLINE=1 "$py" \
  scripts/calibrate_spatial_crdt_commcp_qwen.py --source evaluation/spatial_crdt_v4_step2 \
  --model "$model" --fixture datasets/commcp-relevance/objects.tsv \
  --out "$out/commcp-logodds-calibration.json"

python3 scripts/prepare_spatial_crdt_v1_egoteam_pairs.py --qa "$dev/qa_json.zip" \
  --exclude-manifest "$dev/agents-4.jsonl" --cache "$task/downloads" \
  --output "$task/selected" --scenes 16
python3 scripts/prepare_spatial_crdt_egoteam_clips.py --manifest "$task/selected/views-4.jsonl" \
  --videos "$task/downloads" --out "$expansion"

export SPATIAL_AUDIT_TMP="$task" SPATIAL_AUDIT_BASE="$out" SPATIAL_AUDIT_OLD="$old"
export SPATIAL_AUDIT_PY="$py" SPATIAL_AUDIT_MODEL="$model" SPATIAL_AUDIT_EXPANSION="$expansion"
export SPATIAL_AUDIT_GPUS="0 1 2 3"
SPATIAL_AUDIT_PHASE=replay bash scripts/launch_spatial_crdt_v4_protocol_audit.sh
"$py" scripts/calibrate_spatial_crdt_commcp_domain.py --dev-run "$out/replay/egoteam-4" \
  --fixture-calibration "$out/commcp-logodds-calibration.json" \
  --out "$out/commcp-egoteam-dev-calibration.json"
SPATIAL_AUDIT_PHASE=expansion bash scripts/launch_spatial_crdt_v4_protocol_audit.sh
SPATIAL_AUDIT_PHASE=domain-gate bash scripts/launch_spatial_crdt_v4_protocol_audit.sh
"$py" scripts/summarize_spatial_crdt_v4_protocol_audit.py --root "$out" --old "$old" \
  --expansion-manifest "$expansion/agents-4.jsonl" --tokenizer "$model/tokenizer.json"
~~~

反序以同一个锚点、同样的图像和 Round-0 Patch 为前提。LWW 共用身份匹配结果，只改变接收顺序；序列化改变时调用末端模型，提示完全相同则复用同次运行的确定性解码结果。CRDT 比较两个顺序的状态哈希和末端场景代码。重新推理采用相同模型配置，但小批分组变化可造成少量答案差异；汇总保留与历史同提示的比对。

门控的 v1/v2 分数不可混用。v2 先按字母聚合单 token 变体的 logits，再计算 A–D 候选内的 one-vs-rest log-odds。默认的词对校准仅用于隔离数值修复；EgoTeam 校准用原四机 16 题的分数，将同题同标签去重，沿用预定的 A 0.60 / B 0.82 分位，不读取末端正确性。正式测试为 16 个不同场景的新 32 题。两个版本都是问答适配的 CommCP-style 策略，不给出保形覆盖保证。

严格复核仅在初审为 `FAILED_CONFLICT` 时启用原版调度器；否则跟 audit-only 一致。该策略不把 Agent 自报的遮挡视为独立的授权证据。通信计量使用同一 Qwen tokenizer，只统计上传消息；门控分类的本地计算和 Round-1 查询下行不记入上传量。

AIM-style T+G 与 NL Debate 仍使用原补测配置：两轮、每发言最多分别 512 / 256 个生成 token。前者包含节点和边的 JSON、只读每位队友最新消息；后者重放完整会话。二者不是同预算、同历史的场景图控制。详见 [AIM 补测](../results/spatial-crdt-v4-aim-tg-20261201/report.md)。
