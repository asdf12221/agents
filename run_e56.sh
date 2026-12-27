#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}"
root="${RESOURCE_ROOT:-$HOME/icml2027/projects/steering-agent}"
model="${MODEL:-qwen3_1.7b}"
batch="${BATCH:-pilot}"
seed="${SEED:-42}"
work="${WORK:-outputs/e56}"
pool="${POOL:-$work/pool}"
raw="${RAW:-$work/raw}"
stage="${STAGE:-run}"
out="${OUT:-$work/results/$model-$batch-s$seed}"
case "$stage" in
  run|build|download) ;;
  *) echo "STAGE must be run, build or download" >&2; exit 2 ;;
esac
if [[ "$stage" = download || ( ! -f "$pool/manifest.json" && ! -f "$raw/sources.json" ) || ( "$stage" = build && ! -f "$raw/sources.json" ) ]]; then
  src=(--raw "$raw" --workers "${WORKERS:-4}")
  [[ -z "${NEMOTRON:-}" ]] || src+=(--nemotron "$NEMOTRON")
  [[ -z "${APIGEN:-}" ]] || src+=(--apigen "$APIGEN")
  "$py" -m experiments.e56.sources "${src[@]}"
fi
if [[ "$stage" = download ]]; then exit 0; fi
if [[ "$stage" = build || ! -f "$pool/manifest.json" ]]; then
  "$py" -m experiments.e56.build --cp "$root/third_party/Contextpollute/data" \
    --raw "$raw" --out "$pool"
fi
if [[ "$stage" = build ]]; then exit 0; fi
exec "$py" -m experiments.e56.run --root "$root" --model "$model" \
  --pool "$pool" --work "$work" --out "$out" --batch "$batch" --seed "$seed" --resume "$@"
