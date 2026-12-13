"""Full held-out No-D3 protocol."""
import hashlib
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
V3=HERE.parent/"contextpollute_dual_gate_v3"
V19=HERE.parent/"contextpollute_v19_wed_locator_plus_d5"
for d in (V19,V3):
    sys.path.append(str(d))
from mt_protocol import digest,rows,save
ROOT=Path("results/contextpollute_v20_nod3_19routes")
DATA=Path("third_party/Contextpollute/data/test_ood_600.jsonl")
MODELS={"qwen4b":"models/Qwen3-4B","hermes8b":"models/Hermes-3-Llama-3.1-8B"}
MT_ARMS=["vanilla","m2_freq_selective_rope","m15_scale_inv_phase_shift","m17_echo_triggered_loo"]
LIMIT=256

def signature(model,data,arms,n,limit):
    files=[Path(data),Path(model)/"config.json",Path(model)/"tokenizer_config.json",
           HERE/"kv_geometry_core.py",HERE/"run_v20_nod3_eval.py",HERE/"suite_config.py",
           V3/"run_contextpollute_gated_eval.py",V3/"run_contextpollute_dual_gate_probe.py"]
    return dict(model=str(model),arms=list(arms),n_shards=n,limit=limit,
                inputs={f.name:digest(f) for f in files},smoke=False)
