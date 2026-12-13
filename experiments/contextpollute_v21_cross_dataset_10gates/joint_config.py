"""Two-stage screening. Import the tested v20 kernels without modifying old results."""
from pathlib import Path
from stopping import N,STAGES,RULE,VIEWS
import sys, json
HERE=Path(__file__).resolve().parent
V20=HERE.parent/"contextpollute_v20_nod3_19routes"
sys.path.insert(0,str(V20))
from suite_config import MODELS, DATA, LIMIT, V3, V19, digest, rows, save
from mt_protocol import CATS as ALL_CATS
CATS=ALL_CATS[:2]
assert CATS==("multi_turn_base","multi_turn_long_context")
ROOT=Path("results/contextpollute_v21_joint/early_stop")
def signature(model,data,arms,n,limit):
    files=[Path(data),Path(model)/"config.json",Path(model)/"tokenizer_config.json",
           V20/"kv_geometry_core.py",V20/"run_v20_nod3_eval.py",V20/"suite_config.py",
           HERE/"joint_config.py",HERE/"stopping.py",HERE/"run_v21_10gates_eval.py",HERE/"cross_dataset_gates_core.py",
           V3/"run_contextpollute_gated_eval.py",V3/"run_contextpollute_dual_gate_probe.py"]
    return dict(model=str(model),arms=list(arms),n_shards=n,limit=limit,actuator="d5_neg4096",
                inputs={f.name:digest(f) for f in files},smoke=False)

def order_digest():
    return digest(ROOT/"order.json")

def init_order(data):
    import secrets
    p=ROOT/"order.json"
    if not p.exists():
        if (ROOT/"protocol.json").exists() or any(ROOT.glob("*/ood/stage*")):
            raise ValueError("Prior permutation missing")
        ids=[r["id"] for r in data]
        secrets.SystemRandom().shuffle(ids)
        save(p,ids)
    ordered(data)

def ordered(data):
    idx={r["id"]:r for r in data}
    ids=json.loads((ROOT/"order.json").read_text())
    if len(ids)!=N or len(idx)!=N or len(data)!=N or set(ids)!=set(idx):
        raise ValueError("Frozen OOD permutation mismatch")
    return [idx[k] for k in ids]

def batch(data,end):
    i=STAGES.index(end)
    return ordered(data)[STAGES[i-1] if i else 0:end]

def wave_config(cfg,end):
    if end:
        cfg.update(stage_end=end,order_sha256=order_digest())
    return cfg
