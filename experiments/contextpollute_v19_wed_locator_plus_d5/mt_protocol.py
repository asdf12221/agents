"""Independent BFCL V4 Multi-Turn run. Only official test IDs and checker scores count."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
CATS=("multi_turn_base","multi_turn_long_context","multi_turn_miss_func","multi_turn_miss_param")
ARMS=("vanilla","wed_gate_soft_v","wed_gate_d5_neg4096","wed_gate_d5_replay")
MODEL=Path("models/Qwen3-8B")
ROOT=Path("results/contextpollute_v19_bfcl_multiturn_full_qwen8b")
WED=Path("results/contextpollute_gate_screening_qwen8b/probe/dual_gate_bundle.pt")
BFCL_ID="Qwen/Qwen3-8B-FC"


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".new")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def locate(root,cat,kind):
    if cat not in CATS or kind not in ("score","result"):
        raise ValueError("Unknown file type")
    matches=list((root/kind).rglob(f"BFCL_v4_{cat}_{kind}.json"))
    if len(matches)>1:
        raise ValueError(f"Ambiguous {cat} {kind} files")
    return matches[0] if matches else None


def records(root,cat,n=200):
    path=locate(root,cat,"result")
    rr=rows(path) if path else []
    ids={r["id"] for r in rr}
    if len(ids)!=len(rr) or not ids<={f"{cat}_{i}" for i in range(n)}:
        raise ValueError(f"Unexpected or duplicate {cat} IDs")
    errors=[r["id"] for r in rr if not isinstance(r.get("result"),list)
            or "Error during inference:" in str(r["result"])]
    if errors:
        raise ValueError(f"{cat} inference/transport error on {len(errors)} cases, first {errors[:5]}")
    return rr


def check_category(root,cat,n=200):
    rr=records(root,cat,n)
    ids={r["id"] for r in rr}
    if len(rr)!=n:
        raise ValueError(f"{cat} incomplete {len(rr)}/{n}")
    f=locate(root,cat,"score")
    if not f:
        raise FileNotFoundError(f"Missing official score for {cat}")
    header,*misses=rows(f)
    failed={r["id"] for r in misses}
    if header["total_count"]!=n or header["correct_count"]+len(misses)!=n or len(failed)!=len(misses) or not failed<=ids:
        raise ValueError(f"Official header/error list mismatch for {cat}")
    return dict(n=n,correct=n-len(failed),accuracy_pct=100*(n-len(failed))/n,
                result_sha256=digest(locate(root,cat,"result")),score_sha256=digest(f)),failed


def check_arm(dest,mode):
    summary={cat:check_category(dest,cat)[0] for cat in CATS}
    trace=rows(dest/"trace.jsonl")
    if len(trace)<800 or any(r["mode"]!=mode or r["triggered"] not in (0,1) for r in trace):
        raise ValueError("Missing or mixed inference trace")
    calls=sum(int(r["triggered"]) for r in trace)
    if mode=="vanilla" and calls:
        raise ValueError("Vanilla must never trigger")
    total=sum(r["correct"] for r in summary.values())
    report=dict(mode=mode,categories=summary,n=800,correct=total,accuracy_pct=100*total/800,
                requests=len(trace),triggered_requests=calls,trigger_pct=100*calls/len(trace))
    save(dest/"verified.json",report)
    return report
