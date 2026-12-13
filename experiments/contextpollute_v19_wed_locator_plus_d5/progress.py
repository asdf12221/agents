"""Read only. Run at the project root on node01. No GPU reservation or model imports."""
from datetime import datetime
from pathlib import Path
import fcntl
import json
import subprocess

V17=Path("results/contextpollute_v17_d3_replace")
V18=Path("results/contextpollute_v18_all_routes")
V19=Path("results/contextpollute_v19_wed_d5")


def last(path):
    if not path.is_file():
        return "-"
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-8192))
        lines=f.read().decode("utf8",errors="replace").splitlines()
    return lines[-1][-190:] if lines else "-"


def owner(root):
    lock=root/"queue.lock"
    if not lock.is_file():
        return "no lock"
    with lock.open() as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            return "active"
        return "inactive"


def ood(label,path):
    sources=list((path/"shards").glob("ood600.shard*.jsonl"))
    merged=path/"ood600.jsonl"
    if not sources and merged.is_file():
        sources=[merged]
    views={"clean":set(),"polluted":set()}
    bad=0
    for source in sources:
        with source.open(encoding="utf8") as f:
            for line in f:
                try:
                    row=json.loads(line)
                    ids=views[row["view"]]
                    sid=row["sample_id"]
                    if sid in ids:
                        bad+=1
                    ids.add(sid)
                except (ValueError,KeyError,TypeError):
                    bad+=1
    n=sum(map(len,views.values()))
    verified=merged.is_file() and (path/"paired.json").is_file() and n==1200 and not bad
    print(f"{label:<18} {n:4d}/1200  pairs={len(views['polluted'] & views['clean']):3d}/600  invalid_or_duplicate={bad}  merged={verified}")


def bfcl(label,root,names):
    for name in names:
        arm=root/"bfcl_multiturn_qwen8b"/name
        score=arm/"verified.json"
        if not score.exists():
            status="pending validation" if arm.exists() else "pending"
        else:
            try:
                scores=json.loads(score.read_text())
                status=" | ".join(f"{k} {v['correct_count']}/{v['total_count']}" for k,v in scores.items())
            except (ValueError,KeyError):
                status="check score file"
        print(label,name,status)


def main():
    current=False
    if Path("results/contextpollute_gate_screening_qwen8b/queue.lock").is_file():
        import runpy
        runpy.run_path("experiments/contextpollute_gate_screening/status.py",run_name="__main__")
        current=True
    suite=Path("results/contextpollute_v19_ood_full_qwen8b")
    if (suite/"queue.lock").is_file():
        from mt_status import locked
        print("v19 ContextPollute OOD", "active" if locked(suite/"queue.lock") else "inactive",
              "probe",(suite/"probe.json").is_file(),"verified",(suite/"verified.json").is_file())
        ood("v19 full 5 arms",suite/"ood_qwen8b")
        print(last(suite/"queue.log"))
        current=True
    if Path("results/contextpollute_v19_bfcl_multiturn_full_qwen8b/queue.lock").is_file():
        from mt_status import main as multiturn
        multiturn()
        current=True
    if current:
        return
    print(datetime.now().astimezone().isoformat(timespec="seconds"))
    for label,root in [("v17/v18",V18),("v19",V19)]:
        print(label,owner(root),last(root/"queue.log"))
    try:
        gpu=subprocess.check_output(["nvidia-smi","-i","0,1,2,3","--query-gpu=index,memory.free","--format=csv,noheader"],text=True)
        print("GPU free", " | ".join(gpu.splitlines()))
    except (OSError,subprocess.CalledProcessError):
        print("GPU status unavailable")
    for label in ("r1_lazy_reverse","r2_attn_native","r3_voi"):
        ood(label,V17/(label+"_qwen8b"))
    print("R3 label shards",len(list((V17/"r3_voi_qwen8b/shards").glob("label.*.pt"))),"/4")
    for label in ("r4_r6_r10","r5_r7_r9","r8_r12_r13","r11"):
        ood(label,V18/(label+"_qwen8b"))
    print("v19 probe", "bundle present" if (V19/"probe/dual_gate_bundle.pt").exists() else last(V19/"logs/probe.log"))
    ood("v19 wed",V19/"ood_qwen8b")
    bfcl("v17",V17,["vanilla","r1_flip_replay","r2_attn_minus_entity","r3_voi_gate_replay"])
    bfcl("v18",V18,["vanilla","r1_flip_replay","r6_dual_track","r12_default_age_recall"])
    bfcl("v19",V19,["vanilla","wed_gate_soft_v","wed_gate_d5_neg4096","wed_gate_d5_replay"])


if __name__=="__main__":
    try:
        main()
    except BrokenPipeError:
        pass
