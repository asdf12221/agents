"""Read-only progress for first-stage localization, ignoring every generation directory."""
from pathlib import Path
import fcntl
import json
import subprocess
from datetime import datetime

ROOT=Path("results/contextpollute_gate_screening_qwen8b")


def tail(path):
    if not path.is_file():
        return "pending"
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-4096))
        lines=f.read().decode("utf8",errors="replace").splitlines()
    return lines[-1][-220:] if lines else "pending"


def running(root=ROOT):
    if not (root/"queue.lock").is_file():
        return False
    with (root/"queue.lock").open() as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    print(datetime.now().astimezone().isoformat(timespec="seconds"),"localization ONLY")
    print("dispatcher", "active" if running() else "inactive",tail(ROOT/"queue.log"))
    try:
        gpu=subprocess.check_output(["nvidia-smi","-i","0,1,2,3","--query-gpu=index,memory.free","--format=csv,noheader"],text=True)
        print("GPU free", " | ".join(gpu.splitlines()))
    except (OSError,subprocess.CalledProcessError):
        pass
    for label,file,log in [("WED","probe/dual_gate_bundle.pt","fit_wed"),("R11","r11_calibration.json","r11")]:
        print(label,"artifact present" if (ROOT/file).is_file() else tail(ROOT/"logs"/(log+".log")))
    seen=set()
    invalid=0
    sizes=[]
    for i in range(4):
        f=ROOT/f"shards/locator.{i}.jsonl"
        before=len(seen)
        if f.is_file():
            with f.open() as lines:
                for line in lines:
                    try:
                        r=json.loads(line)
                        k=r["sample_id"],r["view"]
                        if k in seen or k[1] not in ("clean","polluted") or r["prefill_calls"]!=1 or r["generated_tokens"]!=0:
                            invalid+=1
                        seen.add(k)
                    except (KeyError,ValueError,TypeError):
                        invalid+=1
        sizes.append(len(seen)-before)
    pairs=sum(v=="clean" and (sid,"polluted") in seen for sid,v in seen)
    print(f"OOD {len(seen)}/1200  paired={pairs}/600  shards={sizes}  invalid={invalid}")
    print("verified",(ROOT/"verified.json").exists(),"second-stage generation disabled")


    root=ROOT/"extra_routes"
    if root.exists():
        labels=len(list((root/"val").glob("*.pt")))
        sizes=[]
        for i in range(4):
            p=root/"shards"/f"extra.{i}.jsonl"
            sizes.append(sum(1 for line in p.open() if line.strip()) if p.is_file() else 0)
        print("R3/4/6/9/10", "active" if running(root) else "inactive",
              "source views",str(labels)+"/400","fit",(root/"fit.json").is_file(),
              "OOD",str(sum(sizes))+"/1200",sizes,"verified",(root/"verified.json").is_file())
        print(tail(root/"queue.log"))


if __name__=="__main__":
    main()
