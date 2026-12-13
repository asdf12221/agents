"""Read-only monitor. Run from the repository root."""
import fcntl
import json
from gpu_slots import available
from mt_protocol import ARMS,CATS,ROOT,WED,records


def locked(path):
    if not path.is_file():
        return False
    with path.open() as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    state="verified" if (ROOT/"verified.json").exists() else "active" if locked(ROOT/"queue.lock") else "inactive"
    print("BFCL MT",state,"probe",("validated" if (ROOT/"probe.json").exists() else "available" if WED.is_file() else "pending"))
    print("free MiB",available(),"minimum",22600)
    n=graded=0
    for mode in ARMS:
        dest=ROOT/mode
        counts=[]
        for cat in CATS:
            try:
                k=len(records(dest,cat))
                n+=k
                counts.append(k)
            except json.JSONDecodeError:
                counts.append("mid-write, recheck")
            except Exception as e:
                counts.append(str(e))
        ok=dest/"verified.json"
        detail="pending"
        if ok.is_file():
            v=json.loads(ok.read_text())
            detail=str(v["correct"])+"/800 passed"
            graded+=v["n"]
        elif (dest/"trace.jsonl").is_file():
            with (dest/"trace.jsonl").open() as f:
                detail=str(sum(1 for s in f if s.strip()))+" requests"
        print(mode,counts,detail)
    print("unique generated",n,"/ 3200, graded arms cover",graded,"/ 3200")
    q=ROOT/"queue.log"
    if q.is_file():
        for s in q.read_text().splitlines()[-4:]:
            print(s)


if __name__=="__main__":
    main()
