"""CPU-only isolated regression tests for coverage, pairing, trace and scoring checks."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from mt_protocol import ARMS,CATS,records,save,check_category
from mt_report import build,render


def dump(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def must_fail(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Invalid fixture accepted")


def check(root):
    save(root/"protocol.json",dict(arms=list(ARMS),data=dict.fromkeys(CATS,200)))
    save(root/"probe.json",{"fixture":True})
    for j,mode in enumerate(ARMS):
        dest=root/mode
        dump(dest/"trace.jsonl",[{"mode":mode,"triggered":int(j>0)}]*3336)
        for cat in CATS:
            ids=[f"{cat}_{i}" for i in range(200)]
            miss=[ids[0],ids[1]] if j==0 else [ids[2]]
            result=dest/"result"/f"BFCL_v4_{cat}_result.json"
            score=dest/"score"/f"BFCL_v4_{cat}_score.json"
            dump(result,[dict(id=id_,result=[[]]) for id_ in ids])
            dump(score,[dict(correct_count=200-len(miss),total_count=200)]+[dict(id=x) for x in miss])
    r=build(root)
    assert len(render(r))>250
    t=r["vs_vanilla"][ARMS[1]]["overall"]
    assert (t["wins"],t["losses"],t["ties"],t["delta_pp"])==(8,4,788,0.5)
    assert r["replay_vs_d5"]["ci95_pp"]==[0.,0.]
    assert r["arms"]["vanilla"]["correct"]==792
    dump(score,[dict(correct_count=198,total_count=200),dict(id=ids[1]),dict(id=ids[1])])
    must_fail(check_category,dest,cat)
    dump(result,[dict(id=ids[0],result=[])]*2)
    must_fail(records,dest,cat)
    dump(result,[dict(id=ids[0],result="Error during inference: transport")])
    must_fail(records,dest,cat)
    print("PASS: four-arm coverage, W/L and intervals, duplicate IDs, inference errors")


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
