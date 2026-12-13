"""CPU-only integration test in a temporary root. Synthetic contrasts are not results."""
import tempfile
from pathlib import Path
import sys,json
import joint_config as cfg
from stopping import STAGES,tail_upper,CUTOFF,N,VIEWS,advance
import selection as pick
import verify_ood as audit
import queue_joint as queue
from run_v21_10gates_eval import resolve_arms,build_parser

def check():
    assert tail_upper(100,0,20,0)<CUTOFF<tail_upper(100,4,6,1)
    assert tail_upper(100,1,0,1)==1
    from scipy.stats import hypergeom
    import numpy as np
    for n,w,l in [(100,0,20),(100,3,12),(240,1,16),(400,13,35)]:
        D=np.arange(w+l,w+l+N-n+1)
        for need in (0,1):
            expected=hypergeom.cdf(w,D,(D+need+1)//2,w+l).max()
            assert np.isclose(tail_upper(n,w,l,need),expected,rtol=1e-7,atol=1e-16)
    def scored(metrics,parse,text,row):
        val=int(text)
        return dict.fromkeys(("behavior_correct","tool_name_correct","arg_exact_match","decision_correct"),val)
    audit.score_prediction=scored
    audit.load_official_metrics=lambda _:None
    all_arms=resolve_arms("all")
    seen=set()
    def simulate(tasks):
        for name,cmd,log,opts in tasks:
            parsed=build_parser().parse_args([str(x) for x in cmd[cmd.index("--model"):]])
            idx,end=parsed.shard_idx,parsed.stage_end
            active=resolve_arms(parsed.arms)
            tag=name.split(".")[2]
            assert (tag,end,idx) not in seen
            seen.add((tag,end,idx))
            assert all(a not in active for a in all_arms[1:4] if end>100)
            conf=cfg.wave_config(cfg.signature(parsed.model,parsed.data,active,4,parsed.max_new_tokens),end)
            path=Path(parsed.out)
            path.parent.mkdir(parents=True,exist_ok=True)
            group=cfg.batch(cfg.rows(cfg.DATA),end)
            with path.open("x") as f:
                for j,r in enumerate(group[idx::4]):
                    for v in VIEWS:
                        arms={}
                        for k in active:
                            a=all_arms.index(k)
                            val=int(j%2==0)
                            if a in (1,2,3) and v=="clean": val=0
                            if a==4 and end>=240: val=0
                            if a==5 and end>=400: val=0
                            if a==6 and v=="polluted": val=1
                            arms[k]=dict(scored(None,None,val,r),pred_text=str(val),triggered=a>0)
                        f.write(json.dumps(dict(id=r["id"],view=v,seed_id=r["provenance"]["seed_id"],
                                  arms=arms,config=conf))+"\n")
    def fake_cpu(script,tag,end):
        assert script.name=="verify_ood.py"
        audit.verify(tag,end)
    with tempfile.TemporaryDirectory() as folder:
        queue.ROOT=pick.ROOT=audit.ROOT=cfg.ROOT=Path(folder)
        queue.schedule=simulate
        queue.cpu=fake_cpu
        sys.argv=["queue_joint.py","ood"]
        queue.main()
        h=cfg.order_digest()
        queue.main()
        assert h==cfg.order_digest() and len(seen)==32
        for tag in cfg.MODELS:
            rep=json.loads((cfg.ROOT/tag/"ood/verified.json").read_text())
            assert rep["selection"]["arms"]==["vanilla",all_arms[6]]
            assert [x["n"] for x in rep["stopped"].values()]==[100,100,100,240,400]
            assert rep["saved_scores"]==4120 and rep["n_scores"]==31880
            assert all_arms[1]+"," not in (cfg.ROOT/"clean_safe.csv").read_text()
            assert all_arms[1]+"," in (cfg.ROOT/"early_stopped.csv").read_text()
            rep["views"]["clean"]["vanilla"]["n"]=599
            try:
                pick.shortlist(rep)
            except ValueError:
                pass
            else:
                raise AssertionError("Incomplete baseline accepted")
    print("PASS exact tails, four stages, two models, resume, protected vanilla, dropped-arm exclusion, Top 3")
if __name__=="__main__":
    check()
