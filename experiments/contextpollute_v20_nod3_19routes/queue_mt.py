"""Official BFCL v4 trajectories, four categories per arm, paired by scenario."""
from suite_config import HERE,V19,ROOT,MODELS,MT_ARMS,rows,digest,save
import os,sys,subprocess as sp,signal
from gpu_slots import schedule,log
from mt_inputs import freeze
from mt_protocol import check_arm,check_category,CATS
from mt_report import paired,SEED,B
from run_v20_mt import registry
import numpy as np


def report(tag):
    root=ROOT/tag/"bfcl"
    result=dict(model=registry(tag),arms={},comparisons={},n=3200,replicates=B,clusters=200)
    idx=np.random.default_rng(SEED).integers(0,200,size=(B,200))
    for arm in MT_ARMS:
        dest=root/arm
        summary=check_arm(dest,arm)
        ok=[]
        for c in CATS:
            _,failed=check_category(dest,c)
            ok.append([int(f"{c}_{i}" not in failed) for i in range(200)])
        scores=np.asarray(ok,dtype=np.int8)
        if int(scores.sum())!=summary["correct"]:
            raise ValueError("Official score mismatch")
        summary["base_and_long"]=dict(n=400,correct=int(scores[:2].sum()),accuracy_pct=float(100*scores[:2].mean()))
        result["arms"][arm]=summary
        if arm=="vanilla":
            baseline=scores
        else:
            delta=scores-baseline
            result["comparisons"][arm]=dict(full=paired(delta,idx),base_and_long=paired(delta[:2],idx),
                  categories={c:paired(delta[i],idx) for i,c in enumerate(CATS)})
    save(root/"verified.json",result)


def stop(*args):
    raise SystemExit(130)


def main():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    import json
    official=json.loads(sp.check_output([os.environ["BFCL_PYTHON"],V19/"mt_inputs.py"],text=True))
    sources=[HERE/f for f in ("suite_config.py","kv_geometry_core.py","serve_v20_bfcl_mt.py","bfcl_v20.py","run_v20_mt.py")]
    sources+=[V19/"mt_protocol.py",V19/"mt_report.py"]
    freeze(ROOT/"mt_protocol.json",dict(official=official,models=MODELS,methods=MT_ARMS,
           files={x.name:digest(x) for x in sources},max_new_tokens=256))
    for tag in MODELS:
        tasks=[]
        for arm in MT_ARMS:
            dest=ROOT/tag/"bfcl"/arm
            if (dest/"verified.json").is_file():
                check_arm(dest,arm)
                continue
            tasks.append((f"v20.bfcl.{tag}.{arm}",[sys.executable,"-u",HERE/"run_v20_mt.py",tag,arm],
                          dest/"logs/arm.log",{}))
        schedule(tasks)
        report(tag)
        log("Verified BFCL",tag,"3200 dialogs")

if __name__=="__main__":
    main()
