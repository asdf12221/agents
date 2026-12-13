"""v20 + v21 funnel. Use the same physical GPU locks as the other running versions."""
import fcntl,signal,sys,os,subprocess as sp
from joint_config import MODELS,ROOT,DATA,HERE,V20,V19,LIMIT,STAGES,N,init_order,batch,order_digest,RULE,save,rows,digest,json
from selection import lock_selection
from audit_mt import check_arm,summarize
from gpu_slots import schedule,log,GPUS,MAX_WORKERS
from mt_inputs import freeze
PY=sys.executable
GPU=[PY,"-u","-c",'import os,sys,runpy,torch;torch.cuda.set_per_process_memory_fraction(.90,0);sys.argv.pop(0);sys.path.insert(0,os.path.dirname(sys.argv[0]));runpy.run_path(sys.argv[0],run_name="__main__")']

def cpu(*args):
    sp.run([PY,"-u",*map(str,args)],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))

def shutdown(*args):
    raise SystemExit(130)

def main():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,shutdown)
    if GPUS!=(0,1,2,3) or MAX_WORKERS!=4:
        raise RuntimeError("Check configured GPU pool")
    stage=sys.argv[1]
    if stage not in ("ood","mt","all"):
        raise ValueError(stage)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log("START v20 + v21",stage,"GPUs",GPUS)
        data=rows(DATA)
        if len(data)!=600 or len({r["id"] for r in data})!=600 or len({r["provenance"]["seed_id"] for r in data})!=328:
            raise ValueError("Invalid OOD dataset")
        files=[DATA,*sorted(HERE.glob("*.py")),V20/"kv_geometry_core.py",V20/"suite_config.py",V20/"run_v20_nod3_eval.py",V20/"serve_v20_bfcl_mt.py",V19/"mt_protocol.py",V19/"mt_report.py"]
        init_order(data)
        freeze(ROOT/"protocol.json",dict(models=MODELS,n_methods=29,limit=LIMIT,n_shards=4,
              hashes={f.name:digest(f) for f in files},early_stop=RULE,order_sha256=order_digest()))
        if stage in ("all","ood"):
            # A decision is global to one model. Never eliminate using a single GPU's prefix.
            active={tag:"all" for tag in MODELS}
            for end in STAGES:
                tasks=[]
                part=batch(data,end)
                for i in range(4):
                    for tag,m in MODELS.items():
                        folder=ROOT/tag/"ood"/f"stage{end}"
                        path=folder/f"shards/ood600.shard{i}.jsonl"
                        existing=len(rows(path)) if path.exists() else 0
                        if existing==2*len(part[i::4]):
                            continue
                        cmd=GPU+[HERE/"run_v21_10gates_eval.py","--model",m,"--data",DATA,"--out",path,
                            "--arms",active[tag],"--views","polluted,clean","--resume","--offload-base-kv",
                            "--num-shards","4","--shard-idx",str(i),"--stage-end",str(end),
                            "--max-length","0","--max-new-tokens",str(LIMIT)]
                        tasks.append((f"joint.{end}.{tag}.{i}",cmd,folder/f"logs/shard{i}.log",{}))
                log("SCREEN",end,"tasks",len(tasks))
                schedule(tasks)
                for tag in MODELS:
                    cpu(HERE/"verify_ood.py",tag,end)
                    if end!=N:
                        decision=json.loads((ROOT/tag/f"ood/stage{end}/decision.json").read_text())
                        active[tag]=",".join(decision["keep"])
        else:
            for tag in MODELS:
                cpu(HERE/"verify_ood.py",tag,N)
        plans=lock_selection()
        log("SEALED", {tag:plan["arms"] for tag,plan in plans.items()})
        if stage in ("all","mt"):
            meta=json.loads(sp.check_output([os.environ["BFCL_PYTHON"],HERE/"prepare_mt.py"],text=True))
            freeze(ROOT/"bfcl_protocol.json",dict(official=meta,selection_sha256=digest(ROOT/"selection.json"),
                  models=MODELS,max_new_tokens=LIMIT))
            table=["model,method,base_pct,long_pct,base_gain_pp,long_gain_pp,base_trigger_pct,long_trigger_pct,gap_trigger_pp"]
            for tag,plan in plans.items():
                tasks=[]
                for arm in plan["arms"]:
                    dest=ROOT/tag/"bfcl"/arm
                    if (dest/"verified.json").exists():
                        check_arm(dest,arm)
                        continue
                    tasks.append((f"joint.bfcl.{tag}.{arm}",[PY,"-u",HERE/"run_joint_mt.py",tag,arm],
                                 dest/"logs/arm.log",{}))
                schedule(tasks)
                res=summarize(tag,plan["arms"],meta)
                for arm,report in res["arms"].items():
                    a,b=report["categories"].values()
                    ca,cb=[res["paired"][arm]["all"][c] for c in report["categories"]]
                    table.append(",".join(map(str,[tag,arm,a["accuracy_pct"],b["accuracy_pct"],ca["delta_pp"],
                      cb["delta_pp"],a["trigger_pct"],b["trigger_pct"],report["long_minus_base_trigger_pp"]])))
                log("Verified",tag,len(plan["arms"])*400,"BFCL dialogs")
            (ROOT/"bfcl_main.csv").write_text("\n".join(table)+"\n")
            paths=[ROOT/tag/k/"verified.json" for tag in MODELS for k in ("ood","bfcl")]
            paths+=[ROOT/k for k in ["protocol.json","selection.json","bfcl_protocol.json","order.json","clean_safe.csv","early_stopped.csv","bfcl_main.csv"]]
            total=sum(p["scores"] for p in plans.values())
            save(ROOT/"verified.json",dict(ood_scores=total,skipped_ood_scores=72000-total,bfcl_dialogs=sum(len(x["arms"])*400 for x in plans.values()),
                reports={str(p.relative_to(ROOT)):digest(p) for p in paths}))
        log("COMPLETE",stage)

if __name__=="__main__":
    main()
