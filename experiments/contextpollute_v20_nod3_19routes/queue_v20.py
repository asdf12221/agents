"""v20 only. Use the same physical GPU locks as the other running versions."""
import fcntl,signal,sys,os,subprocess as sp
from suite_config import MODELS,ROOT,DATA,HERE,LIMIT,MT_ARMS,save,rows,digest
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
        log("START v20",stage,"GPUs",GPUS)
        data=rows(DATA)
        if len(data)!=600 or len({r["id"] for r in data})!=600 or len({r["provenance"]["seed_id"] for r in data})!=328:
            raise ValueError("Invalid OOD dataset")
        if stage in ("all","ood"):
            files=[DATA,HERE/"kv_geometry_core.py",HERE/"suite_config.py",HERE/"run_v20_nod3_eval.py"]
            freeze(ROOT/"protocol.json",dict(models=MODELS,n_methods=19,limit=LIMIT,n_shards=4,
                hashes={f.name:digest(f) for f in files}))
            tasks=[]
            for i in range(4):
                for tag,m in MODELS.items():
                    folder=ROOT/tag/"ood"
                    path=folder/f"shards/ood600.shard{i}.jsonl"
                    existing=len(rows(path)) if path.exists() else 0
                    if existing==300:
                        continue
                    cmd=GPU+[HERE/"run_v20_nod3_eval.py","--model",m,"--data",DATA,"--out",path,
                        "--arms","all","--views","polluted,clean","--resume","--offload-base-kv",
                        "--num-shards","4","--shard-idx",str(i),"--max-length","0","--max-new-tokens",str(LIMIT)]
                    tasks.append((f"v20.{tag}.{i}",cmd,folder/f"logs/shard{i}.log",{}))
            schedule(tasks)
            for tag in MODELS:
                cpu(HERE/"validate_ood.py",tag)
            log("PASS 48000 ContextPollute scores")
        if stage in ("all","mt"):
            cpu(HERE/"queue_mt.py")
        if stage=="all":
            paths=[ROOT/tag/k/"verified.json" for tag in MODELS for k in ("ood","bfcl")]
            save(ROOT/"verified.json",dict(ood_scores=48000,bfcl_dialogs=6400,
                reports={str(p.relative_to(ROOT)):digest(p) for p in paths}))
        log("COMPLETE",stage)

if __name__=="__main__":
    main()
