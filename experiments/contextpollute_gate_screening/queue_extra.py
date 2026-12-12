"""Run the five localization-only additions beside the original locked queue."""
import fcntl
import os
import signal
import time
from queue_localization import GPU,cpu,log,schedule,stop
from screen_data import OUT,HERE,load_data,save

ROOT=OUT/"extra_routes"


def main():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from extra_worker import signature,read_label,label_path,label_iter,read_screen,frozen,SHARDS,ARMS
        val,test=load_data()
        contract=signature()
        log("START extra first-stage localization",ARMS,"no generation")
        script=HERE/"extra_worker.py"
        def task(stage,i):
            name=f"extra.{stage}.{i}"
            return (name,GPU+[script,stage,"--shard",str(i)],ROOT/"logs"/(name+".log"),{})
        todo=[]
        for i in range(SHARDS):
            missing=False
            for j,r,v in label_iter(val,i):
                if label_path(j).exists():
                    read_label(j,r,v,contract)
                else:
                    missing=True
            if missing:
                todo.append(task("label",i))
        schedule(todo)
        if not (ROOT/"fit.json").is_file():
            log("Fitting source-only R3 gate")
            cpu(script,"fit")
        frozen(contract)
        todo=[task("screen",i) for i in range(SHARDS) if len(read_screen(test,i,contract,False))<300]
        schedule(todo)
        while not (OUT/"verified.json").is_file():
            log("WAIT for primary localization scores and paired baselines")
            time.sleep(60)
        cpu(HERE/"score_extra.py")
        log("COMPLETE five extra routes, no generation")


if __name__=="__main__":
    main()
