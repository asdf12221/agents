"""Reproducible stage runner from agents repository root. Dry run by default."""
from pathlib import Path
import argparse,os,sys,subprocess,json,shlex,hashlib
S=Path(__file__).resolve().parent
STAGES="extract a bc controls evidence internal mechanism fixed operators main recovery speed freeze confirm transfer report".split()


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stages",nargs="+",choices=STAGES)
    p.add_argument("--tag",default="qwen8b")
    p.add_argument("--model",type=Path,default=Path("models/Qwen3-8B"))
    p.add_argument("--root",type=Path,default=Path("results/story"))
    p.add_argument("--cache",type=Path)
    p.add_argument("--scores",type=Path)
    p.add_argument("--data",type=Path,default=Path("third_party/Contextpollute/data/test_ood_600.jsonl"))
    p.add_argument("--train",type=Path,default=Path("third_party/Contextpollute/data/val.jsonl"))
    p.add_argument("--epochs",type=int,default=140)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--alpha",type=int,choices=[1,5,10],default=10)
    p.add_argument("--limit",type=int,default=0,help="only affects generation and mechanism")
    p.add_argument("--with-pairs",action="store_true")
    p.add_argument("--physical",action="store_true")
    p.add_argument("--baseline",default="A6_Autoencoder")
    p.add_argument("--operator",default="orig_d5",choices=["orig_d5","nyquist","adaptive","nyq_adapt"])
    p.add_argument("--lock",type=Path)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    dest=a.root/a.tag
    scores=a.scores or dest/"A"
    cache=a.cache or Path(f"results/detector_v3_master_ablation_{a.tag}/v3_features_cache_{a.tag}.npz")
    os.environ.update(TRAIN_JSONL=str(a.train),TEST_JSONL=str(a.data))
    def call(script,*args):
        cmd=[sys.executable,str(S/(script+".py"))]+list(map(str,args))
        print(shlex.join(cmd),flush=True)
        if a.execute:
            dest.mkdir(parents=True,exist_ok=True)
            with (dest/"commands.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps({"cmd":cmd,"train":str(a.train),"test":str(a.data)}),file=f)
            subprocess.run(cmd,check=True)
    def fresh(path):
        if a.execute and path.exists(): raise FileExistsError(path)
    options=["--cache",cache,"--epochs",a.epochs,"--seeds",",".join(map(str,a.seeds))]
    controls=dest/"probes.jsonl"
    pair_cache=dest/"probes.npz"
    lock=a.lock or dest/"frozen.json"
    for step in a.stages:
        print("==",step,flush=True)
        if step=="extract":
            fresh(cache)
            call("make_controls","--benchmark","--source",a.data,"--out",dest/"evaluation.jsonl",
                 "--train",a.train,"--cache",cache,"--model",a.model)
        elif step in ("a","bc"):
            out=scores if step=="a" else dest/"BC"
            fresh(out)
            call("exp_a_baselines" if step=="a" else "exp_bc_mechanisms",*options,"--out_dir",out)
        elif step=="controls":
            call("make_controls","--out",controls,"--cache",pair_cache,"--model",a.model,"--train",a.train)
        elif step in ("evidence","internal"):
            extra=["--pairs",controls,"--pair-cache",pair_cache] if a.with_pairs else []
            call("evidence","--cache",cache,"--data",a.data,"--out",dest/step,"--seeds",*a.seeds,
                 "--mode","36d" if step=="evidence" else "internal","--epochs",a.epochs,*extra)
        elif step=="mechanism":
            call("mechanism","--model",a.model,"--data",a.data,"--out",dest/step,
                 "--limit",a.limit,"--matched",dest/"evidence/evidence.json","--shifts",512,1024,2048,4096,8192,
                 *(["--physical"] if a.physical else []))
        elif step in ("main","fixed","operators","confirm"):
            extra=["--ops",a.operator,"--locators",a.baseline,"A9_PointFlow","A10_SeqFlow","A11_DualFlow"]
            if step=="fixed": extra+=["--fixed-gate","A11_DualFlow"]
            if step=="operators":
                extra=["--locators","gt","A11_DualFlow","--ops","orig_d5","nyquist","adaptive","nyq_adapt",
                       "delete_reprefill","soft_logit_bias","hard_mask","random_rotation","key_scaling","value_scaling"]
            if step=="confirm" and a.execute:
                spec=json.loads(lock.read_text(encoding="utf8"))
                if a.limit or spec["settings"]!=settings(a) or spec["dev_sha"]==digest(a.data):
                    raise ValueError("confirmation requires a new complete test set and unchanged settings")
                from core_common import read_rows
                if set(spec["dev_groups"]) & {g for _,g,_ in read_rows(a.data)}: raise ValueError("seed reuse")
                if spec["gates"]!=gates(scores): raise ValueError("thresholds changed")
            selected=a.seeds[:1] if step=="operators" else a.seeds
            for seed in selected:
                call("run_rollouts","E","--cache",cache,"--scores",scores,"--data",a.data,
                     "--model",a.model,"--out",dest/f"{step}_{seed}","--limit",a.limit,
                     "--seed",seed,"--alpha",a.alpha,*extra)
            call("audit","--paths",*[dest/f"{step}_{seed}/records.json" for seed in selected],
                 "--out",dest/f"{step}_paired.json")
        elif step=="freeze":
            print("Lock",lock)
            if a.execute:
                from core_common import read_rows
                fresh(lock)
                lock.parent.mkdir(exist_ok=True,parents=True)
                lock.write_text(json.dumps(dict(settings=settings(a),dev_sha=digest(a.data),
                     dev_groups=sorted({g for _,g,_ in read_rows(a.data)}),gates=gates(scores)),indent=2))
        elif step=="recovery":
            call("run_rollouts","G","--model",a.model,"--out",dest/step,"--limit",a.limit,
                 "--ops","orig_d5","nyquist","adaptive","nyq_adapt","hard_mask","soft_logit_bias","delete_reprefill")
        elif step=="speed":
            call("profile_model","--model",a.model,"--out",dest/"profile.jsonl")
        elif step=="transfer":
            for seed in a.seeds:
                call("transfer","--cache",cache,"--scores",scores,"--seed",seed,"--out",dest/f"transfer_{seed}.json")
        elif step=="report":
            call("report","--root",dest,"--scores",scores)


def settings(a):
    return {"model":str(a.model),"train_hash":digest(a.train),"epochs":a.epochs,"training_seeds":a.seeds,
        "baseline":a.baseline,"operator":a.operator,"alpha":a.alpha,"primary":"paired full call delta vs vanilla",
        "code":{p.name:digest(p) for p in S.glob("*.py")}}


def gates(scores):
    summary=json.loads((scores/"module_a_36d_summary.json").read_text(encoding="utf8"))
    return {s:{m:{k:v["threshold"] for k,v in d["conformal"].items()} for m,d in methods.items()}
            for s,methods in summary["per_seed"].items()}


if __name__=="__main__": main()
