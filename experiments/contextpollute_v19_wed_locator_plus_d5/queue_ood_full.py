"""Full Qwen3-8B v19 ContextPollute OOD-600, independent of BFCL and R screening."""
import fcntl
import json
import os
import signal
import time
from pathlib import Path
import queue_v19 as suite
from gpu_slots import log
from mt_protocol import WED,HERE,ROOT as BFCL,save,digest,rows
from mt_inputs import freeze

ROOT=Path("results/contextpollute_v19_ood_full_qwen8b")
DEST=ROOT/"ood_qwen8b"
REF=Path("results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl")
ARMS=("vanilla","wed_gate_soft_v","wed_gate_d5_neg4096","wed_gate_d5_replay","wed_gate_d5_plus_soft_v")
VIEWS=("polluted","clean")


def audit():
    source=rows(suite.TEST)
    refs=rows(REF)
    ids={r["id"] for r in source}
    if len(source)!=600 or len(ids)!=600 or len(refs)!=600 or {r["sample_id"] for r in refs}!=ids:
        raise ValueError("v11 and v19 OOD IDs must match")
    for r in refs:
        for name in ("original_vanilla","polluted_vanilla","original_d3_d5_neg4096","d3_d5_neg4096"):
            if "behavior_correct" not in r["arms"][name]["eval"]:
                raise ValueError("Missing v11 control")
    suite.cpu(HERE/"validate_v19.py")
    checks=[suite.TEST,suite.VAL,REF,suite.MODEL/"config.json",suite.MODEL/"tokenizer_config.json",
            HERE/"run_wed_locator_plus_d5.py",HERE/"validate_v19.py",HERE/"queue_v19.py",
            suite.V3/"run_contextpollute_gated_eval.py",suite.V3/"run_contextpollute_dual_gate_probe.py"]
    freeze(ROOT/"protocol.json",dict(model=suite.MODEL.name,views=list(VIEWS),arms=list(ARMS),
           split="test_ood_600",pairs=600,seed_clusters=328,max_new_tokens=192,
           input_sha256={str(f):digest(f) for f in checks}))
    log("PASS v11 matched IDs, protocol frozen")


def summarize():
    data=rows(DEST/"ood600.jsonl")
    paired=json.loads((DEST/"paired.json").read_text())
    if len(data)!=1200 or len(paired)!=12:
        raise ValueError("Incomplete validated outputs")
    stats={}
    for view in VIEWS:
        sub=[r for r in data if r["view"]==view]
        if len(sub)!=600 or len({r["sample_id"] for r in sub})!=600:
            raise ValueError("Bad coverage")
        stats[view]={}
        for name in ARMS:
            actions=[r["arms"][name] for r in sub]
            tools=[a for a in actions if a["tool_name_correct"]]
            correct=sum(int(x["behavior_correct"]) for x in actions)
            if next(x["correct"] for x in paired if x["arm"]==name and x["view"]==view)!=correct:
                raise ValueError("Contradictory behavior counts")
            stats[view][name]=dict(n=len(actions),behavior_correct=correct,
                decision_correct=sum(int(x["decision_correct"]) for x in actions),tool_correct=len(tools),
                args_exact_given_tool=sum(int(x["arg_exact_match"]) for x in tools),
                triggered=sum(int(x["triggered"]) for x in actions))
    save(ROOT/"verified.json",dict(views=1200,pairs=600,arm_scores=6000,clusters=328,bootstrap=10000,
         arms=stats,paired=paired,probe_sha256=digest(WED),merged_sha256=digest(DEST/"ood600.jsonl"),
         v11_vanilla_differences=len(json.loads((DEST/"baseline_diff.json").read_text()))))


def main():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,suite.stop)
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"queue.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log("START v19 OOD-600",VIEWS,ARMS)
        audit()
        last=-1e9
        while True:
            if WED.is_file() and WED.stat().st_size:
                stamp=WED.stat().st_mtime_ns
                time.sleep(5)
                if WED.is_file() and WED.stat().st_mtime_ns==stamp:
                    break
            if time.monotonic()-last>=300:
                log("WAIT shared WED probe",WED)
                last=time.monotonic()
            time.sleep(2)
        suite.cpu(HERE/"validate_v19.py",ROOT,WED,0,0)
        sha=digest(WED)
        freeze(ROOT/"probe.json",dict(sha256=sha,n_train=1121,split="val"))
        if (BFCL/"probe.json").exists() and json.loads((BFCL/"probe.json").read_text())["sha256"]!=sha:
            raise ValueError("Probe differs from BFCL")
        suite.ROOT=ROOT
        suite.BUNDLE=WED
        suite.ood(False)
        if digest(WED)!=sha:
            raise ValueError("Probe changed during generation")
        summarize()
        log("COMPLETE ContextPollute OOD-600 1200 views, 6000 scores")


if __name__=="__main__":
    main()
