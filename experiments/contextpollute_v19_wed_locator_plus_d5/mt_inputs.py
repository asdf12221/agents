"""Audit BFCL metadata and materialize a reproducibility manifest without prompts."""
import importlib.metadata as md
import importlib.util
import json
import sys
from pathlib import Path
from mt_protocol import ARMS, BFCL_ID, CATS, HERE, MODEL, ROOT, WED, digest, rows, save


def official():
    base=Path(importlib.util.find_spec("bfcl_eval").origin).parent
    cats={}
    paths=None
    for cat in CATS:
        path=base/"data"/("BFCL_v4_"+cat+".json")
        cases=rows(path)
        if len(cases)!=200 or {v["id"] for v in cases}!={f"{cat}_{i}" for i in range(200)}:
            raise ValueError("Invalid BFCL v4 input: "+cat)
        by_id={int(x["id"].split("_")[-1]):x["path"] for x in cases}
        if paths is None:
            paths=by_id
        if paths!=by_id:
            raise ValueError("Recheck scenario clustering across variants")
        cats[cat]=dict(n=len(cases),turns=sum(len(x["question"]) for x in cases),sha256=digest(path))
    return dict(bfcl_eval=md.version("bfcl-eval"),data=cats)


def freeze(path,content):
    if path.exists():
        if json.loads(path.read_text())!=content:
            raise ValueError("Protocol changed; isolate the run before proceeding: "+str(path))
    else:
        save(path,content)


def prepare(bfpy,write=True):
    import subprocess as sp
    source=json.loads(sp.check_output([bfpy,__file__],text=True))
    sources=[HERE/x for x in ("serve_v19_wed_d5_bfcl_mt.py","run_wed_locator_plus_d5.py","bfcl_local.py")]
    sources+=[HERE.parent/"contextpollute_dual_gate_v3"/x for x in
              ("run_contextpollute_dual_gate_probe.py","run_contextpollute_gated_eval.py")]
    source.update(model=BFCL_ID,arms=list(ARMS),model_config_sha256=digest(MODEL/"config.json"),
                  tokenizer_sha256=digest(MODEL/"tokenizer_config.json"),
                  transformers=md.version("transformers"),torch=md.version("torch"),
                  source_sha256={f.name:digest(f) for f in sources},greedy=True,max_new_tokens=256,
                  threshold=0.5,tau=0.55,margin=0.08,max_units=2,gamma=0.85,
                  delta=-4096,d5_start_layer_frac=0.15,max_prefix_tokens=36,offload_base_kv=True)
    if write:
        freeze(ROOT/"protocol.json",source)
    return source


def confirm_wed():
    import torch
    from run_wed_locator_plus_d5 import verify_bundle
    state=torch.load(WED,map_location="cpu",weights_only=True)
    verify_bundle(state,MODEL,json.loads((MODEL/"config.json").read_text())["hidden_size"])
    freeze(ROOT/"probe.json",dict(sha256=digest(WED),n_train=1121,split="val",feature_mode="domain_invariant"))


if __name__=="__main__":
    print(json.dumps(official()))
