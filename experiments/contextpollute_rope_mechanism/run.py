"""Five paired RoPE experiments. Execute in an asdf12221/agents checkout."""
import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cases import (ROOT, Selector, alternatives, collect_eos_ids, load_official_metrics,
                   ood_cases, parse_action_compat, task_cases)
from intervene import Arm, Probe, audit, geometry, offsets, make_phase

RAW = [s*2**i for i in range(4,15) for s in (-1,1)]
ALPHA = [-2,-1,-.75,-.5,-.25,.25,.5,.75,1,1.25,1.5,2]


def make_arms(a, regions):
    yield Arm("base")
    if a.experiment=="mass":
        yield Arm("d2","d2")
    for d in a.deltas:
        ds = f"{d:g}"
        if a.experiment=="position":
            yield Arm("raw_"+ds,"rot",d)
        elif a.experiment=="band":
            yield Arm("full_"+ds,"rot",d)
            for j in range(a.bands):
                yield Arm(f"only{j}_{ds}","rot",d,band=j)
                yield Arm(f"omit{j}_{ds}","rot",d,band=j,omit=True)
        elif a.experiment=="task":
            for key in a.regions:
                if regions.get(key):
                    yield Arm(f"{key}_{ds}","rot",d,region=key)
        else:
            yield Arm("rot_"+ds,"rot",d)
            if a.experiment=="mass":
                yield Arm("match_"+ds,"match",d)
                yield Arm("restore_"+ds,"restore",d)
    if a.experiment=="position":
        for alpha in a.alphas:
            yield Arm(f"alpha_{alpha:g}","rot",alpha,relative=True)


def forward(model,cache,ids):
    x = torch.tensor([ids],dtype=torch.long,device=model.device)
    return model(input_ids=x,past_key_values=cache,use_cache=True).logits[0].float()


def teacher(model,cache,last,probe,gold,alt,pts,arm,trace):
    """The last prompt token predicts target[0]. Always restore the shared prefix."""
    t = cache.get_seq_length()
    ids = gold["ids"]
    probe.capture = True
    try:
        logp = forward(model,cache,[last]+ids[:-1]).log_softmax(-1)
        lp = logp[range(len(ids)),ids]
        i,j = gold["name"]
        vals = dict(logp_open=lp[0].item(),logp_name=lp[i:j].sum().item(),
                    logp_call=lp.sum().item(),mean_logp_name=lp[i:j].mean().item())
        if "value" in pts:
            vals["logp_value"] = lp[pts["value"]].item()
        if alt:
            k = pts["diverge"]
            vals["div_margin"] = (lp[k]-logp[k,alt["ids"][k]]).item()
        del logp
        # [layers, query heads, target tokens, 4]; the name here is the FIRST name token.
        data = torch.stack([probe.trace[l] for l in range(probe.n_layers)],0)
        small = data[:,:,list(pts.values()),:].cpu().numpy()
        for p,(label,idx) in enumerate(pts.items()):
            x = small[:,:,p,:]
            for col,metric in enumerate(("local_base","local_rot","mass","tv")):
                vals[f"{metric}_{label}"] = float(x[...,col].mean())
            if trace is not None:
                trace[f"{arm.name}__{label}"] = x
        for arm_id,layers in probe.fixed.items():
            fixed = torch.stack([layers[l] for l in range(probe.n_layers)])[:,:,list(pts.values())].cpu().numpy()
            for p,label in enumerate(pts):
                trace["fixed_"+arm_id+"__"+label] = fixed[:,:,p]
        if probe.submass:
            all_sub = torch.stack([probe.submass[l] for l in range(probe.n_layers)]).mean(0).cpu()
            vals["region_base"] = {name:{label:float(x[idx]) for label,idx in pts.items()}
                                   for name,x in zip(probe.extra,all_sub)}
        del data
    finally:
        probe.trace.clear()
        probe.capture = False
        cache.crop(t)
    if alt:
        i,j = alt["name"]
        altids = alt["ids"][:j]
        try:
            pred = forward(model,cache,[last]+altids[:-1]).log_softmax(-1)
            vals["logp_foil"] = pred[range(i,j),altids[i:j]].sum().item()
            vals["margin"] = vals["logp_name"]-vals["logp_foil"]
        finally:
            cache.crop(t)
    return vals


def decode(model,tok,cache,last,n,metrics,row,meta,save_text):
    t = cache.get_seq_length()
    eos = collect_eos_ids(tok)
    gen = []
    cur = last
    try:
        for _ in range(n):
            cur = int(forward(model,cache,[cur])[-1].argmax().item())
            if cur in eos:
                break
            gen.append(cur)
    finally:
        cache.crop(t)
    txt = tok.decode(gen,skip_special_tokens=True)
    action = parse_action_compat(metrics,txt)
    v = metrics.evaluate_sample(row,action)
    result = {k:v.get(k) for k in ("decision_correct","tool_name_correct","arg_exact_match",
                  "behavior_correct","dpr_applicable","dpr_hit","drr_applicable","drr_hit")}
    result.update(pred_tool=action.get("tool_name"),n_generated=len(gen),truncated=len(gen)==n)
    if save_text:
        result["text"] = txt
    if meta.get("same_entity") is False:
        args = action.get("arguments") or {}
        result["copied_entity"] = bool(isinstance(args,dict) and args.get("order_id")==meta["old_entity"])
    return result


def status(b,v):
    return (("StableWrong","Recovery"),("Damage","StableCorrect"))[int(bool(b))][int(bool(v))]


def run_case(a,model,tok,metrics,selector,case):
    row,ids,ms,regions,meta = case
    gold,alt,foil,pts = alternatives(row,tok,a.fmt,selector.foils.get(meta["uid"]))
    t = len(ids)-1
    if t + max(len(gold["ids"]),0 if a.teacher_only else a.max_new_tokens) > model.config.max_position_embeddings:
        raise ValueError(f"Context too long for {meta['uid']}. No silent truncation.")
    cache = selector.prefill(model,row,ids,ms,regions,meta)
    cfg = model.config
    freq = model.model.rotary_emb.inv_freq.float()
    meta.update(prefix_len=t,gold_tool=row["gold_action"]["tool_name"],foil=foil,
                steps=pts,regions=regions,selector=a.selector,weighted=a.weighted,
                prompt_sha256=hashlib.sha256(np.array(ids,dtype="<i8").tobytes()).hexdigest())
    trace = {} if a.experiment=="heads" else None
    records = {}
    for arm in make_arms(a,regions):
        if arm.name in records:
            raise ValueError(f"Duplicate arm {arm.name}")
        spans = regions[arm.region]
        # For heads, also evaluate a local rotation at each vanilla Q; never feed it downstream.
        spec = replace(arm,delta=a.deltas[0]) if arm.mode=="base" and trace is not None else arm
        plan = offsets(spans,t,spec,a.weighted)
        m = asdict(arm)
        m["n_tokens"] = sum(e-s for s,e,_,_ in plan)
        m["shifts"] = [d for _,_,_,d in plan] if arm.mode!="base" else [0.]*len(plan)
        if arm.band<0 and arm.mode in ("rot","base"):
            moved = offsets(spans,t,arm,a.weighted)
            m.update(geometry(moved,t))
            for label,step in pts.items():
                g = geometry(moved,t,step)
                if g:
                    m["future_"+label] = g["future_frac"]
                    m["equal_"+label] = g["equal_frac"]
        probe = Probe(freq,plan,arm,cfg.num_hidden_layers,cfg.num_attention_heads,
                      bands=a.bands,skip=a.skip,layers=a.layers,heads=a.heads)
        if trace is not None and arm.mode=="base" and plan:
            for d in a.deltas[1:]:
                other = replace(arm,delta=d)
                alt_plan = offsets(spans,t,other,a.weighted)
                probe.comparators[f"rot_{d:g}"] = make_phase(freq,alt_plan,other,a.bands)
        if a.experiment=="task" and arm.mode=="base":
            probe.extra = {k:v for k,v in regions.items() if v}
        with audit(model,probe):
            m.update(teacher(model,cache,ids[-1],probe,gold,alt,pts,arm,trace))
            if not a.teacher_only:
                m.update(decode(model,tok,cache,ids[-1],a.max_new_tokens,metrics,row,meta,a.save_text))
                b = records.get("base",m)
                m["status"] = status(b["tool_name_correct"],m["tool_name_correct"])
                m["call_status"] = status(b["behavior_correct"],m["behavior_correct"])
        error = probe.max_error()
        if error is not None:
            if not math.isfinite(error) or error>2e-5:
                raise ArithmeticError(f"Mass mismatch in {arm.name}: {error}")
            m["max_match_error"] = error
        if cache.get_seq_length()!=t:
            raise RuntimeError("Prefix cache length changed between arms")
        for label in pts:
            ref = records.get("base",m)
            m["base_mass_"+label] = ref.get("region_base",{}).get(arm.region,{}).get(
                label,ref["mass_"+label])
        records[arm.name] = m
    fn = None
    if trace is not None:
        fn = f"traces/{meta['index']:07d}.npz"
        np.savez_compressed(a.out/fn,**trace)
    return dict(experiment=a.experiment,meta=meta,arms=records,trace=fn)


def numbers(s,cast=float):
    return [cast(x) for x in s.split(",") if x.strip()]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",choices=["position","band","heads","mass","task"])
    p.add_argument("--model",default=str(ROOT/"models/Qwen3-8B"),help="Local model (tokenizer only for --tiny)")
    p.add_argument("--out",type=Path,required=True,help="New result directory, one per configuration")
    p.add_argument("--selector",choices=["oracle","d3"])
    p.add_argument("--cp-root",type=Path,default=ROOT/"third_party/Contextpollute")
    p.add_argument("--data",type=Path)
    p.add_argument("--bundle",type=Path,default=ROOT/"results/contextpollute_v4_qwen8b/v4_method_bundle.pt")
    p.add_argument("--d3-ckpt",type=Path,default=ROOT/"results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt")
    p.add_argument("--call-threshold",type=float,default=.5)
    p.add_argument("--d3-threshold",type=float,default=.5)
    p.add_argument("--weighted",action="store_true",help="Multiply shift by the frozen D3 probability")
    p.add_argument("--skip",type=float,default=.15,help="D5 skip fraction of initial layers")
    p.add_argument("--deltas",type=numbers,help="Signed CSV, e.g. --deltas=-4096,4096")
    p.add_argument("--alphas",type=numbers,default=ALPHA,help="position only. Use --alphas= to disable")
    p.add_argument("--bands",type=int,default=8)
    p.add_argument("--layers",type=lambda x:numbers(x,int),help="Zero-based attention layers")
    p.add_argument("--heads",type=lambda x:numbers(x,int),help="Zero-based query heads")
    p.add_argument("--foils",type=Path,help="Optional JSON object mapping uid to a competing tool name")
    p.add_argument("--fmt",choices=("qwen","llama"),default="qwen",help="Forced output format")
    p.add_argument("--repeats",type=int,default=4,help="Number of independent 41-prompt task blocks")
    p.add_argument("--far-gap",type=int,default=512)
    p.add_argument("--regions",type=lambda s:s.split(","),default="turn,name,args,entity,result,flag")
    p.add_argument("--limit",type=int,default=0,help="First N OOD rows before sharding; use --repeats for task")
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-new-tokens",type=int,default=192)
    p.add_argument("--teacher-only",action="store_true",help="Skip free decoding and behavioral metrics")
    p.add_argument("--save-text",action="store_true")
    p.add_argument("--tiny",action="store_true",help="Test only: random Qwen3 plus --model tokenizer")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype",choices=("float32","bfloat16","float16"))
    a = p.parse_args(argv)
    if a.experiment=="task":
        if a.selector=="d3" or a.limit or a.fmt!="qwen":
            p.error("task uses Qwen structural spans and --repeats, not --selector d3 or --limit")
        a.selector = "structural"
    else:
        a.selector = a.selector or ("oracle" if a.tiny else "d3")
    if a.weighted and a.selector!="d3":
        p.error("--weighted requires D3 scores")
    if not 0<=a.shard<a.shards or a.limit<0 or not 0<=a.skip<1:
        p.error("Invalid shards, limit, or skip fraction")
    if min(a.far_gap,a.max_new_tokens,a.repeats,a.bands)<1:
        p.error("Use positive values for far gap, generation length, repeats and bands")
    if not set(a.regions)<=set("turn name args entity result flag".split()):
        p.error("Unknown task region")
    if a.deltas is None:
        a.deltas = RAW if a.experiment=="position" else [-4096]
    a.deltas = list(dict.fromkeys(x for x in a.deltas if x))
    a.alphas = list(dict.fromkeys(x for x in a.alphas if x))
    if not all(map(math.isfinite,a.deltas+a.alphas)):
        p.error("Shifts must be finite")
    if not a.deltas and not (a.experiment=="position" and a.alphas):
        p.error("Use a nonzero shift. base is always included.")
    if not (0<=a.d3_threshold<=1 and 0<=a.call_threshold<=1):
        p.error("Invalid gate threshold")
    a.data = a.data or a.cp_root/"data/test_ood_600.jsonl"
    a.dtype = a.dtype or ("float32" if a.device=="cpu" or a.tiny else "bfloat16")
    return a


def load_model(a):
    _tv = tuple(int(x) for x in transformers.__version__.split("+")[0].split(".")[:2])
    if _tv < (4, 56):
        raise RuntimeError(f"This attention adapter requires transformers>=4.56, got {transformers.__version__}")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    if not tok.is_fast:
        raise ValueError("Character offsets require a fast tokenizer")
    if a.tiny:
        config = Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=48,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            head_dim=16,rope_theta=1e6,max_position_embeddings=40960,
            attn_implementation="sdpa",tie_word_embeddings=True)
        model = Qwen3ForCausalLM(config).to(dtype=getattr(torch,a.dtype))
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,
                  dtype=getattr(torch,a.dtype),attn_implementation="sdpa")
    cfg = model.config
    if cfg.model_type not in ("qwen3","llama") or getattr(cfg,"sliding_window",None):
        raise ValueError("Only full-attention Qwen3 / Llama supported")
    if a.experiment=="task" and cfg.model_type!="qwen3":
        raise ValueError("Synthetic archive uses Qwen3 delimiters")
    if getattr(model.model.rotary_emb,"rope_type","default") not in ("default","llama3","linear"):
        raise ValueError("Expected static RoPE frequencies")
    if cfg.head_dim!=2*len(model.model.rotary_emb.inv_freq) or a.bands>cfg.head_dim//2:
        raise ValueError("Require full rotary head and bands <= head_dim/2")
    for v,n in [(a.layers,cfg.num_hidden_layers),(a.heads,cfg.num_attention_heads)]:
        if v is not None and (not v or not all(0<=i<n for i in v)):
            raise ValueError("Layer or head index out of range")
    if a.layers is not None and max(a.layers)<int(a.skip*cfg.num_hidden_layers):
        raise ValueError("All requested layers are skipped; consider --skip 0")
    return model.to(a.device).eval(),tok


@torch.inference_mode()
def main(argv=None):
    a = parse(argv)
    out = a.out
    out.mkdir(parents=True,exist_ok=True)
    part = out/f"part-{a.shard:04d}.jsonl"
    pending = part.with_suffix(".partial")
    if part.exists() or pending.exists():
        raise FileExistsError("Shard already exists. Choose a fresh --out.")
    if a.tiny:
        print("TEST MODE: random Qwen3 weights, no scientific interpretation.")
        torch.set_num_threads(1)
    metrics = None if a.teacher_only else load_official_metrics(a.cp_root)
    if not a.teacher_only and metrics is None:
        raise FileNotFoundError("Missing ContextPollute/training/eval/lib_pollute_metrics.py under --cp-root")
    selector = Selector(a)
    model,tok = load_model(a)
    freq = model.model.rotary_emb.inv_freq
    cfg = dict(vars(a),torch=torch.__version__,transformers=transformers.__version__,
               inv_freq=freq.float().tolist(),start_layer=int(model.config.num_hidden_layers*a.skip),
               band_pairs=[v.tolist() for v in np.array_split(np.arange(len(freq)),a.bands)])
    if a.experiment=="heads":
        (out/"traces").mkdir(exist_ok=True)
    cases = task_cases(tok,a) if a.experiment=="task" else ood_cases(tok,a)
    n=0
    with pending.open("x",encoding="utf-8") as stream:
        (out/f"config-{a.shard:04d}.json").write_text(json.dumps(cfg,default=str,indent=2),encoding="utf-8")
        for n,case in enumerate(cases,1):
            result = run_case(a,model,tok,metrics,selector,case)
            stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
            stream.flush()
            print(a.experiment,a.shard,n,result["meta"]["uid"],len(result["arms"]),"arms",flush=True)
    os.replace(pending,part)
    print(f"Saved {n} cases to {part}")


if __name__=="__main__":
    main()
