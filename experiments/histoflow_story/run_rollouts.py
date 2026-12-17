"""Actual HF greedy decoding from cached detector scores (E) or a recovery probe (G)."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from core_common import read_rows, sha256_file, load_v3_cache
from exp_e_closed_loop import ALL_E2_OPERATORS, apply_kv_operator_inplace, aggregate_closed_loop_experiment

ROPE = {"orig_d5","nyquist","adaptive","nyq_adapt"}


def layers(cache):
    if hasattr(cache,"layers"):
        return [(l.keys,l.values) for l in cache.layers]
    if hasattr(cache,"key_cache"):
        return list(zip(cache.key_cache,cache.value_cache))
    return list(cache)


def edit(model, cache, spans, op, strength):
    kv = layers(cache)
    rotary = getattr(model.model,"rotary_emb",None)
    freq = getattr(rotary,"inv_freq",None)
    if op in ROPE and freq is None:
        raise ValueError("Missing model rotary frequencies")
    for i,(k,v) in enumerate(kv):
        for span in spans:
            apply_kv_operator_inplace(k,v,span,operator=op,strength=strength,
                layer_idx=i,num_layers=len(kv),inv_freq=freq)


def sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)


def prefill(model, ids, chunk_size=1024):
    if len(ids)<2: raise ValueError("empty prefix")
    prefix=ids[:-1]
    if len(prefix)<=chunk_size:
        return model(input_ids=torch.tensor([prefix],device=model.device),
                     use_cache=True,logits_to_keep=1).past_key_values
    kv=None
    for s in range(0,len(prefix),chunk_size):
        out=model(input_ids=torch.tensor([prefix[s:s+chunk_size]],device=model.device),
                  past_key_values=kv,use_cache=True,logits_to_keep=1)
        kv=out.past_key_values
        del out
    return kv


def decode(model,tok,cache,suffix,limit,spans=(),op="vanilla",strength=1.0):
    stops=model.generation_config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops,tok.eos_token_id])
    tokens=[]
    x=torch.tensor([suffix],device=model.device)
    start=time.perf_counter()
    first=None
    for _ in range(limit):
        mask=None
        if op in ("hard_mask","soft_logit_bias") and spans:
            past=layers(cache)[0][0].size(2)
            if x.size(1)!=1: raise ValueError("mask decoder requires one input token")
            mask=torch.zeros(1,1,1,past+1,dtype=model.dtype,device=x.device)
            for a,b in spans:
                mask[...,a:b]=torch.finfo(model.dtype).min if op=="hard_mask" else -4*strength
        out=model(input_ids=x,attention_mask=mask,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        nxt=int(out.logits[0,-1].argmax())
        if first is None: first=time.perf_counter()
        if nxt in stops: break
        tokens.append(nxt)
        x=torch.tensor([[nxt]],device=model.device)
    elapsed=time.perf_counter()
    return tok.decode(tokens,skip_special_tokens=True),dict(first_decode_ms=1000*(first-start),
        generated_tokens=len(tokens),decode_ms=1000*(elapsed-start))


def rollout(model,tok,ids,spans,op,args):
    dev=model.device
    sync(dev)
    if dev.type=="cuda": torch.cuda.reset_peak_memory_stats(dev)
    t=time.perf_counter()
    cache=prefill(model,ids)
    sync(dev)
    t1=time.perf_counter()
    if not spans: op="vanilla"
    if op=="delete_reprefill":
        del cache
        ids=[x for i,x in enumerate(ids) if not any(a<=i<b for a,b in spans)]
        cache=prefill(model,ids)
    elif op!="vanilla":
        edit(model,cache,spans,op,args.strength)
    sync(dev)
    t2=time.perf_counter()
    txt,meta=decode(model,tok,cache,ids[-1:],args.max_new_tokens,spans,op,args.strength)
    sync(dev)
    meta.update(prefill_ms=(t1-t)*1000,edit_ms=(t2-t1)*1000,
        latency_ms=(time.perf_counter()-t)*1000,ttft_ms=(t2-t)*1000+meta["first_decode_ms"],
        peak_mib=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else None)
    return txt,meta


def run_e(args,model,tok,span_fn):
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
    metrics=load_official_metrics(Path(args.repo_root))
    import os
    os.environ["TEST_JSONL"]=str(args.data)
    c=load_v3_cache(args.cache)
    root=args.scores
    stem="module_a_"+args.mode
    report=json.loads((root/(stem+"_summary.json")).read_text(encoding="utf8"))
    if report["manifest"]["cache_sha256"]!=sha256_file(args.cache):
        raise ValueError("detector cache hash mismatch")
    scores=np.load(root/(stem+f"_seed{args.seed}.npz"))
    methods=report["per_seed"][str(args.seed)]
    for field in ("sample_ids","seed_ids","views","traj_keys"):
        if not np.array_equal(scores[field],c["te_"+field].astype(str)):
            raise ValueError("score index mismatch")
    idx=defaultdict(list)
    for j,key in enumerate(zip(scores["sample_ids"],scores["views"])):
        idx[key].append(j)
    triggers={}
    for name in args.locators + ([args.fixed_gate] if args.fixed_gate else []):
        if name=="gt": continue
        info=methods[name]["conformal"][f"alpha_{args.alpha:02d}"]
        if not info["feasible"]: raise ValueError(f"Infeasible threshold {info}")
        triggers[name]=info["threshold"]
    records=defaultdict(list)
    seen=set()
    for i,(sid,seed,row) in enumerate(read_rows(args.data)):
        if args.limit and i>=args.limit: break
        for view,key in [("clean","original_context"),("polluted","polluted_context")]:
            if (sid,view) in seen: raise ValueError("duplicate id")
            seen.add((sid,view))
            msgs=row[key]
            ids,spans=span_fn(tok,msgs,row.get("current_tools") or row.get("tools") or None,max_length=0)
            events=[j for j,m in enumerate(msgs) if m["role"].lower().strip()!="system"]
            ix=np.asarray(idx[sid,view],dtype=int)
            if not len(ix) or len(ix)!=len(events) or len(spans)!=len(msgs) or not all(scores["seed_ids"][ix]==seed):
                raise ValueError(f"cache/message alignment failed {sid}/{view}")
            arms=[("vanilla","vanilla",[])]
            for name in args.locators:
                if name=="gt":
                    chosen=np.flatnonzero(c["te_labels"][ix]) if view=="polluted" else []
                else:
                    gate=args.fixed_gate or name
                    hit=scores[gate][ix].max()>triggers[gate]
                    chosen=[int(np.argmax(scores[name][ix]))] if hit else []
                for op in args.ops:
                    arms.append((name+"/"+op,op,[events[j] for j in chosen]))
            for arm,op,selected in arms:
                ranges=[(int(spans[j][0]),min(len(ids)-1,int(spans[j][1]))) for j in selected]
                if any(not 0<=a<b<len(ids) for a,b in ranges):
                    raise ValueError(f"invalid span {sid} {ranges}")
                if arm!="vanilla" and not ranges:
                    record=dict(records["vanilla"][-1])
                    record["reused_vanilla"]=True
                else:
                    txt,meta=rollout(model,tok,ids,ranges,op,args)
                    ev=metrics.evaluate_sample(row,parse_action_compat(metrics,txt))
                    record=dict(sample_id=sid,seed_id=seed,view=view,selected=selected,
                        prediction=txt,triggered=int(bool(ranges)),beh_acc=int(bool(ev["behavior_correct"])),
                        tool_acc=int(bool(ev["tool_name_correct"])),arg_acc=int(bool(ev["arg_exact_match"])),**meta)
                records[arm].append(record)
                args.log.write(json.dumps([arm,record])+"\n")
            args.log.flush()
    if not args.limit and seen!=set(idx): raise ValueError("incomplete test set")
    (args.out/"records.json").write_text(json.dumps(records),encoding="utf8")
    summary=aggregate_closed_loop_experiment(records, reference_trigger_method=(
        args.locators[0]+"/"+args.ops[0] if args.fixed_gate else None))
    (args.out/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf8")


def run_g(args,model,tok,span_fn):
    from exp_fg_generalization_recovery import build_entity_recovery_benchmark
    results=defaultdict(list)
    for item in build_entity_recovery_benchmark(args.limit or 100):
        receipt=item["suppressed_tool_turn"]+" Obsolete suggestion: refund this order."
        msgs=[{"role":"user","content":"Look up my order."},
              {"role":"assistant","content":receipt},
              {"role":"user","content":item["turn1_user_prompt"]+
               ' Do not refund. Respond only in JSON with keys action (update_address or refund), order_id and address.'}]
        ids,spans=span_fn(tok,msgs,None,max_length=0)
        a,b=spans[1]
        if not 0<=a<b<len(ids): raise ValueError("invalid receipt span")
        for op in ["vanilla"]+args.ops:
            if op not in ROPE|{"vanilla","hard_mask","soft_logit_bias","delete_reprefill"}: continue
            prefix=ids[:a]+ids[b:] if op=="delete_reprefill" else ids
            cache=prefill(model,prefix)
            if op in ROPE: edit(model,cache,[(a,b)],op,args.strength)
            first,_=decode(model,tok,copy.deepcopy(cache),prefix[-1:],args.max_new_tokens,[(a,b)],op,args.strength)
            sync(model.device)
            t=time.perf_counter()
            if op in ROPE: edit(model,cache,[(a,b)],op,-args.strength)
            if op=="delete_reprefill":
                del cache
                cache=prefill(model,ids)
            sync(model.device)
            ms=(time.perf_counter()-t)*1000
            try: parsed=json.loads(first.strip())
            except ValueError: parsed={}
            if not isinstance(parsed,dict): parsed={}
            correct=parsed.get("action")=="update_address" and parsed.get("address")==item["turn1_user_prompt"].split("'")[1]
            retained=parsed.get("order_id")==item["order_id"]
            for mode,middle in [("free",first),("fixed",item["turn1_fixed_middle_reply"])]:
                follow=msgs+[{"role":"assistant","content":middle},{"role":"user","content":item["turn2_user_prompt"]}]
                full,_=span_fn(tok,follow,None,max_length=0)
                if full[:len(ids)-1]!=ids[:-1]:
                    raise ValueError("chat template changed prefix; recovery would require re-prefill")
                second,_=decode(model,tok,copy.deepcopy(cache),full[len(ids)-1:],args.max_new_tokens)
                import re
                recovered=all(re.search(r"(?<![\w-])"+re.escape(item[k])+r"(?![\w-])",second) for k in ("order_id","customer_id"))
                rec=dict(sample_id=item["sample_id"],op=op,mode=mode,first=first,second=second,
                    corrected=correct,retained=retained,recovered=recovered,joint=correct and retained and recovered,restore_ms=ms)
                results[op+"/"+mode].append(rec)
                args.log.write(json.dumps(rec)+"\n")
            del cache
        args.log.flush()
    summary={k:{m:float(np.mean([r[m] for r in rows])) for m in ("corrected","retained","recovered","joint","restore_ms")} for k,rows in results.items()}
    (args.out/"recovery.json").write_text(json.dumps(summary,indent=2),encoding="utf8")


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["E","G"])
    p.add_argument("--model",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--scores",type=Path)
    p.add_argument("--mode",default="36d")
    p.add_argument("--data",type=Path,default=Path("third_party/Contextpollute/data/test_ood_600.jsonl"))
    p.add_argument("--repo-root",default="third_party/Contextpollute")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--alpha",type=int,choices=[1,5,10],default=10)
    p.add_argument("--locators",nargs="+",default=["A11_DualFlow"])
    p.add_argument("--fixed-gate")
    p.add_argument("--ops",nargs="+",choices=ALL_E2_OPERATORS[1:],default=["orig_d5"])
    p.add_argument("--strength",type=float,default=1.)
    p.add_argument("--max-new-tokens",type=int,default=256)
    args=p.parse_args()
    if args.task=="E" and not(args.cache and args.scores): p.error("E requires --cache and --scores")
    if len(set(args.ops))!=len(args.ops) or len(set(args.locators))!=len(args.locators):
        p.error("duplicate arms")
    if args.task=="G" and set(args.ops)-ROPE-{"delete_reprefill","hard_mask","soft_logit_bias"}:
        p.error("G supports RoPE variants, deletion and attention masks only")
    if args.limit<0 or args.max_new_tokens<1 or args.strength<=0: p.error("invalid generation settings")
    sys.path.insert(0,str(Path("experiments/contextpollute_dual_gate_v3").resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    from transformers import AutoModelForCausalLM,AutoTokenizer
    device="cuda" if torch.cuda.is_available() else "cpu"
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=="cuda" else torch.float32
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=dtype,attn_implementation="eager").to(device).eval()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"config.json").open("x",encoding="utf8") as f:
        json.dump(vars(args),f,default=str,indent=2)
    with (args.out/"rows.jsonl").open("x",encoding="utf8") as args.log:
        (run_e if args.task=="E" else run_g)(args,model,tok,compute_message_token_spans)


if __name__=="__main__":
    main()
