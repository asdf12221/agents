"""M1 behavior, M2 layer traces, M6 first-query mass and free generation.
Use GT only for controlled diagnosis. No predicted detector is involved.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np
import torch
from core_common import read_rows
from evidence import contrast
from run_rollouts import edit,prefill,layers


def last_turn(msgs):
    users=[i for i,m in enumerate(msgs) if m["role"]=="user"]
    if not users: raise ValueError("missing current request")
    return [m for i,m in enumerate(msgs) if m["role"]=="system" or i>=users[-1]]


def variants(clean,poll,spans,fill,shifts,physical,no_history=None):
    if not spans: raise ValueError("no marked history")
    if not fill: raise ValueError("empty neutral encoding")
    pad=lambda n:(fill*((n+len(fill)-1)//len(fill)))[:n]
    neutral=list(poll)
    end=0
    for a,b in sorted(spans):
        if not end<=a<b<len(poll): raise ValueError("invalid/overlapping spans")
        neutral[a:b]=pad(b-a)
        end=b
    yield "clean",clean,[],"vanilla",0.
    yield "polluted",poll,spans,"vanilla",0.
    yield "equal_length_neutral",neutral,spans,"vanilla",0.
    if no_history: yield "no_history",no_history,[],"vanilla",0.
    if shifts:
        for d in shifts:
            if d<=0: raise ValueError("choose positive shift magnitudes")
            yield f"negative_{d}",poll,spans,"orig_d5",d/4096
            if physical:
                yield f"padding_{d}",poll[:end]+pad(d)+poll[end:],spans,"vanilla",0.
        yield "positive_4096",poll,spans,"orig_d5",-1.
        yield "random_rotation",poll,spans,"random_rotation",1.
        yield "bias",poll,spans,"soft_logit_bias",1.


def layer_features(states,ranges):
    # Profile normalized per-message representations. Do not save raw hidden states.
    pooled=[]
    for l in states[1:]:
        pooled.append(torch.stack([l[0,a:b].float().mean(0) for a,b in ranges]))
    x=torch.nn.functional.normalize(torch.stack(pooled),dim=-1)
    return torch.diff(x,n=2,dim=0).norm(dim=-1).T.cpu().tolist()


@torch.inference_mode()
def trial(model,tok,ids,spans,op,strength,limit):
    kv=prefill(model,ids)
    if op in ("orig_d5","random_rotation"): edit(model,kv,spans,op,strength)
    x=torch.tensor([ids[-1:]],device=model.device)
    tokens=[]
    stops=model.generation_config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops])
    stops.add(tok.eos_token_id)
    for j in range(limit):
        mask=None
        if op=="soft_logit_bias":
            mask=torch.zeros((1,1,1,len(ids)+j),device=x.device,dtype=model.dtype)
            for a,b in spans: mask[...,a:b]=-4*strength
        out=model(input_ids=x,past_key_values=kv,attention_mask=mask,use_cache=True,
                  output_attentions=(j==0),logits_to_keep=1)
        if j==0:
            if out.attentions is None or any(a is None for a in out.attentions):
                raise ValueError("eager attention weights required")
            masses=[float(sum(att[0,:,-1,s:e].float().sum(-1).mean() for s,e in spans))
                    for att in out.attentions] if spans else []
        kv=out.past_key_values
        token=int(out.logits[0,-1].argmax())
        if token in stops: break
        tokens.append(token)
        x=torch.tensor([[token]],device=model.device)
    return tok.decode(tokens,skip_special_tokens=True),masses


def summarize(results,reps):
    out={}
    names=sorted(set(k for x in results for k in x["arms"]))
    for name in names:
        subset=[x for x in results if name in x["arms"]]
        def arm(x): return x["arms"][name]
        def ref(x): return x["arms"]["polluted"]
        groups=[x["seed"] for x in subset]
        first=[x for x in subset if x["arms"]["clean"]["correct"]]
        info={"n":len(subset),"n_clean_correct":len(first),
              "lost_given_clean_correct":float(np.mean([not arm(x)["correct"] for x in first])) if first else None}
        for k in ("correct","tool","arg","decision"):
            if all(arm(x)[k]!=None and ref(x)[k]!=None for x in subset):
                info[k]=float(np.mean([arm(x)[k] for x in subset]))
                info[k+"_minus_polluted"]=contrast([arm(x)[k]-ref(x)[k] for x in subset],groups,reps)
        if arm(subset[0])["mass"]:
            info["mass_by_layer"]=np.mean([arm(x)["mass"] for x in subset],axis=0).tolist()
            info["delta_mass"]=contrast([float(np.mean(arm(x)["mass"])-np.mean(ref(x)["mass"])) for x in subset],groups,reps)
        out[name]=info
    return out


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repo-root",default="third_party/Contextpollute")
    p.add_argument("--shifts",nargs="*",type=int,default=[])
    p.add_argument("--physical",action="store_true")
    p.add_argument("--eligibility",type=Path,help="JSON array of sample IDs answerable without interaction history")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--max-length",type=int,default=16384)
    p.add_argument("--max-new-tokens",type=int,default=256)
    p.add_argument("--reps",type=int,default=10000)
    p.add_argument("--matched",type=Path,help="M2 evidence.json for layerwise dynamics")
    args=p.parse_args()
    sys.path.insert(0,str(Path("experiments/contextpollute_dual_gate_v3").resolve()))
    sys.path.insert(0,str(Path("experiments/contextpollute_detector_v3_ablation").resolve()))
    from event_parser import align_polluted_event_labels
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    from run_contextpollute_gated_eval import load_official_metrics,parse_action_compat
    from transformers import AutoTokenizer,AutoModelForCausalLM
    metrics=load_official_metrics(Path(args.repo_root))
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    dt=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev=="cuda" else torch.float32
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,attn_implementation="eager",torch_dtype=dt).to(dev).eval()
    eligible=set(json.loads(args.eligibility.read_text(encoding="utf8"))) if args.eligibility else set()
    pairs=json.loads(args.matched.read_text(encoding="utf8"))["M2"]["pairs"] if args.matched else []
    fill=tok.encode(" Additional information unavailable.",add_special_tokens=False)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"config.json").write_text(json.dumps(vars(args),default=str,indent=2))
    results=[]; layer_diffs=[]; layer_groups=[]; exclusions=[]
    with (args.out/"diagnostics.jsonl").open("x",encoding="utf8") as f:
        for i,(sid,g,row) in enumerate(read_rows(args.data)):
            if args.limit and i>=args.limit: break
            orig,poll=row["original_context"],row["polluted_context"]
            tools=row.get("current_tools") or row.get("tools") or None
            def encode(messages):
                ids,sp=compute_message_token_spans(tok,messages,tools,max_length=0)
                if len(sp)!=len(messages): raise ValueError("chat span mismatch "+sid)
                return ids,sp
            x,xs=encode(orig)
            y,ys=encode(poll)
            labels=align_polluted_event_labels(orig,poll)
            if len(labels)!=len(ys): raise ValueError("labels do not align")
            spans=[(a,min(b,len(y)-1)) for flag,(a,b) in zip(labels,ys) if flag]
            if not spans or any(b<=a for a,b in spans):
                exclusions.append([sid,"no valid annotated span"]); continue
            nh=encode(last_turn(orig))[0] if sid in eligible else None
            arms=list(variants(x,y,spans,fill,args.shifts,args.physical,nh))
            if max(len(ids) for _,ids,*_ in arms)+args.max_new_tokens>args.max_length:
                exclusions.append([sid,"length"]); continue
            record=dict(sid=sid,seed=g,arms={})
            relevant=[q for q in pairs if q["sid"]==sid]
            if relevant:
                def profile(ids,bounds,field):
                    ranges=[bounds[q[field]] for q in relevant]
                    if any(not 0<=a<b<=len(ids) for a,b in ranges): raise ValueError("invalid layer span")
                    if len(ids)<=1024:
                        z=model(input_ids=torch.tensor([ids],device=dev),use_cache=False,output_hidden_states=True,logits_to_keep=1)
                        return np.asarray(layer_features(z.hidden_states,ranges))
                    kv=None; sums=None
                    for s in range(0,len(ids),1024):
                        e=min(len(ids),s+1024)
                        z=model(input_ids=torch.tensor([ids[s:e]],device=dev),past_key_values=kv,use_cache=True,output_hidden_states=True,logits_to_keep=1)
                        kv=z.past_key_values
                        if sums is None:
                            sums=[torch.zeros((len(ranges),l.size(-1)),device=dev,dtype=torch.float32) for l in z.hidden_states[1:]]
                        for li,l in enumerate(z.hidden_states[1:]):
                            for ri,(a,b) in enumerate(ranges):
                                lo,hi=max(a,s),min(b,e)
                                if lo<hi: sums[li][ri]+=l[0,lo-s:hi-s].float().sum(0)
                        del z
                    del kv
                    lens=torch.tensor([b-a for a,b in ranges],device=dev,dtype=torch.float32).unsqueeze(-1)
                    x=torch.nn.functional.normalize(torch.stack([sm/lens for sm in sums]),dim=-1)
                    return torch.diff(x,n=2,dim=0).norm(dim=-1).T.cpu().numpy()
                diff=profile(y,ys,"poll_msg")-profile(x,xs,"clean_msg")
                layer_diffs.extend(diff)
                layer_groups.extend([g]*len(diff))
                record["layer_delta"]=diff.tolist()
            for name,ids,ranges,op,w in arms:
                txt,m=trial(model,tok,ids,ranges,op,w,args.max_new_tokens)
                ev=metrics.evaluate_sample(row,parse_action_compat(metrics,txt))
                record["arms"][name]=dict(correct=int(bool(ev["behavior_correct"])),tool=int(bool(ev["tool_name_correct"])),
                    arg=int(bool(ev["arg_exact_match"])),decision=int(bool(ev["decision_correct"])) if "decision_correct" in ev else None,
                    mass=m,output=txt,length=len(ids))
            print(json.dumps(record),file=f,flush=True)
            results.append(record)
    if not results: raise ValueError("no usable samples")
    summary=dict(arms=summarize(results,args.reps),excluded=exclusions)
    if layer_diffs:
        summary["M2_layer_delta"]=[contrast(z,layer_groups,args.reps) for z in np.asarray(layer_diffs).T]
    (args.out/"mechanism.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__": main()
