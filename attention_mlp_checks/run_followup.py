"""Paired, local, one-position ablations for the agents repository. Never executes a generated tool."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack
import sys, argparse, hashlib, json, subprocess
import numpy as np
import torch

STAGES={"smoke": (1,3881401), "pilot": (32,3881402), "validate": (128,3881403)}
LIVE=("identity","zero_A","zero_M","order_A","order_M","order_both",
      "request","request_lock_A","shared_M","reverse_shared_M","random_M",
      "logit_matched","logit_request")
RULES=("M_gate","output_gate","output_skip")
VIEWS=("wide0","back0","wide3")
ALL=("base",)+LIVE+RULES


def load_repo(repo):
    if not (repo/"run_competition.py").is_file():
        raise ValueError("--repo must point at an agents checkout containing run_competition.py")
    sys.path.insert(0,str(repo))
    import run_competition  # Loads the repository's offline experiment modules.
    return run_competition


def inputs(tok, args, fam, maximum):
    from competition.design import tasks
    from retention.plan import selected
    batch={}
    for study in ("source","natural"):
        args.study=study
        cut, table=tasks(tok,args,fam,maximum)
        for (layout,_),ab in table.items():
            m=ab[0][0]
            view=layout+str(m["d"])
            if not selected(m) or view not in VIEWS or ((m["d"]==0)!=(study=="source")):
                continue
            k=view,m["schema"],m["o"]
            if k in batch:
                raise ValueError("duplicate cell")
            batch[k]=(cut,ab)
    expected={(v,s,o) for v in VIEWS for s in ("code","flag") for o in (1,-1)}
    if set(batch)!=expected:
        raise ValueError("unbalanced assignment")
    for s in ("code","flag"):
        for o in (1,-1):
            rows=[batch[v,s,o][1] for v in VIEWS]
            for side in (0,1):
                if len({tuple(r[side][0][k] for k in ("gold","foil","item","source","v","alt")) for r in rows})!=1:
                    raise ValueError("semantic target drift across conditions")
    return batch


def short(r):
    return {k:r[k] for k in ("choice","top","margin","tokens","stop","parse","text","mass","reason") if k in r}


def directions(pair, reverse, far, candidate_ids):
    # No gold orientation. The candidate set is supplied by this controlled task.
    from competition.natural import contrasts
    from recovery.intervene import random_like
    ctx=pair[0].ctx
    head=ctx.model.get_output_embeddings().weight[list(candidate_ids)].float()
    axis=(head[0]-head[1])*ctx.model.model.norm.weight.float()
    if not torch.isfinite(axis).all() or axis.norm().item()<1e-8:
        raise ValueError("unusable candidate axis")
    order=contrasts(pair,reverse)
    # Get factual RMS scales and logits on the same ordering of digit token IDs.
    scales, gaps = [], []
    for obs in pair:
        obs.position()
        holder={}
        def before_norm(mod,args):
            holder["h"]=args[0][0,-1].float().clone()
        handle=ctx.model.model.norm.register_forward_pre_hook(before_norm)
        try:
            y=obs.step(output_attentions=True).logits[0,-1].float()
        finally:
            handle.remove()
        if int(y.argmax())!=obs.r["top"]:
            raise ValueError("factual top token drift")
        scales.append((holder["h"].square().mean()+ctx.model.config.rms_norm_eps).rsqrt())
        gaps.append(float(y[candidate_ids[0]]-y[candidate_ids[1]]))
    projected=torch.stack([torch.stack([obs.mlp[j][0,-1].float() @ (axis*t)
                for j in far]) for obs,t in zip(pair,scales)])
    bias=projected.mean(0)
    shared,noise=[],[]
    for obs,t in zip(pair,scales):
        u=axis*t
        shift={j:(-bias[k]*u/u.square().sum()).view(1,1,-1) for k,j in enumerate(far)}
        recon=torch.stack([shift[j][0,0]@u for j in far])
        if not torch.allclose(recon,-bias,atol=2e-4,rtol=2e-4):
            raise ValueError("incorrect projected dose")
        shared.append(shift)
        # One matched random direction per layer, shared between the requests.
        noise.append({j:random_like(x,(obs.r["history"],obs.r["schema"],j,"shared-M")) for j,x in shift.items()})
    m=projected.sum(1).tolist()
    same_m=m[0]*m[1]>0
    same_output=(gaps[0]*gaps[1]>0 and all(o.r["top"] in candidate_ids for o in pair))
    return order,shared,noise,dict(candidate_ids=list(candidate_ids),M=m,gap=gaps,
                    per_layer_M=projected.tolist(),s_M=same_m,s_out=same_output,
                    total_bias=float(bias.sum()),logit_mean=sum(gaps)/2)


def evaluate_step(obs,name,side,far,order,shared,noise,info):
    from pollution_intervene import hook
    from retention.observe import score,complete
    from recovery.intervene import replay_check
    logit_edit=name in ("logit_matched","logit_request")
    norms={}
    def changed(z,j,kind):
        original=z
        if name=="zero_"+kind:
            z=torch.zeros_like(z)
        elif kind=="A" and name=="request_lock_A":
            z=obs.attn[j]
        elif kind=="A" and name in ("order_A","order_both"):
            z=(z.float()+0.5*order["a"][j]).to(z.dtype)
        elif kind=="M" and name in ("order_M","order_both"):
            z=(z.float()-0.5*order["m"][j]).to(z.dtype)
        elif kind=="M" and name in ("request","request_lock_A"):
            z=(z.float()+(0.5 if side==0 else -0.5)*order["s"][j]).to(z.dtype)
        elif kind=="M" and name in ("shared_M","reverse_shared_M","random_M"):
            dx=noise[side][j] if name=="random_M" else shared[side][j]
            z=(z.float()+(-1 if name=="reverse_shared_M" else 1)*dx).to(z.dtype)
        if z is not original:
            norms[str(j)+kind]=(z.float()-original.float()).norm()
        return z
    with ExitStack() as stack:
        for j in far:
            def attn(mod,args,out,j=j):
                return (changed(out[0],j,"A"),*out[1:])
            def mlp(mod,args,out,j=j):
                return changed(out,j,"M")
            block=obs.ctx.blocks[j]
            stack.enter_context(hook(block.self_attn,attn))
            stack.enter_context(hook(block.mlp,mlp))
        y=obs.step(output_attentions=True).logits[0,-1]
    # No hooks during continuation. The full vocabulary remains available.
    if logit_edit:
        u,v=info["candidate_ids"]
        y=y.float().clone()
        b=info["total_bias"] if name=="logit_matched" else info["logit_mean"]
        y[u]-=b/2
        y[v]+=b/2
    r=score(obs.ctx,y,obs.pair)
    r.update(complete(obs.ctx,obs.task,obs.pre,y))
    if name=="identity":
        replay_check(obs,r,not obs.shared)
    answer=short(r)
    answer["norms"]={k:float(t) for k,t in norms.items()}
    return answer

def one_cell(ctx, tasks, view, schema, pivot, forced=False):
    from retention.observe import prepare
    from recovery.intervene import observe, locations
    from competition.natural import aligned
    orders=(1,-1)
    pairs=[]
    for o in orders:
        cut,ab=tasks[view,schema,o]
        if forced:
            for row in ab:
                prepare(ctx.tok,row,"shared")
        ctx.start(ab[0][1],cut)
        pairs.append(observe(ctx,ab,pivot))
    ok=aligned(*pairs)
    if forced and not ok:
        raise ValueError("forced-prefix check requires matched prefixes")
    for index,(o,pair) in enumerate(zip(orders,pairs)):
        cut,ab=tasks[view,schema,o]
        r=ab[0][0]
        data=dict(family=r["family"],view=view,schema=schema,order=o,v=r["v"],alt=r["alt"],
            source_early=r["source"],prompt_sha=[row[0]["prompt_sha"] for row in ab],
            eligible=bool(ok), arms={"base":[short(obs.r) for obs in pair]})
        if ok:
            ctx.start(ab[0][1],cut)
            far=list(locations(pair[0])["far"])
            ids=tuple(sorted(pair[0].pair))
            if len(set(ids))!=2 or any(tuple(sorted(z.pair))!=ids for ps in pairs for z in ps):
                raise ValueError("invalid comparison set")
            order,shared,noise,info=directions(pair,pairs[1-index],far,ids)
            data["scores"]=info
            for side,obs in enumerate(pair):
                obs.position()
                for arm in LIVE:
                    y=evaluate_step(obs,arm,side,far,order,shared,noise,info)
                    data["arms"].setdefault(arm,[]).append(y)
            data["route"]={"M_gate":"order_both" if info["s_M"] else "request",
                           "output_gate":"order_both" if info["s_out"] else "request",
                           "output_skip":"order_both" if info["s_out"] else "base"}
        yield data


def validate(rows,fam):
    if len(rows)!=12 or {(r["view"],r["schema"],r["order"]) for r in rows}!={
            (v,s,o) for v in VIEWS for s in ("code","flag") for o in (1,-1)}:
        raise ValueError("missing or duplicated rows")
    for r in rows:
        wanted=set(("base",)+LIVE) if r["eligible"] else {"base"}
        if r["family"]!=fam or set(r["arms"])!=wanted or any(len(arm)!=2 for arm in r["arms"].values()):
            raise ValueError("invalid arm assignment")
        if r["eligible"] and (set(r["route"])!=set(RULES) or
             any(z not in wanted for z in r["route"].values())):
            raise ValueError("invalid policy")
        if r["eligible"] and any(a["choice"]!=b["choice"] for a,b in zip(r["arms"]["identity"],r["arms"]["base"])):
            raise ValueError("identity replay failed")


def report(rows):
    output={}
    for view in VIEWS:
        subset=sorted((r for r in rows if r["view"]==view),key=lambda r:(r["family"],r["schema"],r["order"]))
        n=len(subset)//4
        bootstrap=np.random.default_rng(49031).integers(0,n,(5000,n))
        def interval(delta):
            m=delta.reshape(n,4).mean(axis=1)
            return None if n<2 else np.round(100*np.quantile(m[bootstrap].mean(axis=1),[.025,.975]),3).tolist()
        edited=np.array([r["eligible"] for r in subset])
        summary=output[view]=dict(families=n,pairs=len(subset),matched=int(edited.sum()),arms={})
        outcomes={}
        for arm in ALL:
            labels=[]
            for r in subset:
                name=r.get("route",{}).get(arm,arm) if r["eligible"] else "base"
                labels.append([y["choice"] for y in r["arms"][name]])
            labels=np.array(labels)
            correct=labels=="correct"
            if arm=="base":
                baseline=correct.copy()
            passed=correct.all(1)
            outcomes[arm]=passed.astype(int)
            delta=outcomes[arm]-outcomes["base"]
            summary["arms"][arm]=dict(calls_correct=int(correct.sum()),
                calls_rescued=int((correct&~baseline).sum()),calls_harmed=int((~correct&baseline).sum()),
                invalid=int((labels=="invalid").sum()),other=int((labels=="other").sum()),
                both=int(passed.sum()),both_orders=int(passed.reshape(-1,2).all(1).sum()),
                rescued=int((delta>0).sum()),harmed=int((delta<0).sum()),
                net_pp=round(float(100*delta.mean()),3),ci95_pp=interval(delta))
        summary["paired_contrasts"]={}
        for u,v in [("M_gate","output_gate"),("M_gate","order_both"),("M_gate","request"),
                    ("shared_M","logit_matched"),("shared_M","random_M"),("shared_M","logit_request"),
                    ("request_lock_A","request"),("order_both","order_M")]:
            delta=outcomes[u]-outcomes[v]
            summary["paired_contrasts"][u+" minus "+v]=dict(net=int(delta.sum()),
                gained=int((delta>0).sum()),lost=int((delta<0).sum()),ci95_pp=interval(delta))
        groups=summary["effect_by_natural_M"]={}
        for same in (True,False):
            mask=np.array([r["eligible"] and r["scores"]["s_M"]==same for r in subset])
            group=groups["same" if same else "different_or_tie"]=dict(pairs=int(mask.sum()),
                    families=len(set(r["family"] for r,active in zip(subset,mask) if active)))
            for arm in ("base","order_both","request","shared_M","request_lock_A"):
                z=outcomes[arm]-outcomes["base"]
                group[arm]=dict(both=int(outcomes[arm][mask].sum()),rescued=int((z[mask]>0).sum()),
                                harmed=int((z[mask]<0).sum()))
    return output


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("outputs/paired_module_check"))
    parser.add_argument("--stage",choices=STAGES,default="smoke")
    parser.add_argument("--device",default="cuda")
    run=parser.add_mutually_exclusive_group()
    run.add_argument("--audit",action="store_true",help="tokenizer and assignment checks only")
    run.add_argument("--tiny",action="store_true",help="one forced-prefix software check only")
    args=parser.parse_args()
    repo=args.repo.resolve()
    source=load_repo(repo)
    import transformers as hf
    from binding_screen import model_for, freeze
    from pollution_run import Context
    from retention.plan import windows
    from design import digest, file_hash
    from recovery.storage import write_batch,read_batch
    model=args.model.resolve()
    tok=hf.AutoTokenizer.from_pretrained(str(model),local_files_only=True,use_fast=True)
    cfg=hf.AutoConfig.from_pretrained(str(model),local_files_only=True)
    if cfg.model_type not in ("qwen3","llama") or getattr(cfg,"use_sliding_window",False) or \
        "sliding_attention" in (getattr(cfg,"layer_types",None) or []) or cfg.num_hidden_layers<7:
        raise ValueError("Need a full attention Qwen3/Llama with at least 7 layers")
    pivot=min(cfg.num_hidden_layers-4,max(1,round(cfg.num_hidden_layers*2/3)))
    n,seed=STAGES[args.stage]
    settings=SimpleNamespace(part="track",study="source",n=n,seed=seed,style="native",chunk=512,
                             limit=80,protocol="shared" if args.tiny else "native",gap=6)
    if args.audit:
        for i in range(n):
            inputs(tok,settings,i,cfg.max_position_embeddings)
        print("PASS input audit only",n,"families",n*12,"pairs")
        return
    folder=args.out/model.name/args.stage
    if not args.tiny:
        try:
            revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
        except (subprocess.SubprocessError,OSError):
            revision="unknown"
        weights=sorted(model.glob("model*.safetensors")) or sorted(model.glob("pytorch_model*.bin"))
        if not weights:
            raise ValueError("missing model weights")
        meta=dict(model=str(model),stage=args.stage,device=args.device,args=vars(settings).copy(),
            weights={p.name:file_hash(p) for p in weights},
            configs={p.name:file_hash(p) for p in model.glob("*.json")},
            vocab=digest(sorted(tok.get_vocab().items())),chat_template=digest(tok.chat_template),
            revision=revision,code=source.hashes(),runner=file_hash(Path(__file__)),
            torch=str(torch.__version__),transformers=hf.__version__,pivot=pivot,
            far=list(windows(pivot,cfg.num_hidden_layers)["far"]),arms=list(ALL))
        freeze(folder,meta)
    ctx=None
    all_rows=[]
    for i in range(n):
        file=folder/f"{i:05d}.json.gz"
        if not args.tiny and file.exists():
            rows=read_batch(file)
        else:
            batch=inputs(tok,settings,i,cfg.max_position_embeddings)
            if ctx is None:
                ctx=Context(model_for(str(model),args.device),tok,settings)
                eos=ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos,list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            if args.tiny:
                settings.limit=31
                tiny=list(one_cell(ctx,batch,"back0","code",pivot,forced=True))
                assert len(tiny)==2 and all(len(row["arms"])==1+len(LIVE) for row in tiny)
                json.dumps(tiny,allow_nan=False)
                print("PASS forced prefix, both orders, hooks and decoding. No performance result.")
                return
            rows=[r for view in VIEWS for schema in ("code","flag")
                  for r in one_cell(ctx,batch,view,schema,pivot)]
            validate(rows,i)
            write_batch(file,rows)
        validate(rows,i)
        all_rows.extend(rows)
        print(model.name,i+1,"/",n,flush=True)
    table=report(all_rows)
    (folder/"summary.json").write_text(json.dumps(table,indent=2,allow_nan=False),encoding="utf8")
    print(folder/"summary.json")
    if any(v["matched"]<.95*v["pairs"] for v in table.values()):
        print("LOW COVERAGE. Inspect non-matched calls. Do not interpret missing edits as negative results.")


if __name__=="__main__":
    main()

