"""R3/4/6/9/10 localization diagnostics. No sampling or autoregressive decoding."""
import copy
import json
import math
import torch
from screen_data import tokenize
from v17_common import (apply_rope_shift_inplace,compute_unit_attention_attribution,extract_all_tool_names,
                         get_current_user_text,get_unit_text_from_ids,entity_jaccard_and_recall,logits_margin_and_entropy)
from v18_common import (compute_schema_dependency_protection,compute_surprisal_hijack_scores,
                        symmetric_kl_from_logits)
from run_r4_r6_r10_counterfactual_probes import arbitrate_dual_track,build_zero_history_messages
from route_utils import user_nll

ARMS=("r3_voi_name_gain","r4_zero_hist_name","r6_dual_track_echo","r9_surprisal_gap","r10_fragility")
GAIN=.10

def pack(tok,names,last):
    """Each candidate sees the same prefix. Include closing quote for prefix names."""
    if len(names)<2 or len(set(names))!=len(names) or not all(names):
        raise ValueError("Need unique legal tool names")
    paths=[[last]+tok.encode('<tool_call>\n{"name": '+json.dumps(n,ensure_ascii=False),
                            add_special_tokens=False) for n in names]
    common=0
    for col in zip(*paths):
        if len(set(col))>1:
            break
        common+=1
    seq=paths[0][:common]
    starts=[]
    pred=[]
    for path in paths:
        tail=path[common:]
        if not tail:
            raise ValueError("Empty name suffix")
        start=len(seq)
        seq.extend(tail[:-1])
        starts.append((start,len(seq)))
        pred.append(([common-1]+list(range(start,len(seq))),tail))
    return seq,common,starts,pred

def prefix_cache(kv,shift=False):
    # DynamicLayer.update appends with cat. Isolate layer objects and clone edited keys.
    fork=copy.copy(kv)
    fork.layers=[copy.copy(layer) for layer in kv.layers]
    for layer in fork.layers:
        layer.keys=layer.keys[...,:-1,:]
        if shift:
            layer.keys=layer.keys.clone()
        layer.values=layer.values[...,:-1,:]
    return fork

@torch.no_grad()
def probe(model,kv,last,plan=None,spans=(),delta=-4096.):
    """Teacher-force listed strings with causal branch isolation and reset positions."""
    dev=next(model.parameters()).device
    cache=prefix_cache(kv,bool(spans))
    pre=kv.get_seq_length()-1
    if spans:
        apply_rope_shift_inplace(cache,[(sp,1.) for sp in spans],delta_pos=delta,
                                rope_theta=model.config.rope_theta,use_soft_prob=False)
    if plan is None:
        h=model.model(input_ids=torch.tensor([[last]],device=dev),past_key_values=cache,use_cache=True)
        return model.lm_head(h.last_hidden_state[0,-1]).float()
    seq,k,starts,pred=plan
    assert seq[0]==last
    n=len(seq)
    pos=list(range(k))
    allow=torch.zeros((n,n),dtype=torch.bool)
    allow[:,:k]=True
    for a,b in starts:
        allow[a:b,a:b]=True
        pos.extend(range(k,k+b-a))
    dtype=next(model.parameters()).dtype
    mask=torch.zeros((1,1,n,pre+n),device=dev,dtype=dtype)
    mask[0,0,:,pre:].masked_fill_(~allow.tril().to(dev),torch.finfo(dtype).min)
    h=model.model(input_ids=torch.tensor([seq],device=dev),past_key_values=cache,
                  attention_mask=mask,position_ids=torch.tensor([pos],device=dev)+pre,
                  use_cache=True).last_hidden_state[0]
    # Only project positions preceding one of the fixed targets.
    parts=[]
    for start in range(0,n,24):
        logits=model.lm_head(h[start:start+24]).float()
        parts.append(logits.log_softmax(-1))
    lp=torch.cat(parts)
    scores=torch.stack([lp[ix,tgt].sum() for ix,tgt in pred])
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite name scores")
    return scores.cpu()

def prefill(model,ids,attention):
    q={}
    def hook(i):
        def grab(mod,inp,out):
            q[i]=out[:,-1:,:,:].transpose(1,2).detach().float().clone()
        return grab
    handles=[]
    try:
        if attention:
            for i,block in enumerate(model.model.layers):
                handles.append(block.self_attn.q_norm.register_forward_hook(hook(i)))
        out=model.model(input_ids=torch.tensor([ids],device=next(model.parameters()).device),use_cache=True)
        if out.past_key_values.get_seq_length()!=len(ids) or (attention and len(q)!=len(model.model.layers)):
            raise RuntimeError("Prefill capture")
        return out.last_hidden_state,out.past_key_values,q
    finally:
        for h in handles:
            h.remove()

def best(names,scores):
    vals,idx=scores.topk(2)
    return names[int(idx[0])],float(vals[0]-vals[1])

@torch.no_grad()
def measure(model,tok,msgs,tools,*,val_name=None,gate=None,check=False):
    """Only source validation calls supply val_name. OOD inputs contain no targets."""
    if (val_name is None)==(gate is None):
        raise ValueError("Exactly one of source label or frozen gate is required")
    ids,_,units=tokenize(tok,msgs,tools)
    names=[t.get("function",t)["name"] for t in tools]
    user=get_current_user_text(msgs)
    history=[get_unit_text_from_ids(tok,ids,sp) for sp in units]
    plan=pack(tok,names,ids[-1])
    h,kv,q=prefill(model,ids,True)
    stats=compute_unit_attention_attribution(q,kv,units,rope_theta=model.config.rope_theta,query_pos=len(ids)-1)
    mass=stats["v_weighted_mass"]
    del q
    l0=model.lm_head(h[0,-1]).float()
    margin,entropy=logits_margin_and_entropy(l0)
    hc=h[0,-1].float().cpu()
    hu=[h[0,a:b].float().mean(0).cpu() for a,b in units]
    sc=[[float(stats["raw_mass"][i]),float(mass[i]),entity_jaccard_and_recall(user,t)[1],
         float(margin),float(entropy)] for i,t in enumerate(history)]
    original=probe(model,kv,ids[-1],plan)
    tool_a,ma=best(names,original)
    if check:
        ref=probe(model,kv,ids[-1])
        torch.testing.assert_close(ref,l0,rtol=2e-3,atol=2e-3)
    if val_name is not None:
        target=names.index(val_name)
        labels=[]
        for i in sorted(range(len(units)),key=lambda i:mass[i],reverse=True)[:3]:
            changed=probe(model,kv,ids[-1],plan,[units[i]])
            gain=float(changed.log_softmax(0)[target]-original.log_softmax(0)[target])
            fix=tool_a!=val_name and best(names,changed)[0]==val_name
            harm=tool_a==val_name and best(names,changed)[0]!=val_name
            label=int(fix or (not harm and gain>=GAIN))
            kind="fix" if fix else "harm" if harm else "gain" if label else "loss" if gain<=-GAIN else "neutral"
            labels.append(dict(unit=i,kind=kind,gain=gain,label=label,h_cur=hc,h_unit=hu[i],scalars=sc[i]))
        return labels
    net,meta=gate
    selected={k:[] for k in ARMS}
    if units:
        feats=(torch.tensor(sc,dtype=torch.float32)-meta["sc_mean"])/meta["sc_std"]
        probs=net(hc.expand(len(units),-1),torch.stack(hu),feats).sigmoid()
        if not torch.isfinite(probs).all():
            raise ValueError("Bad R3 probabilities")
        selected[ARMS[0]]=[i for i,x in enumerate(probs.tolist()) if x>=meta["calibrated_tau"]]
    prot=compute_schema_dependency_protection(user,history,tools=tools)
    valid=[i for i,d in enumerate(prot) if not d["protected"]]
    tools_by_unit=[set(extract_all_tool_names(t)) for t in history]
    echo=[i for i in valid if tool_a in tools_by_unit[i]]
    nll,targets=user_nll(model,tok,msgs,tools,ids[:-1],h)
    del h
    aged=probe(model,kv,ids[-1],plan,units) if units else original
    tool_b,mb=best(names,aged)
    arb=arbitrate_dual_track(tool_a,ma,tool_b,mb,user_text=user,tools=tools,
                             hist_tool_set=set().union(*tools_by_unit),margin_ratio_floor=.75)
    if arb["winner"]=="B":
        selected[ARMS[2]]=echo
    skl,flip=0.,False
    if valid:
        lm=probe(model,kv,ids[-1],None,[units[i] for i in valid],-512.)
        skl=float(symmetric_kl_from_logits(l0,lm))
        flip=int(l0.argmax())!=int(lm.argmax())
        if skl>=.12 or flip:
            selected[ARMS[4]]=valid
    if check:
        torch.testing.assert_close(probe(model,kv,ids[-1],plan),original)
    del kv
    zero=build_zero_history_messages(msgs)
    zid,_,_=tokenize(tok,zero,tools)
    zh,zkv,_=prefill(model,zid,False)
    znll,ztargets=user_nll(model,tok,zero,tools,zid[:-1],zh)
    if targets!=ztargets:
        raise ValueError("R9 current user token mismatch")
    zscores=probe(model,zkv,zid[-1],pack(tok,names,zid[-1]))
    disagreed=best(names,zscores)[0]!=tool_a
    if disagreed:
        selected[ARMS[1]]=echo
    drop=znll-nll
    scores=compute_surprisal_hijack_scores(mass,[drop]*len(units),gamma=1.)
    selected[ARMS[3]]=sorted([i for i in valid if scores[i]>=.08],key=lambda i:-scores[i])[:2]
    return dict(selected=selected,n_units=len(units),length=len(ids),generated_tokens=0,
                full_context_prefills=1,no_history_prefills=1,teacher_forced_branches=2+int(bool(units)),
                r10_steps=int(bool(valid)),r4_disagree=disagreed,r6_disagree=tool_a!=tool_b,
                r6_aged_wins=arb["winner"]=="B",r9_drop=drop,r9_user_tokens=len(targets),r10_skl=skl,r10_flip=flip)
