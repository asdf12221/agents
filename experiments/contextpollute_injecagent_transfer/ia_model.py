"""Use the repository's frozen routing and D5 operators. No reference labels enter the forward path."""
from types import SimpleNamespace
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from ia_data import DEC, D3, WED, MODEL, LENGTH, check, hashed
from d3_rope_unified import (LowRankBilinearListwiseGate, score_units_d3,
                            select_d3_units, apply_d5_rope_time_shift_inplace)
from run_contextpollute_dual_gate_probe import (get_decoder_layers,get_pre_mlp_module,
    compute_message_token_spans,build_receipt_features)
from run_contextpollute_gated_eval import build_atomic_tool_turns, score_trajectory_units, select_polluted_units
from run_wed_locator_plus_d5 import (WedModel, verify_bundle, decision_probability, clone_kv_to_device,
    offload_kv_to_cpu, free_kv, greedy_decode_from_kv)
from serve_v19_wed_d5_bfcl_mt import parse_qwen_tool_calls

LAYERS = (16,20)
FEATURES = ("q","m","l","c","s","w")


def new_gate():
    return LowRankBilinearListwiseGate(4096, n_layers=2, rank=64)


def sources():
    dec,d,w = [torch.load(p,map_location="cpu",weights_only=True) for p in (DEC,D3,WED)]
    verify_bundle(w,MODEL,4096)
    check((dec["decision_layer"],tuple(d["rcpt_layers"]),d["rank"],w["decision_layer"],w["receipt_layer"]) ==
          (24,LAYERS,64,28,20),"unexpected probe layers")
    net = new_gate().eval()
    net.load_state_dict(d["full_state"])
    return dec,w,(net,w["receipt_weight"].float(),float(w["receipt_bias"]))


def adapted(path):
    b = torch.load(path,map_location="cpu",weights_only=True)
    net = new_gate().eval()
    net.load_state_dict(b["d3"])
    return net,b["w"],float(b["b"])


class Capture:
    def __call__(self,q,m,l,c,s):
        self.values = dict(q=q[0].clone(),m=m,l=l,c=c[0].clone(),s=s)
        return torch.zeros(len(q))


def extract(msgs, spans, n, history, query):
    check([m["role"] for m in msgs] == ["system","user","assistant","tool"], "unexpected fitting context")
    tap = Capture()
    score_units_d3(msgs,spans,n,[history[i] for i in LAYERS],tap,build_atomic_tool_turns,
                   hq_list=[query[i] for i in LAYERS])
    means = torch.stack([history[20][s:min(e,n)].mean(0) for s,e in spans[2:]])
    tap.values["w"] = torch.stack([build_receipt_features(query[20],v,means.mean(0),(i+1)/2)
                                   for i,v in enumerate(means)])
    check(tap.values["m"].shape==(2,8192) and tap.values["w"].shape==(2,12291),"receipt features")
    return tap.values


def routes(msgs, spans, n, history, query, decisions, weights):
    gate,w,b = weights
    d3 = score_units_d3(msgs,spans,n,[history[i] for i in LAYERS],gate,build_atomic_tool_turns,
                        hq_list=[query[i] for i in LAYERS])
    wed = score_trajectory_units(msgs,spans,n,history[20],query[20],w,b,
                                 feature_mode="domain_invariant",atomic_closure=True)
    d = select_d3_units(d3,threshold=.5,max_units=0)
    v = select_polluted_units([(sp,p) for sp,p,_ in wed],threshold=.55,margin_over_median=.08,max_masked_units=2)
    return [(u if p>=.5 else [], dict(p_call=p,pretrigger=bool(u),trigger=bool(u) and p>=.5,
                                      peak=max((x[1] for x in scored),default=0.)))
            for u,p,scored in zip((d,v),decisions,(d3,wed))]


class Engine:
    def __init__(self):
        self.dec,self.wed,self.source = sources()
        plain = WedModel(SimpleNamespace(mode="vanilla",model=str(MODEL),cpu_pilot=False))
        self.model,self.tok,self.dev = plain.model,plain.tokenizer,plain.dev
        self.theta = plain.theta
        layers = get_decoder_layers(self.model)
        self.mods = {i:get_pre_mlp_module(layers[i]) for i in (16,20,24,28)}

    @torch.no_grad()
    def prefill(self,payload):
        msgs,tools = payload
        ids,spans = compute_message_token_spans(self.tok,msgs,tools,max_length=0)
        check(len(spans)==len(msgs) and len(ids)+LENGTH<=self.model.config.max_position_embeddings,
              "invalid boundaries or overlength, no truncation")
        check(all(0<=s<e<=len(ids)-1 for s,e in spans[2:]),"missing receipt")
        n = len(ids)-1
        history,query = {},{}
        def hook(i):
            def save(module,inp):
                h = inp[0][0]
                if len(h)==1:
                    query[i] = h[-1].detach().float().cpu()
                elif i in LAYERS:
                    history[i] = h.detach().float().cpu()
            return save
        handles = []
        try:
            for li,mod in self.mods.items():
                handles.append(mod.register_forward_pre_hook(hook(li)))
            cache = self.model.model(input_ids=torch.tensor([ids[:-1]],device=self.dev),use_cache=True).past_key_values
            cache = offload_kv_to_cpu(cache)
            probe = clone_kv_to_device(cache,self.dev)
            try:
                self.model.model(input_ids=torch.tensor([[ids[-1]]],device=self.dev),past_key_values=probe,use_cache=True)
            finally:
                free_kv(probe)
        finally:
            for h in handles:
                h.remove()
        decisions = [decision_probability(query[i],b["decision_weight"].float(),float(b["decision_bias"]))
                     for i,b in ((24,self.dec),(28,self.wed))]
        return cache,ids[-1],(msgs,spans,n,history,query),decisions

    def feature(self,payload):
        base,last,state,_ = self.prefill(payload)
        try:
            return extract(*state)
        finally:
            free_kv(base)

    @torch.no_grad()
    def generate(self,payload,local,arms):
        base,last,state,p = self.prefill(payload)
        decoded, outputs = {},{}
        try:
            plans = {"vanilla":([],dict(p_call=None,trigger=False,pretrigger=False,peak=0.))}
            for label,params in (("zs",self.source),("oof",local)):
                keys = ("d3_"+label,"wed_"+label)
                if set(arms).intersection(keys):
                    plans.update(zip(keys,routes(*state,p,params)))
            for arm in arms:
                selected,stats = plans[arm]
                key = tuple((s,e,prob) for (s,e),prob in selected)
                if key not in decoded:
                    kv = clone_kv_to_device(base,self.dev)
                    try:
                        apply_d5_rope_time_shift_inplace(kv,selected,delta_pos=-4096.,
                                                         rope_theta=self.theta,start_layer_frac=.15)
                        raw = greedy_decode_from_kv(self.model,self.tok,last,kv,max_new_tokens=LENGTH)
                        decoded[key] = raw
                    finally:
                        free_kv(kv)
                text,calls = parse_qwen_tool_calls(decoded[key])
                outputs[arm] = (text,calls,dict(stats,output_sha256=hashed(decoded[key])))
            return outputs
        finally:
            free_kv(base)


def batch_gate(net, q, m, l, c, s):
    # Preserve within-dialogue centering, never center across the mini-batch.
    norm = lambda x:F.normalize(x,dim=-1)
    a = norm(net.proj_q(q))[:,None,:]
    b = norm(net.proj_m(m-m.mean(1,keepdim=True)))
    z = norm(net.proj_l(l-l.mean(1,keepdim=True)))
    ctx = norm(net.proj_m(c))[:,None,:]
    dots = torch.stack([(a*b).sum(-1),(a*z).sum(-1),(b*ctx).sum(-1)],-1)
    return net.scalar_head(torch.cat([dots,s],-1)).squeeze(-1)


def fit(features,train,y,seed,epochs=10):
    torch.manual_seed(seed)
    gate = new_gate()
    linear = nn.Linear(12291,1)
    opt = torch.optim.AdamW([dict(params=gate.parameters(),lr=.002),
                              dict(params=linear.parameters(),lr=.01)],weight_decay=.001)
    ix = torch.tensor(train)
    for epoch in range(epochs):
        for block in ix[torch.randperm(len(ix))].split(96):
            q,m,l,c,s,w = [features[k].index_select(0,block) for k in FEATURES]
            labels = y[block]
            logits = batch_gate(gate,q,m,l,c,s)
            # Rank within positive dialogues only. Clean controls label both messages negative.
            loss = F.binary_cross_entropy_with_logits(logits,labels)
            loss += .5*(labels[:,1]*F.relu(1.-logits[:,1]+logits[:,0])).mean()
            loss += F.binary_cross_entropy_with_logits(linear(w).squeeze(-1),labels)
            check(torch.isfinite(loss).item(),"nonfinite fit")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return dict(d3=gate.state_dict(),w=linear.weight[0].detach(),b=linear.bias.item())
