"""One model.model call per input. No continuation, counterfactual forward, cache edit or replay."""
from pathlib import Path
import argparse
import sys
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from screen_data import (HERE, MODEL, OUT, WED, DEC, D3, VIEWS, load_data, digest,
                         save, tokenize, inputs, rows)
from run_contextpollute_dual_gate_probe import get_pre_mlp_module
from run_contextpollute_gated_eval import build_atomic_tool_turns, score_trajectory_units, select_polluted_units
from d3_rope_unified import LowRankBilinearListwiseGate,score_units_d3,select_d3_units
from run_wed_locator_plus_d5 import verify_bundle,decision_probability
from run_r2_attention_native_detector import score_units_attention_native
from run_r11_copy_vs_retrieval_heads import identify_copy_and_retrieval_heads,score_units_by_head_circuit
from v17_common import (compute_unit_attention_attribution,entity_jaccard_and_recall,
                        get_current_user_text,get_unit_text_from_ids,logits_margin_and_entropy)
from v18_common import (compute_head_unit_attention,compute_logit_lens_drift,
                        compute_phase_gradient_attribution,compute_schema_dependency_protection)

CIRCUIT=OUT/"r11_calibration.json"


def gates(hidden):
    def load(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    dec,raw,wed=load(DEC),load(D3),load(WED)
    verify_bundle(wed,MODEL,hidden)
    if raw["d_model"]!=hidden or dec["decision_weight"].numel()!=hidden:
        raise ValueError("D3 dimensions")
    dl=list(map(int,raw["rcpt_layers"]))
    m=LowRankBilinearListwiseGate(hidden,n_layers=len(dl),rank=raw["rank"]).eval()
    m.load_state_dict(raw["full_state"])
    return dec,dl,m,wed


@torch.no_grad()
def capture(model,ids,watch=(),lens=False):
    """Capture final normalized Q and only the hidden states actually needed."""
    blocks=model.model.layers
    n=len(blocks)
    mid=max(1,min(n-1,int(n*.55)))
    q,h,middle={},{},[]
    hooks=[]
    def qhook(i):
        def save_q(mod,inp,out):
            # Qwen3 q_norm output has shape (1, T, n_q, D), before RoPE.
            if out.ndim!=4 or out.size(1)!=len(ids):
                raise RuntimeError("Unexpected q_norm layout")
            q[i]=out[:,-1:,:,:].transpose(1,2).detach().float().clone()
        return save_q
    def hhook(i):
        def save_h(mod,inp):
            h[i]=inp[0][0].detach().to("cpu",dtype=torch.float32)
        return save_h
    def save_mid(mod,inp):
        middle.append(inp[0][:,-1:,:].detach().clone())
    try:
        for i,block in enumerate(blocks):
            hooks.append(block.self_attn.q_norm.register_forward_hook(qhook(i)))
        for i in watch:
            hooks.append(get_pre_mlp_module(blocks[i]).register_forward_pre_hook(hhook(i)))
        if lens:
            hooks.append(blocks[mid].register_forward_pre_hook(save_mid))
        token_ids=torch.tensor([ids],dtype=torch.long,device=next(model.parameters()).device)
        out=model.model(input_ids=token_ids,use_cache=True,output_hidden_states=False)
        if len(q)!=n or set(h)!=set(watch):
            raise RuntimeError("Incomplete activation capture")
        if not lens:
            return out.past_key_values,q,h,None,None
        # Include only the midpoint and last token states. Never project the entire sequence.
        hidden=[None]*(n+1)
        hidden[mid]=middle[0]
        hidden[-1]=out.last_hidden_state[:,-1:,:]
        drift=compute_logit_lens_drift(model,hidden,mid_layer_frac=.55)
        margin_entropy=logits_margin_and_entropy(model.lm_head(hidden[-1])[0,0])
        return out.past_key_values,q,h,drift,margin_entropy
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def calibrate(model,tok,val,limit):
    poll,clean=[],[]
    paired=[]
    for row in val[:limit]:
        views=[tokenize(tok,*inputs(row,v)) for v in VIEWS]
        if not all(units for _,_,units in views):
            continue
        for (ids,_,units),acc in zip(views,(poll,clean)):
            kv,q,_,_,_=capture(model,ids)
            head=compute_head_unit_attention(q,kv,units,rope_theta=model.config.rope_theta,query_pos=len(ids)-1)
            acc.append(head.max(dim=2).values.cpu())
            del kv,q,head
        paired.append(row["id"])
        if len(paired)%10==0:
            print("R11 paired val",len(paired),flush=True)
    if not paired:
        raise ValueError("No paired calibration data")
    circ=identify_copy_and_retrieval_heads(torch.stack(poll).mean(0),torch.stack(clean).mean(0),
        top_k_copy=24,top_k_retrieval=24)
    circ.update(pairs=len(paired),val_limit=limit,paired_ids=paired,model=MODEL.name)
    return circ


def top(scores,protect,threshold):
    return sorted([i for i,v in enumerate(scores) if not protect[i]["protected"] and v>=threshold],
                  key=lambda i:scores[i],reverse=True)[:2]


@torch.no_grad()
def locate(model,tok,msgs,tools,bundles,circ,cache_flags=None):
    ids,ms,units=tokenize(tok,msgs,tools)
    dec,dl,net,wed=bundles
    wd,wr,dd=map(int,[wed["decision_layer"],wed["receipt_layer"],dec["decision_layer"]])
    kv,q,h,drift,(margin,entropy)=capture(model,ids,set([wd,wr,dd]+dl),True)
    last=len(ids)-1
    if kv.get_seq_length()!=len(ids):
        raise ValueError("Unexpected prefix length")
    common=dict(rope_theta=model.config.rope_theta,query_pos=last)
    masses=compute_unit_attention_attribution(q,kv,units,**common)["v_weighted_mass"]
    grad=compute_phase_gradient_attribution(q,kv,units,**common)["abs_phase_sens"]
    heads=compute_head_unit_attention(q,kv,units,**common)
    del kv,q
    c=score_units_by_head_circuit(heads,circ["copy_heads"],circ["retrieval_heads"],alpha=.8)
    user=get_current_user_text(msgs)
    history=[get_unit_text_from_ids(tok,ids,u) for u in units]
    recall=[entity_jaccard_and_recall(user,t)[1] for t in history]
    guard=compute_schema_dependency_protection(user,history,tools=tools)
    _,raw=score_units_attention_native(masses,recall,beta=0.,tau_abs=.30,max_units=2)
    _,entity=score_units_attention_native(masses,recall,beta=.85,tau_abs=.30,max_units=2)
    gate={
        "r2_attn_only":raw,
        "r2_attn_minus_entity":entity,
        "r2_attn_entity_conflict":entity if margin<=4.5 or entropy>=.45 else [],
        "r5_phase_grad":top(grad,guard,.002),
        "r7_logit_lens":top(masses,guard,float("-inf")) if drift["drifted"] or drift["js_div"]>=.25 else [],
        "r11_circuit":top(c,guard,.05),
    }
    # The cached candidate subset stays separate from the complete cohort.
    if cache_flags is not None:
        eligible=cache_flags["r12_unprotected"]
        gate["r8_schema_guard"]=sorted([i for i in eligible if masses[i]>=.15],key=lambda i:masses[i],reverse=True)[:2]
    def call(i,b):
        return decision_probability(h[i][-1],b["decision_weight"].float(),float(b["decision_bias"]))
    pc_d3,pc_wed=call(dd,dec),call(wd,wed)
    d3_scores=score_units_d3(msgs,ms,last,[h[i][:-1] for i in dl],net,build_atomic_tool_turns,
                             hq_list=[h[i][-1] for i in dl])
    wed_scores=[(sp,p) for sp,p,_ in score_trajectory_units(msgs,ms,last,h[wr][:-1],h[wr][-1],
        wed["receipt_weight"].float(),float(wed["receipt_bias"]),feature_mode=wed["receipt_feature_mode"],
        atomic_closure=True)]
    index={span:i for i,span in enumerate(units)}
    if any([span for span,_ in scores]!=units for scores in (d3_scores,wed_scores)):
        raise ValueError("Different historical units across gates")
    d3_sel=select_d3_units(d3_scores,threshold=.50,max_units=0)
    wed_sel=select_polluted_units(wed_scores,threshold=.55,margin_over_median=.08,max_masked_units=2)
    for name,sel,p in [("d3",d3_sel,pc_d3),("wed",wed_sel,pc_wed)]:
        gate[name+"_locator"]=[index[span] for span,_ in sel]
        gate[name+"_gated"]=gate[name+"_locator"] if p>=.50 else []
    return dict(selected=gate,n_units=len(units),length=len(ids),p_call_d3=pc_d3,p_call_wed=pc_wed,
                d3_prob=[p for _,p in d3_scores],wed_prob=[p for _,p in wed_scores],
                prefill_calls=1,generated_tokens=0)


def contract():
    return {p.name:digest(p) for p in (WED,DEC,D3,CIRCUIT,OUT/"input_audit.json",HERE/"locate.py")}


def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("r11","screen"))
    p.add_argument("--shard",type=int,choices=range(4),default=0)
    args=p.parse_args()
    val,test=load_data()
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    if args.stage=="screen":
        circ=json.loads(CIRCUIT.read_text())
        if circ["val_limit"]!=80 or not set(circ["paired_ids"])<={r["id"] for r in val[:80]}:
            raise ValueError("Wrong R11 calibration split")
        manifest=contract()
        dest=OUT/f"shards/locator.{args.shard}.jsonl"
        dest.parent.mkdir(parents=True,exist_ok=True)
        partial=rows(dest) if dest.exists() else []
        pairs=[(r,v) for r in test[args.shard::4] for v in VIEWS]
        expected=[(r["id"],v,r["provenance"]["seed_id"]) for r,v in pairs]
        if ([(r["sample_id"],r["view"],r["seed_id"]) for r in partial]!=expected[:len(partial)]
                or any(r["contract"]!=manifest for r in partial)):
            raise ValueError("Incompatible localization shard")
        if len(partial)==len(expected):
            return
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),device_map={"":0},dtype=torch.bfloat16,
                                              local_files_only=True,attn_implementation="sdpa").eval()
    if args.stage=="r11":
        save(CIRCUIT,calibrate(model,tok,val,80))
        return
    bundles=gates(model.config.hidden_size)
    if model.config.num_hidden_layers!=circ["n_layers"] or model.config.num_attention_heads!=circ["n_q_heads"]:
        raise ValueError("R11 model mismatch")
    aux={(r["sample_id"],r["view"]):r["selected"] for r in rows(OUT/"cached_initial.jsonl")}
    with dest.open("a",encoding="utf8") as stream:
        for i,(row,v) in enumerate(pairs[len(partial):],len(partial)+1):
            sid=row["id"]
            rec=locate(model,tok,*inputs(row,v),bundles,circ,aux.get((sid,v)))
            rec.update(sample_id=sid,view=v,seed_id=row["provenance"]["seed_id"],contract=manifest)
            stream.write(json.dumps(rec,allow_nan=False)+"\n")
            stream.flush()
            if i%10==0:
                print("localization",i,"/",len(pairs),flush=True)


if __name__=="__main__":
    main()
