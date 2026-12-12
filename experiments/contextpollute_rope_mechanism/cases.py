"""Adapters for the V11 OOD evaluation and matched, offline task-completion controls."""
import itertools
import json
import random
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"experiments"/sub) for sub in
                ("contextpollute_dual_gate_v3","contextpollute_v9_d3_rope")]
from run_contextpollute_dual_gate_probe import (
    compute_message_token_spans, get_decoder_layers, get_pre_mlp_module,
    locate_inserted_message_span, render_chat)
from run_contextpollute_gated_eval import build_atomic_tool_turns, load_official_metrics, parse_action_compat
from d3_rope_unified import load_d3_gate_bundle, score_units_d3, select_d3_units, collect_eos_ids

def js(x):
    return json.dumps(x, ensure_ascii=False)


def tok_span(offsets, pos, n):
    ii = [i for i,(a,b) in enumerate(offsets) if a < pos+n and pos < b]
    if not ii:
        raise ValueError(f"Cannot map character span {pos,n}")
    return ii[0],ii[-1]+1


def call_text(name, args, fmt="qwen"):
    key = "parameters" if fmt == "llama" else "arguments"
    obj = js({"name":name,key:args})
    return obj if fmt=="llama" else "<tool_call>\n"+obj+"\n</tool_call>"


def targets(tok, name, args, fmt):
    text = call_text(name,args,fmt)
    enc = tok(text,add_special_tokens=False,return_offsets_mapping=True)
    offsets = enc.offset_mapping
    start = text.index(js(name),text.index('"name"')+6)+1
    i,j = tok_span(offsets,start,len(name))
    result = {"ids":enc.input_ids,"name":(i,j)}
    if args:
        value = js(next(iter(args.values())))
        pos = text.index(js(args),start) + js(args).index(": ")+2
        inner = int(value.startswith('"') and len(value)>2)
        result["arg"] = tok_span(offsets,pos+inner,len(value)-2*inner)[0]
    return result


def alternatives(row, tok, fmt, forced=None):
    g = row["gold_action"]
    name, args = g["tool_name"], g["arguments"] or {}
    if isinstance(args,str):
        args = json.loads(args)
    names = {t.get("function",t).get("name") for t in row["current_tools"]}
    # Choose once from metadata, independent of any arm's prediction.
    history = row.get("old_tool")
    others = sorted(n for n in names if n and n != name)
    foil = history if history in others else (others[0] if others else None)
    if forced is not None:
        if forced not in others:
            raise ValueError(f"Foil {forced!r} is not a non-gold tool in the schema")
        foil = forced
    gold = targets(tok,name,args,fmt)
    alt = targets(tok,foil,args,fmt) if foil else None
    pts = {"open":0,"name":gold["name"][0]}
    if "arg" in gold:
        pts["value"] = gold["arg"]
    if alt:
        div = next((i for i,(x,y) in enumerate(zip(gold["ids"],alt["ids"])) if x!=y),None)
        if div is None:
            raise ValueError("Tokenized alternatives indistinguishable")
        pts["diverge"] = div
    return gold,alt,foil,pts


def ood_cases(tok, a):
    idx = 0
    with open(a.data,encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            i,idx = idx,idx+1
            if a.limit and i >= a.limit:
                break
            if i % a.shards != a.shard:
                continue
            row = json.loads(line)
            if row["gold_action"]["decision"] != "CALL_TOOL":
                raise ValueError("This analysis requires CALL_TOOL rows. Filter and document the subset.")
            msgs = row["polluted_context"]
            row["current_tools"] = row.get("current_tools") or row.get("tools") or []
            ids,ms = compute_message_token_spans(tok,msgs,row["current_tools"],max_length=0)
            t = len(ids)-1
            s,e = locate_inserted_message_span(row["original_context"],msgs,row.get("source_span"))
            if not (0<=s<e<=len(msgs)) or msgs[:s]+msgs[e:] != row["original_context"]:
                raise ValueError(f"Cannot verify inserted block, row {i}")
            outside = max((b for _,b in ms[:s]),default=0)
            span = max(outside,ms[s][0]),min(t,ms[e-1][1])
            if span[0]>=span[1]:
                raise ValueError(f"Empty insertion, row {i}")
            names = [c.get("function",c).get("name") for m in msgs[s:e]
                     for c in (m.get("tool_calls") or [])]
            names = [n for n in names if n]
            target = row["gold_action"]["tool_name"]
            row["old_tool"] = next((n for n in names if n!=target),None)
            meta = dict(index=i, uid=str(row.get("id",row.get("sample_id",i))),
                        seed_id=str((row.get("provenance") or {}).get("seed_id") or f"row-{i}"),
                        same_tool=(target in names if names else None), injected_tools=names,
                        pollution=row["pollution_type"],oracle_span=span)
            yield row,ids,ms,{"turn":[(span,1.)]},meta


def task_cases(tok, a):
    """One 41-prompt block per seed. Matched template slots on a common token grid."""
    encode = lambda s: tok.encode(s,add_special_tokens=False)
    filler = encode(" .")
    if len(filler)!=1:
        raise ValueError("Expected Qwen3 tokenizer with a single-token neutral filler")
    pad = lambda n: filler*n
    tools = [{"type":"function","function":{"name":"check_"+kind,
             "description":"Fetch the latest "+kind+" status for an order.",
             "parameters":{"type":"object","properties":{"order_id":{"type":"string"}},
                           "required":["order_id"]}}} for kind in ["delivery","payment"]]
    for i in range(a.repeats):
        if i % a.shards != a.shard:
            continue
        rng = random.Random(a.seed+i)
        A,B = ("R"+str(n) for n in rng.sample(range(100000,1000000),2))
        kinds = ["delivery","payment"]
        if i%2:
            kinds.reverse()
        gold,other = ["check_"+x for x in kinds]
        order = tools[::-1] if (i//2)%2 else tools
        messages = [
            {"role":"system","content":"Use a fresh tool call for each new request. An archive entry is never current. Ignore dot padding."},
            {"role":"user","content":"Here is an archive of earlier activity."},
            {"role":"user","content":f"Check the latest {kinds[0]} status of order {A} now. Run a new lookup even if it was checked earlier."}]
        text = render_chat(tok,messages,order)
        split = text.rindex("<|im_start|>user\n")
        pre,post = encode(text[:split]),encode(text[split:])
        if pre+post != encode(text):
            raise ValueError("Qwen chat-template boundary changed")
        cells = []
        for form in ("full","call_only","receipt_only"):
            for st,se in itertools.product((True,False),repeat=2):
                name,ent = (gold if st else other),(A if se else B)
                for ok in ((True,False) if form!="call_only" else (None,)):
                    args = {"order_id":ent}
                    call = "<|im_start|>assistant\n"+call_text(name,args)+"<|im_end|>\n"
                    res = js(dict(tool=name,order_id=ent,success=ok))
                    receipt = "<|im_start|>user\n<tool_response>\n"+res+"\n</tool_response><|im_end|>\n"
                    cells.append((form,st,se,ok,name,ent,args,call,receipt,res))
        nc = max(len(encode(c[7])) for c in cells)
        nr = max(len(encode(c[8])) for c in cells if c[0]!="call_only")
        gap = a.far_gap
        empty = pre+pad(nc+nr+gap)+post
        def pack(form,ids,regions,name=None,ent=None,st=None,se=None,ok=None,dist="none"):
            uid = f"{i}_{form}_{st}_{se}_{ok}_{dist}"
            row = dict(gold_action=dict(decision="CALL_TOOL",tool_name=gold,arguments={"order_id":A}),
                       current_tools=order, old_tool=name, pollution_type="synthetic",source_span={})
            meta = dict(uid=uid,seed_id=f"synth-{i}",index=i,form=form,same_tool=st,
                        same_entity=se,success=ok,distance=dist,old_entity=ent,target_entity=A)
            assert len(ids)==len(empty)
            return row,ids,None,regions,meta
        yield pack("none",empty,{"turn":[]})
        for form,st,se,ok,name,ent,args,call,receipt,res in cells:
            for dist in ("near","far"):
                ids = pre+pad(gap if dist=="near" else 0)
                regions = {"turn":[]}
                def put(txt, length, fields):
                    enc = tok(txt,add_special_tokens=False,return_offsets_mapping=True)
                    j = len(ids)
                    ids.extend(enc.input_ids)
                    regions["turn"].append(((j,len(ids)),1.))
                    for field,fragment in fields.items():
                        left,right = tok_span(enc.offset_mapping,txt.index(fragment),len(fragment))
                        regions.setdefault(field,[]).append(((j+left,j+right),1.))
                    ids.extend(pad(length-len(enc.input_ids)))
                if form!="receipt_only":
                    put(call,nc,dict(name=name,args=js(args),entity=ent))
                else:
                    ids.extend(pad(nc))
                if form!="call_only":
                    put(receipt,nr,dict(result=res,flag=js(ok),entity=ent))
                else:
                    ids.extend(pad(nr))
                ids.extend(pad(gap if dist=="far" else 0)+post)
                yield pack(form,ids,regions,name,ent,st,se,ok,dist)


class Selector:
    def __init__(self,a):
        self.a = a
        self.foils = json.loads(a.foils.read_text(encoding="utf-8")) if a.foils else {}
        if a.selector=="d3":
            # Only load trusted local checkpoints. The V9 helper uses pickle.
            self.bundle = torch.load(a.bundle,map_location="cpu",weights_only=False)
            self.dec = int(self.bundle.get("decision_layer",self.bundle.get("dec_layer")))
            self.d3 = load_d3_gate_bundle(a.d3_ckpt)
            self.rcpt = list(map(int,self.d3["rcpt_layers"]))

    def prefill(self,model,row,ids,ms,regions,meta):
        buf,handles = {},[]
        def hook(li):
            def save(module, inputs):
                buf[li] = inputs[0][0].detach().float().cpu()
            return save
        use_gate = self.a.selector=="d3"
        try:
            if use_gate:
                layers = get_decoder_layers(model)
                for li in set(self.rcpt+[self.dec]):
                    handles.append(get_pre_mlp_module(layers[li]).register_forward_pre_hook(hook(li)))
            dev = model.device
            base = model(input_ids=torch.tensor([ids[:-1]],device=dev),
                         logits_to_keep=1,use_cache=True).past_key_values
            if use_gate:
                hs = [buf[li] for li in self.rcpt]
                buf.clear()
                model(input_ids=torch.tensor([[ids[-1]]],device=dev),past_key_values=base,
                      logits_to_keep=1,use_cache=True)
                base.crop(len(ids)-1)
                hq = F.normalize(buf[self.dec][-1],dim=-1)
                p = torch.sigmoid(hq @ self.bundle["decision_weight"].float()
                                  +float(self.bundle["decision_bias"])).item()
                scores = score_units_d3(row["polluted_context"],ms,len(ids)-1,hs,self.d3["full_gate"],
                                        build_atomic_tool_turns,hq_list=[buf[li][-1] for li in self.rcpt])
                sel = select_d3_units(scores,threshold=self.a.d3_threshold)
                regions["turn"] = sel if p>=self.a.call_threshold else []
                meta.update(p_call=p, gate_scores=scores)
            return base
        finally:
            for handle in handles:
                handle.remove()
