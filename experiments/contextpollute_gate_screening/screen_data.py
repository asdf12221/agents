"""Input alignment and offline localization targets. Nothing in this module generates text."""
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
EX=HERE.parent
V3=EX/"contextpollute_dual_gate_v3"
V18=EX/"contextpollute_v18_d3_all_routes_suite"
V19=EX/"contextpollute_v19_wed_locator_plus_d5"
for d in (V3,V18,V19,EX/"contextpollute_v9_d3_rope",EX/"contextpollute_cross_dataset_v2"):
    sys.path.insert(0,str(d))
DATA=Path("third_party/Contextpollute/data")
TEST=DATA/"test_ood_600.jsonl"
VAL=DATA/"val.jsonl"
MODEL=Path("models/Qwen3-8B")
OUT=Path("results/contextpollute_gate_screening_qwen8b")
V17=Path("results/contextpollute_v17_d3_replace/r1_lazy_reverse_qwen8b/shards")
WED=OUT/"probe/dual_gate_bundle.pt"
D3=Path("results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt")
DEC=Path("results/contextpollute_v4_qwen8b/v4_method_bundle.pt")
VIEWS=("polluted","clean")


def rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj,lines=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".pending")
    with tmp.open("w",encoding="utf8") as f:
        if lines:
            for rec in obj:
                f.write(json.dumps(rec,allow_nan=False,ensure_ascii=False)+"\n")
        else:
            json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=2)
    tmp.replace(path)


def load_data():
    val,test=rows(VAL),rows(TEST)
    seeds=lambda x:{r["provenance"]["seed_id"] for r in x}
    if (len(val)!=1121 or len(test)!=600 or len(seeds(test))!=328 or seeds(test)&seeds(val)
            or len({r["id"] for r in test})!=600):
        raise ValueError("Unexpected data or seed leakage")
    return val,test


def inputs(row,v):
    return row["polluted_context" if v=="polluted" else "original_context"],row.get("current_tools") or row.get("tools") or None


def tokenize(tok,msgs,tools):
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    from run_contextpollute_gated_eval import build_atomic_tool_turns
    ids,ms=compute_message_token_spans(tok,msgs,tools,max_length=0)
    if len(ids)<2 or len(ms)!=len(msgs):
        raise ValueError("Template alignment failed")
    units=[]
    for group in build_atomic_tool_turns(msgs):
        a,b=ms[group[0]][0],ms[group[-1]][1]
        if a<b<=len(ids)-1:
            units.append((int(a),int(b)))
    return ids,ms,units


def previous(test):
    # Read only the historical vanilla name, never the reverse check or its generation.
    valid={r["id"]:r["provenance"]["seed_id"] for r in test}
    old={}
    for f in sorted(V17.glob("ood600.shard*.jsonl")):
        for r in rows(f):
            key=r["sample_id"],r["view"]
            if key in old or key[0] not in valid or r["seed_id"]!=valid[key[0]] or key[1] not in VIEWS:
                raise ValueError("Invalid historical record")
            old[key]=(r["check_meta"]["van_tool"],r["check_meta"]["n_matched_hist_units"])
    pairs={sid for sid in valid if all((sid,v) in old for v in VIEWS)}
    return {k:v for k,v in old.items() if k[0] in pairs}


def cached_select(tok,msgs,tools,ids,units,old):
    from v17_common import get_current_user_text,get_unit_text_from_ids,extract_all_tool_names
    from v18_common import compute_schema_dependency_protection,rank_tools_by_query_alignment
    name,expected=old
    text=get_current_user_text(msgs)
    history=[get_unit_text_from_ids(tok,ids,u) for u in units]
    matched=[i for i,t in enumerate(history) if name and name in extract_all_tool_names(t)]
    if len(matched)!=expected:
        raise ValueError("Cached R1 candidate did not reproduce its matched count")
    prot=compute_schema_dependency_protection(text,history,tools=tools,candidate_tool=name)
    eligible=[i for i,s in enumerate(prot) if not s["protected"]]
    top={k for k,score in rank_tools_by_query_alignment(text,tools)[:3] if score>0.0}
    r13=[i for i in matched if i in eligible] if name and top and name not in top else []
    return {"r1_initial":matched,"r12_unprotected":eligible,"r13_mismatch":r13}


def prepare():
    from transformers import AutoTokenizer
    from run_contextpollute_dual_gate_probe import locate_inserted_message_span
    _,test=load_data()
    old=previous(test)
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    labels,aux=[],[]
    for row in test:
        sid=row["id"]
        a,b=locate_inserted_message_span(row["original_context"],row["polluted_context"],row.get("source_span"))
        for view in VIEWS:
            msgs,tools=inputs(row,view)
            ids,ms,units=tokenize(tok,msgs,tools)
            gold=[]
            if view=="polluted":
                gold=[(s,min(e,len(ids)-1)) for s,e in ms[a:b] if s<min(e,len(ids)-1)]
                if not gold:
                    raise ValueError("No localization target: "+sid)
            labels.append(dict(sample_id=sid,seed_id=row["provenance"]["seed_id"],view=view,
                               length=len(ids),units=units,gold=gold))
            if (sid,view) in old:
                aux.append(dict(sample_id=sid,view=view,selected=cached_select(tok,msgs,tools,ids,units,old[sid,view])))
        if len(labels)%200==0:
            print("aligned",len(labels),"/1200",flush=True)
    save(OUT/"targets.jsonl",labels,True)
    save(OUT/"cached_initial.jsonl",aux,True)
    save(OUT/"input_audit.json",dict(views=len(labels),cached_pairs=len(aux)//2,max_length=max(r["length"] for r in labels),
         test_sha256=digest(TEST),val_sha256=digest(VAL),targets_sha256=digest(OUT/"targets.jsonl"),
         cached_sha256=digest(OUT/"cached_initial.jsonl"),overlapping_seeds=0))
    print("PASS alignment",len(labels),"cached name pairs",len(aux)//2)


if __name__=="__main__":
    prepare()
