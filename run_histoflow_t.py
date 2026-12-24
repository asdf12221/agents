"""Five-checkpoint HistoFlow-T pilot. Local checkpoints only."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess

import torch
import transformers as hf

from action_control.learn import save
from action_control.tasks import STAGES
from binding_screen import freeze, model_for
from design import file_hash, dump
from pollution_run import Context
from histoflow_role.features import probe_layers
from histoflow_role.trajectory_data import families
from histoflow_role.trajectory_probe import collect, verify, STAGES as POINTS
from histoflow_role.trajectory_flow import (
    EDGES, CONTROLS, references, train, score, calibrate, evaluate)
from run_control import ROOT, hashes
from histoflow_role.trajectory_report import describe, matched


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--reference", choices=["action","four"], default="action")
    p.add_argument("--datasets", nargs="+", choices=["action","four","snapshot"],
                   default=["action","four","snapshot"])
    p.add_argument("--out",type=Path,default=Path("outputs/histoflow_t"))
    p.add_argument("--stage",choices=STAGES,default="pilot")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--delta", type=float, default=.1)
    p.add_argument("--cap", type=int, help="Limit families per split for debugging")
    p.add_argument("--cnf-steps", type=int, default=0, help="0 uses vel_mid, positive uses CNF")
    p.add_argument("--verify", type=int, default=8, help="First eligible test calls per dataset")
    p.add_argument("--gain-flow", action="store_true")
    p.add_argument("--audit",action="store_true")
    a = p.parse_args()
    if not (0<a.delta<1) or min(a.limit,a.chunk,a.layers,a.epochs)<1 or min(a.verify,a.cnf_steps)<0 or (
            a.cap is not None and a.cap<1):
        p.error("Invalid dose or count")
    a.datasets = list(dict.fromkeys(a.datasets))
    return a


def check(ctx, case, row, layers, delta):
    # Blind selection. Never select the layer/event using the emitted answer or gold.
    matrix = torch.tensor(row["matrix"])
    item = int(matrix.argmax())
    event, j = divmod(item, len(EDGES))
    other = int(matrix[:,j].argmin())
    if other == event:
        other = (event+1)%len(matrix)
    stage = j+1
    layer = layers[len(layers)//2]
    out = []
    for e, k, label in [(event,stage,"peak"), (other,stage,"low_event"),
                         (event,stage%len(EDGES)+1,"other_stage")]:
        logits = verify(ctx,case,row,e,k,layer,delta)
        def margin(values):
            return values[e]-max(v for n,v in enumerate(values) if n!=e)
        out.append(dict(event=e,stage=POINTS[k],layer=layer,arm=label,logits=logits,
                        margin_change={op:margin(logits[op])-margin(logits["base"])
                                       for op in ("attenuate","sham")}))
    return out


def main():
    a = arguments()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    model = a.model.resolve()
    tok = hf.AutoTokenizer.from_pretrained(model,local_files_only=True,use_fast=True)
    cfg = hf.AutoConfig.from_pretrained(model,local_files_only=True)
    n = cfg.num_hidden_layers
    if cfg.model_type not in ("qwen3","llama") or n<7 or getattr(cfg,"use_sliding_window",False) or (
            "sliding_attention" in (getattr(cfg,"layer_types",None) or [])):
        raise ValueError("Requires full-attention Qwen3/Llama with compatible ChatML")
    layers = probe_layers(n,a.layers)
    sets = list(dict.fromkeys([a.reference,*a.datasets]))
    tag = a.stage+"-"+a.reference+"-"+"-".join(a.datasets)
    if a.audit:
        tag += "-audit"
    if a.cap:
        tag += "-cap"+str(a.cap)
    if a.gain_flow:
        tag += "-gain"
    if a.cnf_steps:
        tag += "-cnf"+str(a.cnf_steps)
    root = a.out/model.name/tag
    try:
        rev = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        rev = "unknown"
    files = [Path(__file__), *sorted((ROOT/"histoflow_role").glob("*.py")),
             *sorted((ROOT/"action_control").glob("*.py")), ROOT/"action_methods/common.py",
             ROOT/"experiments/histoflow_h123/datasets_h123.py",ROOT/"experiments/histoflow_h123/measure.py"]
    freeze(root,dict(git=rev,hashes=hashes(files),layers=layers,points=list(POINTS),
                     model=str(model),sources={p.name:file_hash(p) for p in model.iterdir()
                        if p.suffix in (".json",".jinja") or (not a.audit and p.suffix in (".bin",".safetensors"))},
                     settings={k:v for k,v in vars(a).items() if k not in ("model","out")},
                     schedule=list(STAGES[a.stage]),torch=str(torch.__version__),hf=str(hf.__version__)))
    ctx = None
    train_rows, tests, replay = [], {}, {}
    counts = Counter()
    for ds in sets:
        for split,i,cases in families(tok,a.stage,ds,a.limit,cfg.max_position_embeddings,a.cap):
            if (split=="train" and ds!=a.reference) or (split=="test" and ds not in a.datasets):
                continue
            if any(len(c["ids"])+a.limit>cfg.max_position_embeddings for c in cases):
                raise ValueError("Context would be truncated")
            counts[ds+"_"+split]+=len(cases)
            if a.audit:
                continue
            path = root/ds/split/f"{i:05d}.pt"
            path.parent.mkdir(parents=True,exist_ok=True)
            if ctx is None:
                ctx = Context(model_for(model,a.device),tok,argparse.Namespace(part="track",**vars(a)))
                ctx.p = min(n-4,max(1,round(2*n/3)))
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos,list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            if path.exists():
                rows = torch.load(path,map_location="cpu",weights_only=True)
            else:
                rows = [collect(ctx,c,layers,a.delta,a.limit,a.chunk) for c in cases]
                save(path,rows)
            if [r["meta"] for r in rows]!=[c["meta"] for c in cases]:
                raise ValueError(f"Incomplete or mismatched shard {path}")
            print(ds,split,i,dict(Counter(r["choice"] for r in rows)),flush=True)
            if split=="train":
                train_rows.extend(rows)
            else:
                tests.setdefault(ds,[]).extend(rows)
                todo = replay.setdefault(ds,[])
                for r,c in zip(rows,cases):
                    if len(todo)<a.verify and r.get("candidates"):
                        todo.append((r,c))
    summary = dict(counts=dict(counts),edges=list(EDGES),heads={},datasets={})
    def finish(status):
        summary["status"] = status
        dump(root/"summary.json",summary)
        print(root,status,flush=True)
    if a.audit:
        return finish("audit_only")
    for ds,rows in tests.items():
        summary["datasets"][ds] = dict(outcomes=dict(Counter(r["choice"] for r in rows)),
                                        observed=sum(bool(r["stops"]) for r in rows))
        dump(root/ds/"layer_stage.json",describe(rows))
        dump(root/ds/"coverage.json",[{k:r[k] for k in ("meta","field","choice","selected","stops")}
                                      for r in rows])
    fit,cal = references(train_rows)
    for key,rows in (("fit",fit),("cal",cal)):
        summary[key] = dict(ids=sorted({r["meta"]["family"] for r in rows}),calls=len(rows),
                            views=dict(Counter(r["meta"]["view"] for r in rows)))
    if len(summary["fit"]["ids"])<2 or not cal:
        return finish("insufficient_normal_families")
    test = [r for rows in tests.values() for r in rows]
    for name in [*EDGES,*CONTROLS]:
        for gain in ([False,True] if a.gain_flow and name in EDGES else [False]):
            label = ("gain_" if gain else "")+name
            net,info = train(fit,name,gain,a.epochs,2578401)
            if net is None:
                return finish("insufficient_training_events")
            summary["heads"][label] = info
            save(root/(label+".pt"),dict(projector=net.proj.s,net=net.net.state_dict()))
            score(net,cal+test,name,gain,a.cnf_steps)
    summary["calibration"]=calibrate(cal,test,summary["heads"])
    for ds,rows in tests.items():
        for r,c in replay[ds]:
            r["verification"]=check(ctx,c,r,layers,a.delta)
        summary["datasets"][ds]["views"]=evaluate(rows,ds=="snapshot")
        if ds=="action":
            summary["datasets"][ds]["clean_to_back"]=matched(rows)
        for r in rows:
            for key in ("states","request"):
                r.pop(key,None)
        dump(root/ds/"events.json",rows)
    finish("complete")


if __name__=="__main__":
    main()
