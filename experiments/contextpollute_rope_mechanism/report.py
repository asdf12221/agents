"""Combine completed shards with matched baselines. All rates are fractions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

OUTCOMES = ("decision_correct","tool_name_correct","arg_exact_match","behavior_correct",
            "copied_entity","logp_open","logp_name","mean_logp_name","logp_value","logp_call",
            "margin","div_margin","mass_open","mass_name","mass_diverge","mass_value")
CELL = ("form","same_tool","same_entity","success","distance")


def write(path,rows):
    if not rows:
        return
    with path.open("w",newline="",encoding="utf-8") as f:
        cols = dict.fromkeys(k for r in rows for k in r)
        w = csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load(root):
    configs = sorted(root.glob("config-*.json"))
    if not configs or list(root.glob("*.partial")):
        raise ValueError("No configuration or incomplete output shard")
    def signature(c):
        return {k:v for k,v in c.items() if k not in {"shard","device","out"}}
    cs = [json.loads(c.read_text()) for c in configs]
    cfg = cs[0]
    if any(signature(c)!=signature(cfg) for c in cs):
        raise ValueError("Mixed experiment settings")
    if sorted(c["shard"] for c in cs)!=list(range(cfg["shards"])):
        raise ValueError("Missing or duplicate shards")
    records,seen = [],set()
    for c in cs:
        with (root/f"part-{c['shard']:04d}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                uid = x["meta"]["uid"]
                if uid in seen or x["experiment"]!=cfg["experiment"]:
                    raise ValueError(f"Duplicate uid or wrong experiment: {uid}")
                seen.add(uid)
                records.append(x)
    if not records:
        raise ValueError("No cases")
    return cfg,records


def stats(pairs,nboot):
    # Resample whole seed clusters. Point estimate and bootstrap both weight rows equally.
    if not pairs:
        return {}
    seeds,group = np.unique([r[0] for r in pairs],return_inverse=True)
    x = np.array([r[1] for r in pairs],dtype=float)
    r = dict(n=len(x),seeds=len(seeds),effect=x.mean())
    if len(seeds)>=2 and nboot:
        size = np.bincount(group)
        total = np.bincount(group,weights=x)
        rng = np.random.default_rng(42)
        vals = []
        for i in range(0,nboot,256):
            j = rng.integers(0,len(size),(min(256,nboot-i),len(size)))
            vals.extend(total[j].sum(1)/size[j].sum(1))
        r["lo"],r["hi"] = np.quantile(vals,[.025,.975])
    return r


def summary(cfg,rows,nboot):
    groups = defaultdict(list)
    for row in rows:
        m,arms = row["meta"],row["arms"]
        for name,v in arms.items():
            if cfg["experiment"]=="task":
                labels = ["cell"]
            else:
                labels = ["all","same" if m["same_tool"] else "different" if m["same_tool"] is False else "unknown"]
                if cfg["selector"]=="d3" and v["n_tokens"]:
                    labels.append("triggered")
            for g in labels:
                cell = tuple(m.get(k) for k in CELL) if g=="cell" else ()
                groups[g,cell,name].append((m,arms))
    result,comparisons = [],[]
    for (group,cell,name),items in groups.items():
        z = items[0][1][name]
        info = dict(group=group,arm=name,**dict(zip(CELL,cell)))
        r = dict(**info,n=len(items),seeds=len({m["seed_id"] for m,_ in items}),
                 **{k:z[k] for k in ("mode","delta","band","omit","relative","region")})
        values = [arms[name] for _,arms in items]
        r["n_selected"] = sum(v["n_tokens"]>0 for v in values)
        for k in (*OUTCOMES,"tv_name","future_frac","equal_frac","future_name","min_signed_distance",
                  "mean_signed_distance","n_tokens","truncated","local_base_name","local_rot_name"):
            x = [v[k] for v in values if v.get(k) is not None]
            if x:
                r[k] = np.mean(x)
        if "max_match_error" in z or any("max_match_error" in v for v in values):
            r["max_match_error"] = max(v.get("max_match_error",0.) for v in values)
        if "status" in z:
            for k in ("status","call_status"):
                for flag in ("Recovery","Damage","StableCorrect","StableWrong"):
                    r[f"{k}_{flag}"] = sum(v[k]==flag for v in values)
            for k in ("dpr","drr"):
                app = [v for v in values if v[k+"_applicable"]]
                r[k+"_den"] = len(app)
                if app:
                    r[k] = np.mean([v[k+"_hit"] for v in app])
        refs = ["base"]
        d = f"{z['delta']:g}"
        if cfg["experiment"]=="mass" and z["mode"]=="rot":
            refs += ["d2","match_"+d,"restore_"+d]
        if cfg["experiment"]=="band" and z["omit"]:
            refs.append("full_"+d)
        for ref in refs:
            if ref==name:
                continue
            for k in OUTCOMES:
                pairs = []
                for m,arms in items:
                    v,b = arms[name],arms[ref]
                    if v.get(k) is None or b.get(k) is None:
                        continue
                    control = v.get("base_"+k,b[k]) if ref=="base" else b[k]
                    if k.startswith("mass_") and b["region"]!=v["region"] and "base_"+k not in v:
                        continue
                    pairs.append((m["seed_id"],float(v[k])-float(control)))
                if pairs:
                    use_ci = k in ("tool_name_correct","behavior_correct","margin","mass_name","logp_open")
                    res = stats(pairs,nboot if use_ci else 0)
                    comparisons.append(dict(**info,minus=ref,metric=k,**res))
                    if ref=="base":
                        r["diff_"+k] = res["effect"]
        result.append(r)
    return result,comparisons


def factorial(rows,nboot):
    """Within-seed, matched factorial contrasts on the full-history prompts."""
    seeds = defaultdict(dict)
    for row in rows:
        m = row["meta"]
        seeds[m["seed_id"]][tuple(m[k] for k in CELL)] = row["arms"]
    by = defaultdict(list)
    for seed,blocks in seeds.items():
        if len(blocks)!=41:
            raise ValueError(f"Expected 41 cells in {seed}")
        clean = blocks["none",None,None,None,"none"]["base"]
        for (form,s,e,ok,dist),arms in blocks.items():
            if form!="full":
                continue
            for a,v in arms.items():
                for k in ("logp_open","margin","tool_name_correct","behavior_correct","decision_correct"):
                    if k not in v:
                        continue
                    def at(tool=s,entity=e,success=ok,distance=dist,mode=a):
                        return float(blocks["full",tool,entity,success,distance][mode][k])
                    value = at()
                    def add(effect,x):
                        by[effect,a,k].append((seed,x))
                    add("history_minus_none",value-float(clean[k]))
                    if s:
                        add("same_minus_other_tool",value-at(tool=False))
                    if e:
                        add("same_minus_other_entity",value-at(entity=False))
                    if dist=="near":
                        add("near_minus_far",value-at(distance="far"))
                    if ok:
                        add("success_minus_failure",value-at(success=False))
                        if s:
                            def interaction(mode):
                                return (at(mode=mode)-at(success=False,mode=mode)
                                     -at(tool=False,mode=mode)+at(tool=False,success=False,mode=mode))
                            add("tool_by_success",interaction(a))
                            if a!="base":
                                add("change_in_tool_by_success",interaction(a)-interaction("base"))
                    if a=="base":
                        for f,status in [("call_only",None),("receipt_only",ok)]:
                            add("full_minus_"+f,value-float(blocks[f,s,e,status,dist][a][k]))
    return [dict(contrast=c,arm=a,metric=k,**stats(x,nboot)) for (c,a,k),x in by.items()]


def heatmaps(root,rows,plt):
    sums,counts = {},defaultdict(int)
    for row in rows:
        with np.load(root/row["trace"],allow_pickle=False) as npz:
            data = {k:npz[k] for k in npz.files}
        for k,v in data.items():
            arm,point = k.split("__")
            if arm=="base" or arm.startswith("fixed_"):
                continue
            base = data["base__"+point]
            z = row["arms"][arm]
            fields = {"total":v[...,2]-base[...,2],"local":v[...,1]-v[...,0]}
            if arm==list(row["arms"])[1]:
                fields["fixed_vanilla_q"] = base[...,1]-base[...,0]
            elif "fixed_"+k in data:
                fields["fixed_vanilla_q"] = data["fixed_"+k]-base[...,0]
            elif not z["n_tokens"]:
                fields["fixed_vanilla_q"] = np.zeros_like(base[...,0])
            for what,diff in fields.items():
                for group in (["all",z["status"],"Call"+z["call_status"]] if "status" in z else ["all"]):
                    key = (arm,group,what,point)
                    if key not in sums:
                        sums[key] = np.zeros_like(diff,dtype=float)
                    sums[key] += diff
                    counts[key] += 1
    maps = {k:v/counts[k] for k,v in sums.items()}
    np.savez_compressed(root/"maps.npz",**{"__".join(k):v for k,v in maps.items()})
    write(root/"heads.csv",[dict(arm=a,group=g,contrast=w,point=p,n=counts[a,g,w,p],
            layer=i,head=j,diff_mass=v[i,j]) for (a,g,w,p),v in maps.items() for i,j in np.ndindex(v.shape)])
    if plt:
        for arm,group,what in sorted({k[:3] for k in maps}):
            points = [p for p in ("open","name","diverge","value") if (arm,group,what,p) in maps]
            fig,axes = plt.subplots(1,len(points),figsize=(3.5*len(points),4),
                                    squeeze=False,layout="constrained")
            lim = max(1e-8,max(abs(maps[arm,group,what,p]).max() for p in points))
            for ax,p in zip(axes[0],points):
                key = arm,group,what,p
                im = ax.imshow(maps[key],aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
                ax.set(title=f"{p} (n={counts[key]})",ylabel="Layer",xlabel="Query head")
            fig.colorbar(im,ax=axes.ravel().tolist(),label="Change in attention mass")
            fig.suptitle(f"{arm}   {group}   {what}")
            fig.savefig(root/f"heat_{arm}_{group}_{what}.png",dpi=150)
            plt.close(fig)


def curves(root,experiment,rows,plt):
    rows = [r for r in rows if r["group"]=="all"]
    if not rows or experiment not in ("position","band","mass"):
        return
    metrics = [k for k in ("mass_name","margin","tool_name_correct","behavior_correct") if k in rows[0]]
    def effect(r,k):
        return r.get("diff_"+k,0 if r["arm"]=="base" else float("nan"))
    def panels(label,series,x,axis,scale=False):
        fig,axs = plt.subplots(1,len(metrics),squeeze=False,figsize=(4*len(metrics),3.5),layout="constrained")
        for k,ax in zip(metrics,axs[0]):
            ax.axhline(0,lw=.8,color="grey")
            for name,items in series.items():
                seq = sorted(items,key=x)
                if seq:
                    ax.plot([x(v) for v in seq],[effect(v,k) for v in seq],"o-",ms=3,label=name)
            if scale:
                ax.set_xscale("symlog",linthresh=16)
            ax.set(xlabel=axis,title=k,ylabel="Change vs baseline")
        axs[0,0].legend(fontsize=8)
        fig.savefig(root/(label+".png"),dpi=150)
        plt.close(fig)
    if experiment=="position":
        for rel,label in [(False,"shift"),(True,"alpha")]:
            seq = [r for r in rows if r["relative"]==rel or r["arm"]=="base"]
            if len(seq)>1:
                panels(label,{label:seq},lambda r:r["delta"],label,not rel)
    if experiment=="band":
        for d in sorted({r["delta"] for r in rows if r["band"]>=0}):
            seq = [r for r in rows if r["delta"]==d and r["band"]>=0]
            panels(f"band_{d:g}",{key:[r for r in seq if r["omit"]==omit] for key,omit in
                                  [("only",False),("omit",True)]},lambda r:r["band"],"Band (high to low frequency)")
    if experiment=="mass":
        fig,axs = plt.subplots(1,len(metrics),squeeze=False,figsize=(4*len(metrics),4),layout="constrained")
        for k,ax in zip(metrics,axs[0]):
            ax.barh([r["arm"] for r in rows],[effect(r,k) for r in rows])
            ax.set(title=k,xlabel="Change vs baseline")
        fig.savefig(root/"mass.png",dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--plots",action="store_true")
    p.add_argument("--bootstrap",type=int,default=2000)
    a = p.parse_args()
    cfg,rows = load(a.root)
    if cfg["tiny"]:
        print("TEST ONLY. Random weights.")
    summed,paired = summary(cfg,rows,a.bootstrap)
    write(a.root/"summary.csv",summed)
    write(a.root/"paired.csv",paired)
    plt = None
    if a.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        curves(a.root,cfg["experiment"],summed,plt)
    if cfg["experiment"]=="heads":
        heatmaps(a.root,rows,plt)
    if cfg["experiment"]=="task":
        write(a.root/"task_contrasts.csv",factorial(rows,a.bootstrap))
    print(a.root,len(rows),"prompts,",len(summed),"summary rows")


if __name__=="__main__":
    main()
