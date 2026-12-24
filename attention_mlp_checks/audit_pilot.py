"""Offline audit of compact Competition tables. No weights, no code imported from the repository."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    out = dict(file=file.as_posix(), sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    assert len(data) == 1280 and len(set(r["family"] for r in data)) == 64
    assert len(set(tuple(r[k] for k in ("family","schema","d","o","v","alt")) for r in data)) == len(data)
    for depth in ("0", "3"):
        rows = [r for r in data if r["d"] == depth and r["eligible"] == "1"]
        def get(k):
            return np.array([float(r[k]) for r in rows])
        a,b,m,n = [get("far_"+k) for k in ("a_x","a_y","m_x","m_y")]
        same = m*n < 0  # The paper table uses correct-minus-competitor on EACH side.
        split = m*n > 0  # One axis reverses, so positive product means two different digits.
        win = get("actual") == 1
        mid_same = np.array([r["mid_state"] in ("early","late") for r in rows])
        x,y = get("x"),get("y")
        held = (x*y < 0) & (get("candidate")==1)
        def subgroup(g):
            return dict(n=int(g.sum()), groups=len({r["family"] for r,use in zip(rows,g) if use}),
                        same_M=int((g&same).sum()), split_M=int((g&split).sum()),
                        M_supports_both_A_opposes_both=int((g&(m>0)&(n>0)&(a<0)&(b<0)).sum()),
                        M_plus_A_minus_on_request=int((g&(m+n>0)&(a+b<0)).sum()),
                        shared_opposition=int((g&((a-b)*(m-n)<0)).sum()),
                        both_correct=int((g&win).sum()))
        out["depth_"+depth] = dict(assigned=sum(r["d"]==depth for r in data), eligible=len(rows),
            success=subgroup(win), failure=subgroup(~win),
            mid_same_M_same=subgroup(mid_same&same), mid_same_M_split=subgroup(mid_same&split),
            mid_both_correct_M_same=subgroup((get("mid_C")>0)&same),
            mid_both_correct_M_split=subgroup((get("mid_C")>0)&split),
            same_candidate=dict(n=int(held.sum()),stronger_right=int((held&(x+y>0)).sum()),
                stronger_wrong=int((held&(x+y<0)).sum()),tied_strength=int((held&(x+y==0)).sum())))
    def key(r):
        return tuple(r[k] for k in ("family","schema","v","o","alt"))
    aligned=[{key(r):r for r in data if r["d"]==k and r["eligible"]=="1"} for k in ("0","3")]
    matched=aligned[0].keys() & aligned[1].keys()
    out["matched_depth"]={}
    for label,records in zip(("0","3"),aligned):
        rows=[records[k] for k in sorted(matched)]
        x,y=get("x"),get("y")
        strict=(x*y<0)&(get("candidate")==1)
        out["matched_depth"][label]=dict(pairs=len(rows),families=len({r["family"] for r in rows}),
            S_positive=int((x+y>0).sum()),full_pair=int(get("actual").sum()),
            candidate_pair=int(((x>0)&(y>0)).sum()),same_digit_strict=int(strict.sum()),
            same_digit_stronger_right=int((strict&(x+y>0)).sum()))
    rows=sorted((r for r in data if r["assigned"]=="1"),key=lambda r:tuple(r[k] for k in ("family","schema","v","o")))
    assert len(rows)==512 and all(r["d"]=="0" and r["layout"]=="wide" for r in rows)
    for i in range(0,512,2):
        u,v=rows[i:i+2]
        assert all(u[k]==v[k] for k in ("family","schema","v","alt"))
        assert u["o"]!=v["o"] and u["source"]!=v["source"] and u["gold"]==v["foil"]
    def arr(k):
        return np.array([float(r[k] or 0) for r in rows])
    f=arr("family").astype(int)
    assert set(np.bincount(f))=={8}
    index=np.random.default_rng(49031).integers(0,64,(5000,64))
    def ci(z):
        scores=np.bincount(f,weights=z)/8
        return np.round(100*np.quantile(scores[index].mean(axis=1), [.025,.975]),2).tolist()
    base=arr("actual")
    treated=arr("treated")==1
    alone="s_up"
    order="a_up_m_down"
    # Both decisions can be made with an arbitrary fixed ordering of the two token IDs.
    same=(arr("far_m_x")*arr("far_m_y")<0)&treated
    static=(arr("x")*arr("y")<0)&(arr("candidate")==1)&treated
    default=np.full(512, "base", dtype=object)
    choices={k:np.where(treated,k,"base") for k in
        ("a_up","a_down","m_down","m_up",alone,"s_down",order,"a_down_m_up")}
    choices.update(base=default,
        by_M=np.where(same,order,choices[alone]),
        by_output=np.where(static,order,choices[alone]),
        output_else_skip=np.where(static,order,default))
    def column(arms,k):
        return np.array([float(r[arm+"_"+k]) if arm!="base" else 0 for r,arm in zip(rows,arms)])
    stats={}
    for name,arms in choices.items():
        z=column(arms,"net")
        result=base+z
        assert set(result)<={0,1}
        stats[name]=dict(both=int(result.sum()), rescue=int((z>0).sum()),harm=int((z<0).sum()),
            correct_both_orders=int(result.reshape(-1,2).prod(1).sum()),
            foil_to_correct=int(sum(column(arms,"fix_"+k).sum() for k in ("early","late"))),
            correct_to_foil=int(sum(column(arms,"induce_"+k).sum() for k in ("early","late"))),
            net_pp=round(100*z.mean(),3), family_bootstrap95_pp=ci(z))
    strata={}
    for tag,g in (("same",same),("different",treated&(arr("far_m_x")*arr("far_m_y")>0))):
        part=strata[tag]=dict(n=int(g.sum()),baseline=int(base[g].sum()),families=len(set(f[g])))
        for a in (order,alone):
            u=column(choices[a],"net")[g]
            part[a]=dict(rescue=int((u>0).sum()),harm=int((u<0).sum()))
    differences={}
    for comparator in (order,alone,"by_output","output_else_skip"):
        u=column(choices["by_M"],"net")-column(choices[comparator],"net")
        differences[comparator]=dict(net=int(u.sum()),net_pp=round(100*u.mean(),3),ci95_pp=ci(u))
    out["intervention"]=dict(assigned=512, families=64, groups_across_orders=256, edited=int(treated.sum()),
                             results=stats,by_M_minus=differences,strata=strata)
    extra=file.parents[3]/"controlprobe"/file.parents[1].name/"pilot-separate"/"pairs.csv"
    if extra.is_file():
        with extra.open(encoding="utf-8-sig",newline="") as f_in:
            table=list(csv.DictReader(f_in))
        out["separate"]=dict(file=extra.as_posix(),sha256=hashlib.sha256(extra.read_bytes()).hexdigest())
        for layout in ("wide","back"):
            rows=sorted((r for r in table if r["layout"]==layout),key=lambda r:tuple(r[k] for k in ("family","schema","v","o")))
            assert len(rows)==512
            for i in range(0,512,2):
                u,v=rows[i:i+2]
                assert all(u[k]==v[k] for k in ("family","schema","v","alt"))
                assert u["o"]!=v["o"] and u["source"]!=v["source"] and u["gold"]==v["foil"]
            y=arr("actual")
            z=y+arr("pm_net")
            out["separate"][layout]=dict(pairs=len(y),families=len(set(arr("family"))),
                edited=int(arr("treated").sum()),base=int(y.sum()),joint=int(z.sum()),
                base_both_orders=int(y.reshape(-1,2).prod(1).sum()),
                joint_both_orders=int(z.reshape(-1,2).prod(1).sum()))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    args=parser.parse_args()
    inputs=sorted((args.repo/"results/competition").glob("*/pilot-natural/pairs.csv"))
    if not inputs:
        parser.error("No results/competition/*/pilot-natural/pairs.csv found")
    print(json.dumps({p.parents[1].name:audit(p) for p in inputs},ensure_ascii=False,indent=2))

