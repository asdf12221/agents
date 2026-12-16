"""Convert archived statistics or fresh outputs to inspectable Markdown."""
import json, argparse
from statistics import mean
from pathlib import Path

def read(path): return json.loads(path.read_text(encoding="utf8"))
def pct(x): return "—" if x is None else f"{100*x:.2f}"
def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*rows])+"\n"
def interval(r):
    if not r or not r.get("n_units"): return "—"
    return f"{pct(r['mean_diff'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}]"

def archive(data):
    rows=[]; sub=[]; risk=[]; values=[]
    for name,r in data.items():
        m=r["methods"]
        p,s,d=[m[k] for k in ("A9_PointFlow","A10_SeqFlow","A11_DualFlow")]
        ref=m[r["best"]][0]
        values.append([ref,p[0],s[0],d[0],d[1],d[0]-p[0]])
        rows.append([f"[{name}]({r['source']})",r["best"],*map(pct,values[-1]),interval(r["bootstrap"])])
        sub.append([name,*map(pct,[p[2],s[2],d[2],p[3],s[3],d[3],s[3]-p[3]])])
        risk.append([name,r["risk"][0]["n_units"],*[pct(mean(x[k] for x in r["risk"])) for k in ("clean_trigger_rate","polluted_trigger_rate")]])
    rows.append(["宏平均","逐模型选择",*map(pct,map(mean,zip(*values))),"—"])
    return "\n".join(["# 已有证据 · 36d 定位器","",
        "来自仓库 e250568 的 A+D 汇总。每模型 600 个污染样本及配对干净视图，328 个测试 seed，训练种子 42、43、44，140 epochs。命中率和 AUROC 以百分数显示，差值以百分点显示。点击模型名可追溯原始 JSON。","",
        "## 定位与轨迹区分","",table(["模型","最高非 HistoFlow 基线","基线 Hit@1","Point","Seq","Dual","Dual 轨迹 AUC","Dual−Point","Dual−基线及 95% CI"],rows),
        "区间来自原始按 seed 聚类的配对分析。最强基线在同批开发数据上选出，区间未修正选择偏差。宏平均是模型等权平均，不能把模型视作四份独立测试集。",
        "## 类型差异","",table(["模型","Wrong P","Wrong S","Wrong D","Insuff P","Insuff S","Insuff D","Insuff S−P"],sub),
        "P、S 同时改变 Copula 和历史编码，不能据此把差异归因于时序。Hermes 上 Insufficient 的融合低于单独的 Sequence。",
        "## 名义 10% 门控","",table(["模型","风险校准组数","干净组触发率 %","污染组触发率 %"],risk),
        "对每个 seed 取轨迹最大值，再对三个训练种子平均。触发率不等于工具调用误伤率。最小可达 p 为 1/26，1% 档不可用。",""])

def fresh(root,scores):
    lines=["# "+root.name+" · 实验证据记录","","表中概率转为 %，差值为百分点。缺失的运行不作推断。",""]
    def section(label,path,keys,rows):
        lines.extend(["## "+label,"","来源 "+str(path),"",table(keys,rows)])
    a=scores/"module_a_36d_summary.json"
    if a.exists():
        d=read(a)
        section("M5 定位",a,["方法","Hit@1","Traj AUC"],[[k,pct(v["hit1"]["mean"]),pct(v["traj_auroc"]["mean"])] for k,v in d["summary"].items()])
        section("M7 门控",a,["种子","预算","校准组","干净触发","污染触发"],[[s,k,z["n_units"],pct(z["clean_trigger_rate"]),pct(z["polluted_trigger_rate"])] for s,v in d["per_seed"].items() for k,z in v["A11_DualFlow"]["conformal"].items()])
    for path in sorted(root.glob("*/evidence.json")):
        d=read(path)
        if "M2" in d:
            q=d["M2"]
            section(f"M2 匹配 {q['matched']}/{q['eligible']}",path,["特征块","RMS 差（原单位）","胜率"],[[k,round(v["mean_diff"],4),pct(v["paired_win"])] for k,v in q["blocks"].items()])
        section("M3/M5 条件干预 "+path.parent.name,path,["种子","方案","Hit@1","Dual−方案 CI","近义冲突胜率","改写胜率"],[
            [s,k,pct(r["hit1"]),interval(r.get("dual_minus_arm")),pct(r.get("semantic",{}).get("near",{}).get("win")),pct(r.get("semantic",{}).get("paraphrase",{}).get("win"))]
            for s,v in d["M3_M5"].items() for k,r in v.items()])
    b=root/"BC/module_bc_summary.json"
    if b.exists():
        d=read(b)["per_seed"]
        section("M4 时序交互",b,["种子","无 Copula","有 Copula"],[[s,pct(z["no_copula"]),pct(z["copula"])] for s,v in d.items() for z in v["B1_B4_interaction_I"]["by_copula"].values()])
        section("M4/M5 消融",b,["种子","方案","Hit@1","Wrong","Insufficient"],[
           [s,k,pct(r["hit1"]),pct(r["wrong_hit1"]),pct(r["insuff_hit1"])]
           for s,v in d.items() for group in ("B5_B9_capacity_and_ensemble","B10_history_intervention","C_scoring_same_ckpt","C_rk4_steps","C_dims_and_factorization") for k,r in v[group].items()])
    path=root/"mechanism/mechanism.json"
    if path.exists():
        section("M1/M6 行为与注意力",path,["条件","数量","完整正确","原本正确后答错","平均注意力质量"],[
           [k,v["n"],pct(v["correct"]),pct(v["lost_given_clean_correct"]),pct(mean(v["mass_by_layer"])) if v.get("mass_by_layer") else "—"] for k,v in read(path)["arms"].items()])
    for path in sorted(root.glob("*/metrics.json")):
        section("M9/M10 "+path.parent.name,path,["方案","样本","污染 Δ 及 CI","干净 Δ 及 CI","误伤","污染胜负"],[
           [k,r["n_paired_samples"],interval(r["polluted_bootstrap"]),interval(r["clean_bootstrap"]),pct(r["clean_harm_rate"]),r["polluted_W_L"]] for k,r in read(path)["E3_dual_view_main_table"].items()])
    for path in sorted(root.glob("*_paired.json")):
        d=read(path)
        section("跨训练种子配对 "+path.stem,path,["方法","污染 Δ 及 CI","干净 Δ 及 CI","干净误伤 %","10% 混合 Δ 及 CI"],[
            [k,interval(v["polluted"]["delta"]),interval(v["clean"]["delta"]),pct(v["clean"]["mean_harm"]),interval(v["net"]["0.1"])] for k,v in d["arms"].items()])
    path=root/"recovery/recovery.json"
    if path.exists():
        section("M8 恢复",path,["条件","纠错","保留","恢复","同时成功"],[[k,*[pct(v[x]) for x in ("corrected","retained","recovered","joint")]] for k,v in read(path).items()])
    for path in sorted(root.glob("transfer_*.json")):
        d=read(path)["A11_DualFlow"]
        section("M10 迁移",path,["协议","风险","干净触发","污染触发"],[[g,k,pct(v["clean_trigger_rate"]),pct(v["polluted_trigger_rate"])] for g in ("frozen","recalibrated") for k,v in d[g].items()])
    return "\n".join(lines)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path)
    p.add_argument("--scores",type=Path)
    a=p.parse_args()
    if a.root:
        res=fresh(a.root,a.scores or a.root/"A")
        if "##" not in res: raise SystemExit("no results found")
        out=a.root/"results.md"
        a.root.mkdir(exist_ok=True,parents=True)
    else:
        out=Path(__file__).resolve().parent/"snapshot/RESULTS.md"
        res=archive(read(out.with_name("archived.json")))
    out.write_text(res,encoding="utf8")
    print(out)
