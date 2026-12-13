"""Verified conversation scores, data hashes, and paired differences in percentage points."""
import json
import numpy as np
from mt_protocol import ARMS,CATS,ROOT,check_arm,check_category,save

B=10000
SEED=20261212


def paired(delta,index):
    # Four versions of one scenario stay together in every resample.
    means=delta.mean(axis=0) if delta.ndim==2 else delta
    low,high=np.quantile(100*means[index].mean(axis=1),[0.025,0.975])
    return dict(n=int(delta.size),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                ties=int((delta==0).sum()),delta_pp=float(100*delta.mean()),
                ci95_pp=[float(low),float(high)])


def build(root):
    protocol=json.loads((root/"protocol.json").read_text())
    gate=json.loads((root/"probe.json").read_text())
    if list(ARMS)!=protocol["arms"] or set(protocol["data"])!=set(CATS):
        raise ValueError("Unexpected arms or categories")
    report=dict(protocol=protocol,gate=gate,n_dialogs=3200,arms={},vs_vanilla={},
                bootstrap=dict(unit="scenario suffix, all four variants",clusters=200,replicates=B,seed=SEED))
    index=np.random.default_rng(SEED).integers(0,200,size=(B,200))
    scores={}
    for mode in ARMS:
        dest=root/mode
        arm=check_arm(dest,mode)
        report["arms"][mode]=arm
        binary=[]
        for cat in CATS:
            _,failed=check_category(dest,cat)
            binary.append([int(f"{cat}_{i}" not in failed) for i in range(200)])
        scores[mode]=np.array(binary,dtype=np.int8)
        if int(scores[mode].sum())!=arm["correct"]:
            raise ValueError("Official counts disagree")
        if mode!="vanilla":
            delta=scores[mode]-scores["vanilla"]
            report["vs_vanilla"][mode]=dict(overall=paired(delta,index),
                categories={c:paired(delta[i],index) for i,c in enumerate(CATS)})
    report["replay_vs_d5"]=paired(scores[ARMS[3]]-scores[ARMS[2]],index)
    return report


def render(report):
    names=("Vanilla","WED + Soft-V","WED + D5","WED + D5 重放")
    lines=["# Qwen3-8B · BFCL V4 Multi-Turn 跨数据集验证","",
           "采用 BFCL 官方四类多轮任务和状态检查器。每种方法独立执行 800 个对话，每类 200 个。所有方法使用同一套本地 Qwen3 工具调用接口，贪心解码，每次回复上限 256 token。WED 仅在源任务验证集上拟合，BFCL 不参与拟合或选阈值。","",
           "| 方法 | Base | Long Context | Miss Func | Miss Param | 总通过率 | 相对 Vanilla（pp，95% CI） | 胜 / 负 / 平 | 请求触发率 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,key in zip(names,ARMS):
        a=report["arms"][key]
        comp=report["vs_vanilla"].get(key)
        cats=[f"{a['categories'][c]['accuracy_pct']:.2f}%" for c in CATS]
        delta=wl="—"
        if comp:
            t=comp["overall"]
            lo,hi=t["ci95_pp"]
            delta=f"{t['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            wl=f"{t['wins']} / {t['losses']} / {t['ties']}"
        lines.append("| "+" | ".join([label,*cats,f"{a['correct']}/800 ({a['accuracy_pct']:.3f}%)",
                                          delta,wl,f"{a['trigger_pct']:.2f}%"])+" |")
    r=report["replay_vs_d5"]
    lo,hi=r["ci95_pp"]
    lines+=["",f"在相同 WED 定位规则下，重放相对静态 D5 的总通过率变化为 {r['delta_pp']:+.3f} pp，95% 区间为 [{lo:+.3f}, {hi:+.3f}] pp。","",
           "胜负按同一题目 ID 的整段对话得分配对。区间按 200 个场景编号做 10,000 次配对 Bootstrap，保留同一编号的四类变体。区间没有做多重比较校正。请求触发率以服务器记录的推理请求为分母，含重试请求。","",
           "结果只覆盖 BFCL Multi-Turn。工具格式由本地适配器转换，工具执行与评分由 BFCL 完成。该实验不测服务端吞吐或端到端延迟。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    report=build(ROOT)
    md=render(report)
    (ROOT/"REPORT.md").write_text(md,encoding="utf8")
    save(ROOT/"verified.json",report)
    print(md)
