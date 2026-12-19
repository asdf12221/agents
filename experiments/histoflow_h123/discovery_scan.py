"""Re-scan prior summary grids. No new model fits or fabricated per-example tests."""
import argparse, csv, json, html
from pathlib import Path
import numpy as np


def scan(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];cards=[];plot=[]
    for path in sorted(root.glob("*/*/grid/E15_E16_grids.json")):
        d=json.loads(path.read_text(encoding="utf8"))
        label="/".join(path.parts[-4:-2])
        tags=json.loads(path.with_name("E15_E16_summary.json").read_text(encoding="utf8"))["tokens"]
        mat=np.array(d["all"]["grids"]["to_contrast"])
        l,t=np.unravel_index(mat.argmin(),mat.shape)
        same=[j for j,v in enumerate(tags) if v==tags[t] and j!=t]
        for cohort,item in d.items():
            for key in ("to_contrast","to_control","to_trusted","to_rival","cf_to_swap"):
                x=np.array(item["grids"][key])
                i,j=np.unravel_index(x.argmin(),x.shape)
                rows.append([label,cohort,item["families"],item["rows"],key,i,j,x[i,j],l,t,x[l,t],
                        x[l,same].mean() if same else "",x[l+1,t] if l+1<len(x) else "",x[:,:-1].min()])
        plot.append(dict(run=label,x=mat.round(5).tolist(),l=int(l),t=int(t),n=d['all']['rows']))
        tr=[]
        for i,line in enumerate(mat):
            cells=[]
            for j,v in enumerate(line):
                color="21,96,161" if v<0 else "190,76,32"
                border="outline:2px solid black;" if (i,j)==(l,t) else ""
                cells.append(f'<td style="background:rgba({color},{min(1,abs(v)/.2)});{border}" title="L{i} · {j} {html.escape(tags[j])} · {v:.5f}"></td>')
            tr.append(f'<tr><th>{i}</th>'+''.join(cells)+'</tr>')
        cards.append(f'<article><h2>{label}</h2><p>全部 {d["all"]["rows"]} 行 · 最低点 L{l} / 位置 {t} · {mat[l,t]:.3f}</p><table><tr><th></th>'+
                     ''.join(f'<th>{k}</th>' for k in range(len(tags)))+'</tr>'+''.join(tr)+'</table></article>')
    if not rows:raise ValueError("Expected results/counterflow as input")
    with (out/"scan.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow("run cohort families rows metric min_layer min_position min_value landmark_layer landmark_position at_landmark same_token_elsewhere next_layer min_except_final".split())
        w.writerows(rows)
    (out/"landmarks.html").write_text("""<!doctype html><meta charset=utf-8><title>HistoFlow · 位置扫描</title>
<style>body{font:15px system-ui;margin:3vw;color:#18354b}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}section{border:1px solid #ced9df;padding:1em}table{font-size:11px;width:100%}td{height:12px}td:hover{outline:2px solid #333}</style>
<h1>证据方向的最低点出现在哪里？</h1>
<p>旧 E15–16 全样本方向余弦，按基础任务组等权。列是前缀位置，行是层号，均从零开始。位置 15 即将填写代码值，黑框标出各组最低点。</p>
<p>蓝色 −0.20　白色 0　橙色 +0.20。悬停看数值。该量不等同于注意力大小或因果影响。</p><main></main>
<script>const data="""+json.dumps(plot,separators=(",",":")).replace("<","\\u003c")+""";
for(const b of data){
const s=document.createElement('section'),h=document.createElement('h3'),table=document.createElement('table');
h.textContent=b.run+' · '+b.n+' rows · L'+b.l+' / '+b.t+' = '+b.x[b.l][b.t];
s.append(h,table);document.querySelector('main').append(s);
const head=table.insertRow();head.insertCell();b.x[0].forEach((_,i)=>head.insertCell().textContent=i);
b.x.forEach((arr,l)=>{const row=table.insertRow();row.insertCell().textContent=l;
arr.forEach((v,t)=>{const c=row.insertCell();c.style.background='rgba('+(v<0?'21,96,161':'190,76,32')+','+Math.min(1,Math.abs(v)/.2)+')';
c.title='Layer '+l+' / token '+t+' = '+v;if(l===b.l&&t===b.t)c.style.outline='2px solid black';});});}
</script>""",encoding="utf8")
    (out/"scan.html").write_text('''<!doctype html><meta charset=utf-8><title>历史证据方向逐层扫描</title>
<style>body{font:15px system-ui;color:#132944;margin:3vw}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:24px}article{border:1px solid #ccd8e4;padding:16px;border-radius:12px}table{width:100%;font-size:10px}td{height:13px}th{font-weight:500}p{line-height:1.65}h2{font-size:17px}</style>
<h1>证据方向的最低点出现在哪里？</h1><p>原 E15–E16 全样本均值 · 行为层号，列为前缀位置，均从 0 开始。0 为提示末尾，15 为即将填写代码值的位置。黑框标出全局最低值。悬停看数值。</p>
<p><b style="color:#1560a1">蓝色 −0.20</b> 　白色 0　 <b style="color:#be4c20">橙色 +0.20</b>　测量的是原报告中端点修正向量与指定记录减竞争记录写入向量之间的余弦。不能直接解释为注意力大小、偏好或因果效应。</p><main>'''+''.join(cards)+'</main>',encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();scan(args.root,args.out)
