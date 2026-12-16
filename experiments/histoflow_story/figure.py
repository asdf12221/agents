"""Render paired rankings from the archived numerical excerpt, without plotting dependencies."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent/"snapshot"
data=json.loads((root/"archived.json").read_text(encoding="utf8"))
def x(v):return 210+(v*100-60)*17.8
els=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="480" viewBox="0 0 960 480">',
     '<rect width="960" height="480" fill="#fafbf9"/>',
     '<g font-family="Segoe UI, Arial, sans-serif" fill="#112c36">']
def label(u,v,s,size=16,color="#112c36",anchor="start",w=400):
    els.append(f'<text x="{u}" y="{v}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{w}">{s}</text>')
label(32,43,"HistoFlow  /  Event localization",27,w=650)
label(32,73,"Hit@1 (%)   ·   36 features   ·   600 polluted histories per model   ·   3 training seeds",16)
colors=["#785ab5","#df8323","#007b72"]
for j,t in enumerate(["Sequence","Point","Dual"]):
    u=32+j*140
    els.append(f'<circle cx="{u+6}" cy="108" r="6" fill="{colors[j]}"/>')
    label(u+19,114,t)
label(922,114,"Dual − Point (pp)",15,anchor="end")
for i in range(60,91,5):
    els.append(f'<path d="M{x(i/100)} 146 v252" stroke="#d9e2e3" />')
    label(x(i/100),140,i,13,anchor="middle")
for i,tag in enumerate(("qwen4b","qwen8b","hermes3_8b","llama31_8b")):
    y=184+i*64
    label(32,y+5,["Qwen3-4B","Qwen3-8B","Hermes-3-8B","Llama-3.1-8B"][i],17,w=600)
    s,p,d=[data[tag]["methods"][k][0] for k in ("A10_SeqFlow","A9_PointFlow","A11_DualFlow")]
    els.append(f'<path d="M{x(s)} {y} H{x(d)}" stroke="#bed0d0" stroke-width="3"/>')
    for j,a in enumerate((s,p,d)):
        els.append(f'<circle cx="{x(a)}" cy="{y}" r="6" fill="{colors[j]}"/>')
        label(x(a),y+(23 if j==1 else -12),f"{100*a:.2f}",14,colors[j],"middle",600)
    label(920,y+6,f"+{(d-p)*100:.2f}",19,colors[-1],"end",600)
label(32,441,"Development set   /   OOD-600     •     Macro average:  Sequence 73.26    Point 80.53    Dual 84.25",15)
label(32,463,"Source: asdf12221/agents @ e250568    ·    This is localization accuracy, not tool-call success.",13,"#48606b")
els.append("</g></svg>")
(root/"localization.svg").write_text("\n".join(els),encoding="utf8")
