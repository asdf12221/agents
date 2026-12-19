"""No downloads. Test controlled cases, treatment ranking and signed interactions."""
import sys,json
import numpy as np
from binding_data import make_group,LEVELS
from binding_screen import spans
from deep_cases import variants
from deep_grid import categories
from deep_report import utility,interaction


def test(tok):
    for level in LEVELS:
        for mode in ("copy","mapped"):
            for side in (0,1):
                r=list(make_group(413,0,level,mode,6))[3+4*side]
                v=dict(variants(r))
                assert len(v)==9
                assert all(t["gold"]==r["gold"] and t["messages"][-1]==r["messages"][-1] for t in v.values())
                for name,t in v.items():
                    if name.startswith("pair"):
                        m=t["messages"]
                        target=json.loads(m[t["trusted"]]["content"])
                        assert json.loads(m[t["events"][0]]["content"])["code"]==target["code"]
                        assert len({target["item"],json.loads(m[-3]["content"])["item"],
                                    json.loads(m[-6]["content"])["item"]})==3
                        assert sum(u!=w for u,w in zip(m,v["pair00"]["messages"]))==name.count("1")
                if tok:
                    n={k:len(spans(tok,t)[0]) for k,t in v.items()}
                    assert n["swap"]==len(spans(tok,r)[0])
                    assert len({n[k] for k in n if k.startswith("pair")})==1
                    assert n["rival1"]==n["trusted1"] and n["rival3"]==n["trusted3"]
    x=np.array([0,1,0,1]);y=np.array([1,0,0,1])
    assert categories(x,y,.5).tolist()==[0,1,2,3]
    rank=dict(baseline="foil",candidates=[
        dict(pred=.8,mass=.1,norm=2,delta=1),dict(pred=.3,mass=.9,norm=4,delta=0)])
    assert utility(rank)==dict(pred=1,mass=0,norm=0,random_expected=.5,best=1,last=0)
    rank["baseline"]="correct";rank["candidates"][0]["delta"]=-1
    assert utility(rank)["pred"]==-1
    p={f"pair{i:02b}":dict(choice="correct" if i<3 else "foil",margin=3 if i<3 else 0,
        conditional=int(i==3)) for i in range(4)}
    assert interaction(p)==[1,1,1,0,1,1,1,3,1]
    print("PASS: pure factorial, matched perturbations, four states, ranking, rescue and damage")

if __name__=="__main__":
    tok=None
    if len(sys.argv)>1:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
    test(tok)
