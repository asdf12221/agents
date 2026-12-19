"""Local invariants and synthetic positive/negative controls, no checkpoints downloaded."""
import sys,json
from pathlib import Path
import numpy as np
from binding_data import make_group,validate,LEVELS
from binding_screen import classify,prefix,spans
from cf_flow import fit,condition,partition
from cf_trace import cells
from cf_report import classify as select,auc,cosine
from cf_edit import eligible


def test(tok=None):
    rows=[]
    for i in range(6):
        for level in LEVELS:
            for mode in ["copy","mapped"]:
                block=list(make_group(14,i,level,mode,2))
                validate(block)
                ten=list(cells(block))
                assert len(ten)==10
                for j in [0,5]:
                    assert ten[j+4]["condition"]=="joint"
                    assert sum(a!=b for a,b in zip(ten[j]["messages"],ten[j+4]["messages"]))==2
                if tok is not None and i==0:
                    assert len({len(spans(tok,r)[0]) for r in ten})==1
                    r=block[3]
                    for answer in ["gold","foil"]:
                        args=r["gold"]["arguments"].copy()
                        if answer=="foil": args["code"]=r["foil"]
                        text='<tool_call>\n'+json.dumps({"name":"submit","arguments":args})+'\n</tool_call>'
                        parsed=classify(tok,tok.encode(text,add_special_tokens=False),r)
                        assert parsed["choice"]==("correct" if answer=="gold" else "foil")
                        assert parsed["before"]==len(prefix(tok,"code",False))
                    assert classify(tok,[],r)["choice"]=="invalid"
                if level=="direct" and mode=="copy": rows.extend(ten)
    split=partition(rows,42)
    for r in rows:
        r["split"]=split[r["family"]]
        r["choice"]="foil" if r["condition"]=="conflict" else "correct"
    assert sum(eligible(rows))==12
    rows[0]["choice"]="invalid"
    assert sum(eligible(rows))==11
    at,keep,_=select(rows)
    assert len(keep)==4
    c,b=condition(rows,2,3)
    assert np.array_equal(c[:,:2],-b[:,:2]) and np.array_equal(c[:,2:],b[:,2:])
    x=np.random.default_rng(123).normal(size=(60,2,3,8))
    a=fit(rows,x,5,42,4)
    # Editing every held-out input must not change learned axes or training predictions.
    changed=np.array([r["split"]!="fit" for r in rows])
    x[changed]+=20
    other=fit(rows,x,5,42,4)
    assert np.allclose(a["basis"],other["basis"])
    assert np.allclose(a["conditional"][~changed],other["conditional"][~changed])
    assert auc(np.array([0,1]),np.array([0,1]),np.array(["a","b"]))["auc"] is None
    p=np.arange(1,9)
    assert np.isclose(cosine(p,-p),-1)
    print("PASS: paired requests, two-event interaction, strict failures, split isolation, counterfactual conditions, direction")

if __name__=="__main__":
    tok=None
    if len(sys.argv)>1:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
    test(tok)
