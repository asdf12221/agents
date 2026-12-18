"""Regression tests for crossed labels, fit/cal balance, and paired decisions."""
import sys,json
from collections import Counter,defaultdict
from datasets_h123 import controlled,factorial
from outcomes import report
from decode976 import run


def test():
    count=Counter((r["split"],r["query"]) for r in controlled(250,42))
    assert count=={(p,q):n for p,n in [("fit",98),("cal",41),("test",333)] for q in (0,1)}
    groups=defaultdict(list)
    for r in factorial(250,42): groups[r["group"]].append(r)
    assert len(groups)==111
    for rows in groups.values():
        assert len(rows)==12
        for world in (0,1,None):
            versions=[r for r in rows if r["world"]==world]
            assert len(versions)==4
            assert len({json.dumps(r["messages"][:-1]) for r in versions})==1
            assert {r["requested_field"] for r in versions}=={"red","blue"}
        for q in (0,1):
            for mode in ("active","passive"):
                block=[r for r in rows if r["query"]==q and r["mode"]==mode]
                assert len({json.dumps(r["gold"]) for r in block})==1
                assert len({r["messages"][-1]["content"] for r in block})==1
                assert all((r["requested_field"]==r["changed_field"])==(mode=="active") for r in block)
    data=[]
    for i,(base,after) in enumerate([(1,0),(0,1),(1,1),(0,0)]):
        for tag in ("clean","relevant"):
            data.append(dict(dataset="controlled",group=str(i),key=str(i),split="test",condition=tag,
                    arms=dict(base=dict(exact=base if tag=="relevant" else 1),pair_1=dict(exact=after))))
    result=report(data)
    assert result["absolute"]["controlled/relevant"]["base"]["exact"]["mean"]==.5
    assert result["baseline_contrasts"]["controlled/clean->relevant"]["n_10"]==2
    assert result["changes"]["controlled/relevant/pair_1"]["n_01"]==1
    if len(sys.argv)>1:
        result=run(*sys.argv[1:])
        assert abs(result["event"]["auc"]-.5)<1e-6
        if len(sys.argv)>2: assert len(result["factorial_refit"])==4
    print("PASS balance, crossed task labels, paired recovery and breakage")

if __name__=="__main__": test()
