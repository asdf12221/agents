import tempfile
from pathlib import Path
import numpy as np
from analysis import main,summary
from design import dump


def test():
    assert summary([1,1,-1],["a","a","b"])["mean"]==0
    rng=np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        split={}
        for part,n in zip(("fit","cal","test"),(40,24,20)):
            split[part]=list(range(n))
            (root/part).mkdir()
            for i in range(n):
                path=root/part/f"{i:05d}"
                states=rng.normal(size=(6,13))
                effect={c:{k:dict(name=0,args=int(k=="both" and c=="polluted"))
                    for k in ("base","call","receipt","both","rotate","sham")}
                    for c in ("clean","polluted","placebo")}
                dump(path.with_suffix(".json"),dict(id=i,group=str(i),kind="test",
                    effects=effect,schema=False,same_tool=False,pairs=1,domain="test"))
                np.savez(path.with_suffix(".npz"),clean=states,polluted=states,placebo=states)
        dump(root/"manifest.json",dict(split=split,args=dict(audit=False)))
        main(root)
        import json
        t=json.loads((root/"results.json").read_text())["tests"]
        assert t["H1"]["mean"]==t["H2"]["mean"]==0
        assert t["H3"]["mean"]==1 and t["H3"]["holm_p"]<.05
        print("PASS: paired nulls, planted effect, clustering, Holm, report")

if __name__=="__main__": test()
