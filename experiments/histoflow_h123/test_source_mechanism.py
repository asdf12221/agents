import sys
import numpy as np
from source_mechanism import SIGNS,design,coefficients,route_family,relocate,check
from source_report import components,factorial,summary
from binding_screen import spans
from collections import Counter
from transformers import AutoTokenizer


def test(tok):
    beta=np.arange(8)-4.
    answers={k:design(*k)@beta for k in SIGNS}
    np.testing.assert_allclose(coefficients(answers),beta)
    arms={k:dict(code=dict(margin=v*k[0]*k[1])) for k,v in answers.items()}
    np.testing.assert_allclose(list(factorial(arms).values()),beta)
    for q,v,o in SIGNS:
        assert design(q,v,o)[6]==-v*o
    np.testing.assert_allclose(components(np.array([2.,2.,0.,0.]))[:3],[2.,0.,0.])
    np.testing.assert_allclose(components(np.array([2.,0.,2.,0.]))[:3],[0.,2.,0.])
    assert summary([(0,1),(0,1),(1,0)])["mean"]==.5
    for mode in ("copy","mapped"):
        for i in range(2):
            family=list(route_family(38437,i,6,mode))
            check(tok,family)
            for (d,q,v,o),r in family:
                if v==o==1:
                    a,b=[spans(tok,relocate(r,k))[0] for k in (True,False)]
                    assert a!=b and Counter(a)==Counter(b)
    print("PASS factorial signs, separation, cluster weights, routes, selector length, matched exposure")


if __name__=="__main__":test(AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True))
