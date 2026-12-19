"""Offline checks with a local tokenizer. Does not require pretrained weights."""
import sys,torch
from transformers import AutoTokenizer
from discovery_write import redistribute,adjustment
from discovery_carry import build,problem,validate
from source_mechanism import route_family
from binding_screen import spans

def test(tok):
    torch.manual_seed(10)
    x=torch.rand(1,4,1,12).softmax(-1)
    a=x[...,:3];b=x[...,3:7]
    u,v=redistribute(a,b,1.)
    torch.testing.assert_close(a.sum(-1)+b.sum(-1),u.sum(-1)+v.sum(-1))
    torch.testing.assert_close(u.sum(-1)/v.sum(-1),torch.exp(torch.tensor(1.))*a.sum(-1)/b.sum(-1))
    z=torch.randn(1,2,12,8);proj=torch.nn.Linear(32,24)
    delta=adjustment(x,z,proj,([0,1,2],[3,4,5,6]),1.)
    def project(w):return proj((w@z.repeat_interleave(2,dim=1)).transpose(1,2).flatten(2))
    torch.testing.assert_close(project(x)+delta,project(torch.cat([u,v,x[...,7:]],-1)))
    for i in range(8):
        for shared in (True,False):
            p=problem(19417,i,shared)
            for second in ("A","B"):
                validate([build(tok,p,first,second) for first in ("A","B")],shared)
        for d in range(4):
            a,b=[spans(tok,r)[0] for (h,q,v,o),r in route_family(58013,i,6,"copy") if h==d and v==o==1]
            assert len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1
    print("PASS mass conservation, odds ratio, GQA equivalence, fixed prefix and source switches")

if __name__=="__main__":test(AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True))
