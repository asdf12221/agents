from pathlib import Path
import sys
path=Path(sys.argv[1])
s=path.read_text()
a=s.index("        v=torch.zeros",s.index("def fit_vectors"))
b=s.index("    objective=",a)
s=s[:a]+'''        with torch.no_grad():
            base=predict(case)
        weights=base.detach().requires_grad_(True)
        w_task=torch.autograd.grad(ce(case,weights),weights)[0]
        w_nuisance=torch.autograd.grad(js(weights),weights)[0]
        g=torch.zeros(dimension,device='cuda')
        h=torch.zeros_like(g)
        for idx,(i,j) in enumerate(pairs):
            v=torch.zeros(dimension,device='cuda',requires_grad=True)
            z=forward([case.render(i,j)],direction=v)[0]
            g+=torch.autograd.grad(z,v,w_task[idx],retain_graph=True)[0].detach()
            h+=torch.autograd.grad(z,v,w_nuisance[idx])[0].detach()
        grad_target.append(g)
        grad_noise.append(h)
'''+s[b:]
path.write_text(s)
