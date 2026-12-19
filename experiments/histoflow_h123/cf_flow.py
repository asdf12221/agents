"""Clean-only conditional velocity fields. No task outcomes or answer IDs enter fitting."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from datasets_h123 import load
from design import dump,digest,file_hash


def partition(rows,seed):
    # Every difficulty, source swap and recoding variant stays within its latent family.
    fam=sorted({r["family"] for r in rows},key=lambda x:digest((seed,x)))
    if len(fam)<6: raise ValueError("need at least six families")
    return {g:("fit" if i<len(fam)//2 else "cal" if i<2*len(fam)//3 else "test")
            for i,g in enumerate(fam)}


def condition(rows,L,S):
    out=[]
    for r in rows:
        side=1-2*r["side"]
        auth=1 if r["authority"]=="A" else -1
        out.append([side,auth,side*auth,int(r["mode"]=="mapped"),int(r["schema_first"]=="flag")]+
                   [int(r["level"]==k) for k in ("direct","similar","route","chain")])
    c=np.repeat(np.array(out,float),L*S,axis=0)
    layer=np.repeat(np.eye(L),S,axis=0)
    stage=np.tile(np.eye(S),(L,1))
    c=np.c_[c,np.tile(np.c_[layer,stage],(len(rows),1))]
    alt=c.copy();alt[:,:2]*=-1
    return c,alt


class Velocity(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d+c+1,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,d))
    def forward(self,x,c,t):
        return self.net(torch.cat([x,c,t],dim=-1))


def train(z,c,steps,seed):
    torch.manual_seed(seed)
    x=torch.tensor(z,dtype=torch.float32);context=torch.tensor(c,dtype=torch.float32)
    net=Velocity(x.shape[1],context.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for _ in range(steps):
        ix=torch.randint(len(x),(128,))
        eps=torch.randn_like(x[ix]); t=torch.rand(len(ix),1)
        estimate=net((1-t)*eps+t*x[ix],context[ix],t)
        loss=(estimate-x[ix]+eps).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()


@torch.no_grad()
def probe(net,z,c,seed):
    # Same quadrature and Gaussian draws for every condition, event and context.
    d=z.shape[1]
    eps=torch.randn(1,24,d,generator=torch.Generator().manual_seed(seed))
    t=torch.linspace(.25,.9,24)[None,:,None]
    scores=[]; directions=[]
    for i in range(0,len(z),512):
        x=torch.tensor(z[i:i+512],dtype=torch.float32)[:,None]
        ctx=torch.tensor(c[i:i+512],dtype=torch.float32)[:,None].expand(-1,24,-1)
        pred=net((1-t)*eps+t*x,ctx,t.expand(len(x),-1,-1))
        residual=pred-(x-eps)
        scores.append(residual.square().mean((1,2)).numpy())
        # Predicted clean endpoint minus observed endpoint, in standardized PCA coordinates.
        directions.append(((1-t)*residual).mean(1).numpy())
    return np.concatenate(scores),np.concatenate(directions)


@torch.no_grad()
def forecast(model,ctx,rank,seed):
    # Shared base draws; predict next coordinates without the current observed endpoint.
    noise=torch.randn(8,rank,generator=torch.Generator().manual_seed(seed))
    noise=torch.cat([noise,-noise])
    out=[]
    for i in range(0,len(ctx),512):
        c=torch.as_tensor(ctx[i:i+512],dtype=torch.float32)[:,None].expand(-1,len(noise),-1)
        y=noise[None].expand(len(c),-1,-1)
        for j in range(12):
            t=torch.full((*y.shape[:-1],1),j/12)
            y=y+model(y,c,t)/12
        out.append(y.mean(1).numpy())
    return np.concatenate(out)


def fit(rows,x,steps,seed,dim):
    N,L,S,D=x.shape
    fit_rows=np.array([r["split"]=="fit" and r["condition"]=="agree" for r in rows])
    train_mask=np.repeat(fit_rows,L*S)
    rank=min(dim,D,int(fit_rows.sum())*S-1)
    z=[];basis=[];centers=[]
    for l in range(L):
        f=PCA(n_components=rank,svd_solver="randomized",random_state=seed).fit(x[fit_rows,l].reshape(-1,D))
        scale=np.sqrt(f.explained_variance_).clip(1e-6)
        z.append(f.transform(x[:,l].reshape(-1,D)).reshape(N,S,rank)/scale)
        centers.append(f.mean_)
        basis.append(scale[:,None]*f.components_)
    z=np.stack(z,axis=1)
    prev=np.zeros_like(z);prev[:,1:]=z[:,:-1]
    z=z.reshape(-1,rank);prev=prev.reshape(-1,rank)
    c,b=condition(rows,L,S)
    results={"basis":np.stack(basis),"z":z.reshape(N,L,S,rank)}
    for name,ctx,alt in [("conditional",c,b),("blind",c[:,2:],None),
                         ("transition",np.c_[c,prev],np.c_[b,prev])]:
        model=train(z[train_mask],ctx[train_mask],steps,seed)
        loss,u=probe(model,z,ctx,seed+1)
        results[name]=loss.reshape(N,L,S)
        if name=="transition":
            targets={"fm":forecast(model,ctx,rank,seed+23),
                     "linear":Ridge(alpha=1.).fit(ctx[train_mask],z[train_mask]).predict(ctx)}
            for estimator,values in targets.items():
                coordinates=values.reshape(N,L,S,rank)
                alignment=[]; errors=[]
                for l in range(1,L):
                    expected=coordinates[:,l]@basis[l]+centers[l]
                    actual=x[:,l]-x[:,l-1]
                    shift=expected-x[:,l-1]
                    alignment.append(np.sum(actual*shift,-1)/np.maximum(np.linalg.norm(actual,axis=-1)*np.linalg.norm(shift,axis=-1),1e-9))
                    errors.append(np.linalg.norm(x[:,l]-expected,axis=-1)/np.maximum(np.linalg.norm(actual,axis=-1),1e-9))
                results[estimator+"_alignment"]=np.stack(alignment,axis=1)
                results[estimator+"_error"]=np.stack(errors,axis=1)
        if name=="conditional":
            # Local directional sensitivity of the estimated endpoint correction.
            rng=np.random.default_rng(seed+19)
            samples=[]
            for _ in range(4):
                delta=rng.normal(size=z.shape)
                delta*=.05*np.sqrt(rank)/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-9)
                _,pos=probe(model,z+delta,ctx,seed+1)
                _,neg=probe(model,z-delta,ctx,seed+1)
                samples.append(np.linalg.norm(pos-neg,axis=1)/(.1*np.sqrt(rank)))
            results["sensitivity"]=np.mean(samples,axis=0).reshape(N,L,S)
        if alt is not None:
            other,w=probe(model,z,alt,seed+1)
            results[name+"_gap"]=(loss-other).reshape(N,L,S)
            results[name+"_dir"]=(u-w).reshape(N,L,S,rank)
            results[name+"_repair"]=u.reshape(N,L,S,rank)
    base=Ridge(alpha=1.).fit(c[train_mask],z[train_mask])
    a=base.predict(c);v=base.predict(b)
    results["ridge_dir"]=(a-v).reshape(N,L,S,rank)
    results["ridge_gap"]=(((z-a)**2-(z-v)**2).mean(1)).reshape(N,L,S)
    # Match layer, stage and requested physical side; never use answer values.
    dist=np.zeros((N,L,S,2))
    side=np.array([r["side"] for r in rows])
    Z=results["z"]
    for l in range(L):
        for s in range(S):
            for j in (0,1):
                pool=Z[fit_rows&(side==j),l,s]
                nn=NearestNeighbors(n_neighbors=min(5,len(pool))).fit(pool)
                dist[:,l,s,j]=nn.kneighbors(Z[:,l,s])[0].mean(1)
    results["knn_gap"]=(dist[...,0]-dist[...,1])*(1-2*side[:,None,None])
    if not all(np.isfinite(v).all() for v in results.values()): raise ValueError("nonfinite fit")
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=1600);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--dim",type=int,default=32)
    a=p.parse_args()
    if min(a.steps,a.dim)<1: p.error("positive settings")
    meta=load(a.trace/"manifest.json")
    root=Path(meta["screen"])
    if file_hash(root/"manifest.json")!=meta["screen_hash"]: raise ValueError("screen changed")
    n=sum(load(root/"manifest.json")["design"]["groups"].values())
    files=[a.trace/f"{i:06d}_{j}.json" for i in range(n) for j in range(10)]
    rows=[dict(load(f),file=f.stem) for f in files]
    mapping=partition(rows,a.seed)
    for r in rows:r["split"]=mapping[r["family"]]
    first=np.load(files[0].with_suffix(".npz"))["x"]
    x=np.empty((len(files),*first.shape),np.float32)
    for i,f in enumerate(files):
        with np.load(f.with_suffix(".npz")) as z:x[i]=z["x"]
    result=fit(rows,x,a.steps,a.seed,a.dim)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/"flow.npz",**result)
    dump(a.out/"rows.json",rows)
    dump(a.out/"config.json",dict(trace=str(a.trace),manifest=meta,steps=a.steps,seed=a.seed,
                                  rank=result["z"].shape[-1],code=file_hash(__file__),families=mapping))
    print("fit",len(mapping),"families",result["z"].shape)

if __name__=="__main__": main()
