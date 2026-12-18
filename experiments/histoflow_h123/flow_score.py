"""Optional clean-only conditional flow matching residual. No class labels."""
import torch
import numpy as np
from torch import nn


def fit_flow(features,seed=42,steps=400):
    # Time interpolates from standard Gaussian (0) to standardized feature (1).
    torch.manual_seed(seed)
    x=torch.tensor(features[:,-1],dtype=torch.float32)
    mean=x.mean(0); std=x.std(0).clamp_min(.0001)
    x=(x-mean)/std
    d=x.size(1)
    f=nn.Sequential(nn.Linear(d+1,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,d))
    optimizer=torch.optim.AdamW(f.parameters(),lr=.001)
    def residual(batch,noise,t):
        middle=t*batch+(1-t)*noise
        estimate=f(torch.cat([middle,t],1))
        return (estimate-(batch-noise)).square().mean(-1)
    for _ in range(steps):
        batch=x[torch.randint(len(x),(64,))]
        loss=residual(batch,torch.randn_like(batch),torch.rand(64,1)).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    f.eval()
    # Fixed common noise for paired comparisons. This is not a likelihood.
    noise=torch.randn(16,d)
    @torch.inference_mode()
    def score(z):
        data=(torch.tensor(z[:,-1],dtype=torch.float32)-mean)/std
        return torch.stack([residual(data,e.expand_as(data),torch.full((len(data),1),(i+.5)/16))
                            for i,e in enumerate(noise)]).mean(0).numpy()
    return score
