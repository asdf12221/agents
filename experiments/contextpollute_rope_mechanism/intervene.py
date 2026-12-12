"""Post-RoPE interventions for a single unpadded, full-attention Qwen3/Llama.
The base cache is never rotated. Only logits on historical indices are replaced.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
from transformers import AttentionInterface

@dataclass(frozen=True)
class Arm:
    name: str
    mode: str = "base"
    delta: float = 0.
    relative: bool = False
    band: int = -1
    omit: bool = False
    region: str = "turn"


def check_spans(spans, t):
    prev = 0
    for (s, e), p in sorted(spans):
        if not (prev <= s < e <= t and 0 <= p <= 1):
            raise ValueError(f"Invalid or overlapping span: {s,e,p}, t={t}")
        prev = e


def offsets(spans, t, arm, weighted):
    check_spans(spans, t)
    return [(s, e, float(p), arm.delta * ((t-e+1) if arm.relative else 1)
             * (float(p) if weighted else 1.)) for (s,e),p in sorted(spans)]


def geometry(plan, t, step=0):
    # Purely virtual key positions. Early layers and the causal mask do not move.
    n = sum(e-s for s,e,_,_ in plan)
    if not n:
        return {}
    q = t + step
    after = equal = 0
    mean_distance = 0.
    for s,e,_,delta in plan:
        b = q - delta
        after += max(0, e - max(s, math.floor(b)+1))
        equal += int(s <= b < e and b == int(b))
        mean_distance += (e-s) * (b - (s+e-1)/2)
    return dict(future_frac=after/n, equal_frac=equal/n,
                mean_signed_distance=mean_distance/n,
                min_signed_distance=min(q-e+1-d for _,e,_,d in plan))


def rotate(k, cos, sin):
    a,b = k.float().chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), dim=-1).to(k.dtype)


def change(x, r, kind, log_prior=None):
    """x,r: [H,Q,|S|]. Match over the UNION of selected positions, per head/query."""
    if kind == "rot":
        return r
    if kind == "base":
        return x
    if kind == "d2":
        return x + log_prior
    b = torch.logsumexp(r, -1, keepdim=True) - torch.logsumexp(x, -1, keepdim=True)
    if kind == "match":
        return x+b
    if kind == "restore":
        return r-b
    raise ValueError(kind)


def make_phase(freq, plan, arm, bands):
    if not 1 <= bands <= len(freq):
        raise ValueError("bands must be between 1 and head_dim/2")
    weight = torch.ones_like(freq)
    if arm.band >= 0:
        js = torch.tensor_split(torch.arange(len(freq), device=freq.device), bands)[arm.band]
        weight.fill_(int(arm.omit))
        weight[js] = int(not arm.omit)
    angles = torch.cat([(freq*d*weight).expand(e-s,-1) for s,e,_,d in plan])
    return angles.cos(), angles.sin()


class Probe:
    def __init__(self, freq, plan, arm, n_layers, n_heads, *, bands=8,
                 skip=.15, layers=None, heads=None):
        self.arm, self.plan, self.trace = arm, plan, {}
        self.n_layers = n_layers
        self.start = 0 if arm.mode == "d2" else int(n_layers*skip)
        self.layers = layers
        self.heads = None
        self.idx = None
        self.capture = False
        self.err = []
        self.calls = 0
        self.extra = {}
        self.submass = {}
        self.comparators, self.fixed = {}, {}
        self.moves = any(d for _,_,_,d in plan) and arm.mode != "d2"
        if not plan:
            return
        dev = freq.device
        self.idx = torch.cat([torch.arange(s,e,device=dev) for s,e,_,_ in plan])
        self.prior = torch.tensor([math.log(max(.05,1-p))
                                   for s,e,p,_ in plan for _ in range(e-s)], device=dev)
        self.cos, self.sin = make_phase(freq.float(), plan, arm, bands)
        if heads is not None:
            self.heads = torch.tensor([h in heads for h in range(n_heads)], device=dev)[:,None,None]

    def attention(self, li, query, key, value, scaling, mask):
        B,H,Q,D = query.shape
        _,G,K,_ = key.shape
        if B != 1 or H % G or Q > K:
            raise ValueError("Expected batch=1, grouped-query or multi-head attention")
        self.calls += 1
        q = query[0].reshape(G,-1,D).float()

        def score(k):
            return torch.bmm(q,k.float().transpose(1,2)).reshape(H,Q,-1)*scaling

        z = score(key[0])
        # Custom backends can get no HF mask. Build bottom-right causal masking explicitly.
        if Q > 1:
            blocked = torch.ones(Q,K,dtype=torch.bool,device=z.device).triu(K-Q+1)
            z.masked_fill_(blocked, -torch.inf)
        if mask is not None:
            m = mask[0,...,:K]
            if m.dtype == torch.bool:
                z.masked_fill_(~m, -torch.inf)
            else:
                z += m.float()
        active = li >= self.start and (self.layers is None or li in self.layers)
        if self.idx is not None:
            x = z.index_select(-1,self.idx)
            r = x
            if active and self.moves and (self.arm.mode != "base" or self.capture):
                kr = rotate(key[0].index_select(1,self.idx), self.cos, self.sin)
                r = score(kr)
                if self.heads is not None:
                    r = torch.where(self.heads,r,x)
            u = change(x,r,self.arm.mode,self.prior) if active else x
            if self.heads is not None:
                u = torch.where(self.heads,u,x)
            # Keep the same Q, keys outside S, and all values for each local comparison.
            match = self.arm.mode in {"match","restore"}
            def mass(candidate):
                return z.index_copy(-1,self.idx,candidate).softmax(-1).index_select(-1,self.idx).sum(-1)
            if self.capture:
                m0 = mass(x)
                mr = m0 if r is x else mass(r)
                # Every additional sign/size evaluated on the exact vanilla Q and prefix.
                for name,(cos,sin) in self.comparators.items():
                    alt = x
                    if active:
                        alt = score(rotate(key[0].index_select(1,self.idx),cos,sin))
                        if self.heads is not None:
                            alt = torch.where(self.heads,alt,x)
                    self.fixed.setdefault(name,{})[li] = mass(alt)
            if match:
                if self.capture:
                    target = mr if self.arm.mode == "match" else m0
                else:
                    target = mass(r if self.arm.mode == "match" else x)
            z.index_copy_(-1,self.idx,u)
            prob = z.softmax(-1)
            if self.capture or match:
                mu = prob.index_select(-1,self.idx).sum(-1)
                if match:
                    self.err.append((mu-target).abs().amax())
                if self.capture:
                    tv = (u.softmax(-1)-x.softmax(-1)).abs().sum(-1)*.5
                    self.trace[li] = torch.stack((m0,mr,mu,tv),-1)
        else:
            prob = z.softmax(-1)
            if self.capture:
                self.trace[li] = z.new_zeros((H,Q,4))
        if self.capture and self.extra:
            self.submass[li] = torch.stack([
                sum(prob[...,s:e].sum(-1) for (s,e),_ in ss).mean(0)
                for ss in self.extra.values()])
        y = torch.bmm(prob.reshape(G,-1,K),value[0].float()).reshape(H,Q,D)
        return y.to(query.dtype).transpose(0,1).unsqueeze(0).contiguous(), None

    def max_error(self):
        return torch.stack(self.err).amax().item() if self.err else None


_ACTIVE = ContextVar("rope_probe")
_BACKEND = "private_rope_audit_v1"

def _dispatch(module, query, key, value, attention_mask, scaling, dropout=0., **kwargs):
    if dropout or kwargs.get("sliding_window") is not None:
        raise ValueError("Use eval() and full attention")
    return _ACTIVE.get().attention(module.layer_idx,query,key,value,scaling,attention_mask)

AttentionInterface.register(_BACKEND,_dispatch)


@contextmanager
def audit(model, probe):
    old = model.config._attn_implementation
    token = _ACTIVE.set(probe)
    model.config._attn_implementation = _BACKEND
    try:
        yield
        if probe.calls < probe.n_layers:
            raise RuntimeError("Model bypassed the attention hook")
    finally:
        model.config._attn_implementation = old
        _ACTIVE.reset(token)
