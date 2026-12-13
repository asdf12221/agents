"""Finite OOD-600 screen. The sole randomization is one frozen permutation of question IDs."""
from functools import lru_cache
from math import comb

N=600
STAGES=(100,240,400,600)
VIEWS=("polluted","clean")
# Two models, 29 candidate arms, two views, three prespecified looks.
TESTS=2*29*len(VIEWS)*(len(STAGES)-1)
CUTOFF=1/(20*TESTS)
RULE=dict(stages=list(STAGES),population=N,tests=TESTS,family_alpha=.05,
          cutoff=CUTOFF,statistic="conditional hypergeometric, worst feasible discordance total",
          unit="uniform question permutation shared by both models and views",
          required_full_net_wins={"polluted":1,"clean":0})

@lru_cache(maxsize=100000)
def choose(a,b):
    return comb(a,b) if 0<=b<=a else 0

@lru_cache(maxsize=32768)
def tail_upper(n,w,l,need):
    """Upper bound the lower-tail probability for ANY full arm meeting the view's criterion.

    Conditional on d observed disagreements, their signs are a simple random sample
    of d out of D total disagreements. For fixed D the least favorable good arm has
    ceil((D + need)/2) wins. Maximize over D; n-d observed ties constrain D.
    No independence or exchangeability assumption on actual outcomes across seeds.
    """
    if need not in (0,1) or min(w,l)<0 or not (w+l<=n<=N):
        raise ValueError("Invalid paired counts")
    if w>=l:
        return 1.
    d=w+l
    worst=0.
    for D in range(d,d+N-n+1):
        W=(D+need+1)//2
        L=D-W
        if L<l:
            continue
        num=sum(choose(W,i)*choose(L,d-i) for i in range(max(0,d-L),min(W,w)+1))
        worst=max(worst,num/choose(D,d))
    return worst

def decide(n,by_view):
    if n not in STAGES[:-1] or set(by_view)!=set(VIEWS):
        raise ValueError("Unexpected interim look")
    reasons=[]
    details={}
    for view in VIEWS:
        item=by_view[view]
        w,l=item["wins"],item["losses"]
        if item["n"]!=n or w+l+item["ties"]!=n or min(w,l,item["ties"])<0:
            raise ValueError("Not a complete matched sample")
        need=int(view=="polluted")
        impossible=w-l+N-n<need
        p=tail_upper(n,w,l,need)
        details[view]=dict(n=n,wins=w,losses=l,ties=n-w-l,delta_pp=100*(w-l)/n,
                           p_upper=p,impossible=impossible)
        if impossible or p<CUTOFF:
            reasons.append(view)
    return dict(stop=bool(reasons),reason=reasons,views=details)

def advance(active,n,stats):
    if len(active)!=len(set(active)) or not active or active[0]!="vanilla":
        raise ValueError("Missing baseline or duplicate arm")
    decisions={arm:decide(n,{v:stats[v][arm] for v in VIEWS}) for arm in active[1:]}
    keep=["vanilla"]+[arm for arm in active[1:] if not decisions[arm]["stop"]]
    return dict(n=n,active=active,keep=keep,decisions=decisions,
                stopped=[arm for arm in active[1:] if decisions[arm]["stop"]])
