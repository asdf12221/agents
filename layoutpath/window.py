"""One residual pulse, four depths, two directions. Native calls keep their own prefix."""

from contextlib import ExitStack
from copy import copy, deepcopy
from itertools import product
import torch
import torch.nn.functional as F
from recovery.intervene import random_like, replay_check
from retention.observe import score, complete
from .paths import swap, axis, trace, writes, edges

TIMES = ("mid", "two", "five", "last")
KINDS = ("pulse", "half", "noise", "raw", "local")
LOCKS = ("pulseM", "pulseA", "noiseM", "noiseA")
BRIDGE = (
    "H",
    "S",
    "all",
    "nullS",
    "early",
    "earlyNull",
    "earlyM",
    "earlyA",
    "earlyNullM",
    "earlyNullA",
)
PULSES = tuple(
    (t, k, s)
    for t, s in product(TIMES, ("w", "b"))
    for k in KINDS + (LOCKS if t == "two" else ())
) + tuple((t, k, "w") for t in TIMES for k in ("relative", "noiseRel"))
NAMES = tuple("_".join(p) for p in PULSES)
LINK = ("cut", "cutNoise", "send", "sendNoise")


def depths(n):
    return dict(zip(TIMES, [n // 2, 2 * n // 3, 5 * n // 6, n - 1]))


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1.0e-12)


def remove(x, a):
    return x - (x @ a) * a


def calibrated(h, d, dose):
    """Compensate for residual rounding, selecting only on delivered norm, never on output."""
    h0 = h.float()
    scale = dose
    lo, hi = scale * 0, scale * 2
    best_d = scale.new_tensor(float("inf"))
    best = h
    for _ in range(10 if h.dtype in (torch.bfloat16, torch.float16) else 1):
        candidate = (h0 + scale * d).to(h.dtype)
        size = (candidate.float() - h0).norm()
        err = (size - dose).abs()
        best = torch.where(err < best_d, candidate, best)
        best_d = torch.minimum(best_d, err)
        lo = torch.where(size < dose, scale, lo)
        hi = torch.where(size < dose, hi, scale)
        scale = (lo + hi) * 0.5
    return best


def digit(
    x,
    *,
    src=None,
    region=None,
    record=None,
    lock="",
    refs=None,
    start=None,
    pulse=None,
    capture=None,
):
    ctx = x.ctx
    n = len(ctx.blocks)
    result = {}
    with ExitStack() as s:
        if src is not None:
            s.enter_context(swap(x, src, region, range(n)))
        if capture is not None:
            for tag, j in depths(n).items():

                def save(mod, args, tag=tag):
                    capture[tag] = args[0][0, -1].float().clone()

                s.callback(ctx.blocks[j].register_forward_pre_hook(save).remove)
        if record is not None or lock:
            writes(s, x, record=record, lock=lock, refs=refs, start=start or 0)
        if pulse is not None:
            direction, dose, a = pulse

            def inject(mod, args):
                h = args[0]
                if h.shape[:2] != (1, 1):
                    raise ValueError("Pulse must affect exactly one position")
                new = calibrated(h, direction, dose)
                sent = (new.float() - h.float())[0, 0]
                result["delivery"] = torch.stack(
                    [dose, sent.norm(), unit(sent) @ direction, unit(sent) @ a]
                ).tolist()
                return (new, *args[1:])

            s.callback(ctx.blocks[start].register_forward_pre_hook(inject).remove)
        y = x.step(output_attentions=True).logits[0, -1]
    # Do not carry donor cache slices or hooks into free decoding.
    r = score(ctx, y, x.pair)
    result.update(r, first=r["choice"])
    result.update(complete(ctx, x.task, x.pre, y))
    return result


def bridge(x, y, filler):
    """Capture the two post-selector contrasts under both historical backgrounds."""
    n = len(x.ctx.blocks)
    e = edges(n)[4]
    refs = {}
    factual, hybrid = {}, {}
    result = {}
    x.position()
    t, _ = trace(x)
    replay_check(x, digit(x, record=refs, capture=factual), True)
    for region in ("H", "S", "all"):
        r = digit(x, src=y, region=region, capture=hybrid if region == "S" else None)
        if region == "all":
            replay_check(y, r)
        result[region] = r
    # Filler is an independent scratch cache. Replaying the same native prefix
    # here keeps the comparison valid even if free filler generation would differ.
    scratch = copy(x)
    scratch.ctx = copy(filler.ctx)
    scratch.ctx.args = x.ctx.args
    scratch.position()
    result["nullS"] = digit(x, src=scratch, region="S")
    for target, prefix in ((y, "early"), (scratch, "earlyNull")):
        # Use a transient view of the receiver. All original suffix entries must
        # be restored before a decoded suffix or a subsequent intervention.
        temp = copy(x)
        temp.ctx = copy(x.ctx)
        temp.ctx.cache = deepcopy(x.ctx.cache)
        with swap(temp, target, "H", range(e)):
            temp.position()
        for lock in ("", "M", "A"):
            check = {} if not lock and prefix == "early" else None
            result[prefix + lock] = digit(
                x, src=temp, region="S", refs=refs, lock=lock, start=e, capture=check
            )
            if check is not None and not torch.equal(check["mid"], hybrid["mid"]):
                raise ValueError("History changed before the intervention boundary")
        del temp
    for k in ("M", "A"):
        replay_check(x, digit(x, refs=refs, lock=k, start=e), True)
    return (
        result,
        t,
        refs,
        {k: factual[k] - hybrid[k] for k in TIMES},
        [float(factual[k].norm()) for k in TIMES],
    )


def directions(w, b, x, label):
    # W minus B for the post-selector factor, averaged over both history settings.
    a = unit(axis(x))
    raw = {k: (w[k] - b[k]) * 0.5 for k in TIMES}
    clean = {k: remove(d, a) for k, d in raw.items()}
    noise = remove(random_like(raw["mid"], label), a)
    support = bool(
        torch.stack([d.norm() for d in [*clean.values(), noise]]).min() > 1.0e-8
    )
    v = unit(clean["mid"])
    info = dict(
        raw=float(raw["mid"].norm()),
        orth=float(clean["mid"].norm()),
        agreement=float(unit(w["mid"]) @ unit(-b["mid"])),
        drift=[float(unit(d) @ v) for d in clean.values()],
    )
    return support, info, (a, raw, clean, noise)


def link(x, y, basis, contrast):
    """Subtract only the realized indirect component, then send it alone on the factual path."""
    a, _, clean, noise = basis
    v = unit(clean["mid"])
    coefficient = (-contrast) @ v
    d = v * coefficient.sign()
    null = unit(remove(noise, v)) * coefficient.sign()
    size = coefficient.abs()
    n = len(x.ctx.blocks)
    x.position()
    temp = copy(x)
    temp.ctx = copy(x.ctx)
    temp.ctx.cache = deepcopy(x.ctx.cache)
    with swap(temp, y, "H", range(2 * n // 3)):
        temp.position()
    out = {}
    for name, vec in (("", d), ("Noise", null)):
        out["cut" + name] = digit(
            x, src=temp, region="S", start=n // 2, pulse=(-vec, size, a)
        )
        out["send" + name] = digit(x, start=n // 2, pulse=(vec, size, a))
    return out


def window(x, refs, basis, dose, norms):
    a, raw, clean, noise = basis
    positions = depths(len(x.ctx.blocks))
    out = {}
    x.position()
    for t, k, s in PULSES:
        vec = (
            noise
            if k.startswith("noise")
            else raw["mid"]
            if k == "raw"
            else clean[t]
            if k == "local"
            else clean["mid"]
        )
        d = unit(vec) * (1 if s == "w" else -1)
        target = dose * (0.5 if k == "half" else 1)
        if k in ("relative", "noiseRel"):
            target = dose.new_tensor(0.08 * norms[TIMES.index(t)])
        lock = k[-1] if k in LOCKS else ""
        out["_".join((t, k, s))] = digit(
            x, pulse=(d, target, a), start=positions[t], refs=refs, lock=lock
        )
    replay_check(x, digit(x), True)
    return out
