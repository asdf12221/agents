"""Hold history count and update counts fixed while varying clean training data."""

from __future__ import annotations

import copy
import math
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F

from ..agentflow_traj.data_native import align_decision_turn, _apply_template_safe
from ..c8_d5.cohort import jsonl
from ..c8_d5.detector import (
    DepthNLLDetector,
    SweetSpotFlowDetector,
    agg_layers,
    build_sweetspot_view,
)
from ..e56.sources import stable, sha
from ..e56.train import cached_view
from ..e56.build import read_record
from .io import write, cached
from .scores import Pair, _SweetSpotFlowNet

CP = ("cp", "cp_blank", "cp_no_desc", "cp_both")
EXTERNAL = ("e3", "e3repeat", "e6", "ap")
MIX = ("e6_ap", "e6_cp")
CELLS = CP + EXTERNAL + MIX


def reduced(history, tools, arm):
    """Keep all event payloads and schema keys, including arguments named 'description'."""
    if arm not in CP or history[0]["role"] != "system":
        raise ValueError("Invalid template control")
    ms = copy.deepcopy(history)
    if arm in ("cp_blank", "cp_both"):
        ms[0]["content"] = ""

    def strip(obj, names=False):
        if isinstance(obj, list):
            return [strip(x) for x in obj]
        if isinstance(obj, dict):
            return {
                k: strip(
                    v,
                    not names
                    and k
                    in ("properties", "$defs", "definitions", "patternProperties"),
                )
                for k, v in obj.items()
                if names or k != "description" or not isinstance(v, str)
            }
        return obj

    schemas = strip(tools) if arm in ("cp_no_desc", "cp_both") else copy.deepcopy(tools)
    return dict(messages=ms, tools=schemas)


def feature(path, sig, run):
    if not path.exists():
        data = run()
        if data is None:
            raise ValueError("Unexpected loss of clean support after prefix change")
        n, view = data
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, sig=sig, n=n, **view)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as obj:
        if str(obj["sig"]) != sig or int(obj["n"]) < 1:
            raise ValueError("Wrong clean feature cache")
        value = {k: obj[k] for k in obj.files if k not in ("sig", "n")}
        if not all(np.isfinite(x).all() for x in value.values()):
            raise ValueError("Non-finite feature")
        return int(obj["n"]), value


def cp_indices(refs, n):
    """Keep the full fit order. Exercise both receipt patterns in the tiny smoke."""
    if n == len(refs):
        return list(range(n))
    if n != 6 or n > len(refs):
        raise ValueError("CP requires the complete fit split or the six-row smoke")
    plain = [i for i, v in enumerate(refs) if not np.any(v["is_tool"])]
    tools = [i for i, v in enumerate(refs) if np.any(v["is_tool"])]
    chosen = plain[: min(n - 1, len(plain))]
    chosen.extend(tools[: n - len(chosen)])
    if len(chosen) != n:
        raise ValueError("Insufficient mixed CP smoke support")
    return sorted(chosen)


def cp_view(ext, data, reference):
    """Follow R4's CP split, where an earlier assistant turn need not call a tool.

    The external pool has a separate receipt requirement in e56.train.extract_one.
    In CP a missing receipt is legal only if the archived clean roles agree.
    """
    msgs, cand = align_decision_turn(data["messages"])
    if (
        not msgs
        or msgs[-1]["role"] != "user"
        or not cand
        or not any(msgs[i]["role"] in ("assistant", "tool") for i in cand)
    ):
        raise ValueError("Incomplete CP training history")
    if len(cand) != len(reference["roles"]) or any(
        (msgs[i]["role"] == "tool") != (role == "tool")
        for i, role in zip(cand, reference["roles"])
    ):
        raise ValueError("CP receipt positions differ from R4")
    _apply_template_safe(ext.tok, msgs, data["tools"], add_generation_prompt=True)
    raw = ext.extract_view_record(msgs, cand, data["tools"])
    if raw is None or list(raw["roles"]) != list(reference["roles"]):
        raise ValueError("CP event roles differ from R4")
    view = build_sweetspot_view(raw, len_free=True)
    if view["z_raw"].shape != (len(cand), 8, 10) or not all(
        np.isfinite(x).all() for x in view.values()
    ):
        raise ValueError("Invalid CP features")
    return int(raw["n_tokens"]), view


def cp_variants(c, dest, n):
    # Re-extract all four cells so even CP full uses the same current GPU path.
    records = torch.load(c["files"]["cp"], map_location="cpu", weights_only=False)[
        "records"
    ]
    fits = [r for r in records if r["split"] == "fit"]
    refs = c["bank"]["fit"]
    if (
        len(fits) != len(refs)
        or [str(r["sid"]) for r in fits] != c["bank"]["split_ids"]["fit"]
    ):
        raise ValueError("Clean split changed")
    indices = cp_indices(refs, n)
    raw = {r["id"]: r for r in jsonl(c["files"]["val"])}
    views, logs = {k: [] for k in CP}, []
    for j, i in enumerate(indices, 1):
        r, ref = fits[i], refs[i]
        row = raw[r["uid"]]
        receipts = int(np.count_nonzero(ref["is_tool"]))
        item = dict(
            uid=r["uid"],
            sid=str(r["sid"]),
            tools=len(row["current_tools"]),
            fit_index=i,
            receipts=receipts,
        )
        for arm in CP:
            data = reduced(row["original_context"], row["current_tools"], arm)
            sig = stable([c["tag"], arm, r["uid"], data])
            length, v = feature(
                dest / "features" / arm / f"{i:04d}.npz",
                sig,
                lambda: cp_view(c["ext"], data, r["clean"]),
            )
            if (
                not np.array_equal(v["is_tool"], ref["is_tool"])
                or not np.array_equal(v["role_oh"], ref["role_oh"])
                or v["z_raw"].shape != ref["z_raw"].shape
            ):
                raise ValueError("Changed event sequence")
            if arm == "cp":
                if length != int(r["clean"]["n_tokens"]):
                    raise ValueError("CP clean extraction path differs")
                item["mean_abs_z_drift"] = float(
                    np.mean(np.abs(v["z_raw"] - ref["z_raw"]))
                )
            views[arm].append(v)
            item[arm] = length
        logs.append(item)
        if j == 1 or j % 20 == 0 or j == n or not receipts:
            print("prefix factorial", j, "/", n, "fit_index", i, "receipts", receipts)
    if any(all(x["cp"] == x[k] for x in logs) for k in CP[1:]):
        raise ValueError("Template change did not render")
    write(dest / "prefix_audit.json", logs)
    return views, logs


def external(c, work, n, seed):
    pool = {r["sid"]: r for r in c["pool"]}
    assigned = c["train"]
    candidates = {k: assigned[k] for k in EXTERNAL if k != "ap"}
    candidates["ap"] = sorted(set(assigned["e5"]) - set(assigned["e3"]))
    selected = {
        arm: sorted(set(ids), key=lambda sid: stable([seed, sid]))[:n]
        for arm, ids in candidates.items()
    }
    views = {a: [] for a in EXTERNAL}
    log = {a: [] for a in EXTERNAL}
    with (work / "pool" / "pool.jsonl").open("rb") as f:
        for arm, ids in selected.items():
            if len(ids) != n:
                raise ValueError("Insufficient clean sources")
            for sid in ids:
                rec = pool[sid]
                record = read_record(f, rec)
                path = c["cache"] / (rec["record_hash"][:32] + ".npz")
                if not path.is_file():
                    raise FileNotFoundError(path)
                size, v = cached_view(path, None, None, rec)
                views[arm].append(v)
                log[arm].append(
                    dict(
                        sid=sid,
                        tag=rec["tag"],
                        tokens=size,
                        tools=len(record["tools"]),
                        events=rec["events"],
                        sha=sha(path),
                    )
                )
    return views, log


def sample_indices(n, count, gen):
    if min(n, count) <= 0:
        raise ValueError("Empty pack")
    return torch.cat(
        [torch.randperm(n, generator=gen) for _ in range(math.ceil(count / n))]
    )[:count]


def fit_flow(vs, seed, device, epochs, budget):
    # Identical to SweetSpotFlowDetector.fit except for a fixed number of
    # event draws per epoch. Normalization still sees the full clean training set.
    flow = SweetSpotFlowDetector(seed=seed, device=device, epochs=epochs)
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, p, c = flow._norm(*flow._pack(vs), fit=True)
    n, k, d = x.shape
    xt, pt, ct = (torch.from_numpy(v).to(device) for v in (x, p, c))
    net = _SweetSpotFlowNet(k, d, p.shape[2], c.shape[1], ch=64).to(device)
    flow.net = net
    flow.ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 7)
    beta = torch.distributions.Beta(2.5, 1.0)
    net.train()
    for _ in range(epochs):
        perm = sample_indices(n, budget, gen).to(device)
        for idx in perm.split(256):
            xb = xt[idx]
            t = (0.02 + 0.96 * beta.sample((len(idx), 1))).to(device)
            noise = torch.randn_like(xb)
            z = (1 - t.unsqueeze(-1)) * noise + t.unsqueeze(-1) * xb
            loss = F.mse_loss(net(z, t, ct[idx], pt[idx]), xb - noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for shadow, current in zip(flow.ema.parameters(), net.parameters()):
                    shadow.mul_(0.995).add_(current, alpha=0.005)
        schedule.step()
    return flow


def measure(vs, cal, test, device, seed, epochs, budget):
    flow = fit_flow(vs, seed, device, epochs, budget)
    depth = DepthNLLDetector(
        device=device, epochs=epochs, seed=seed, use_set_loo=True, full_cov=True, df=4.0
    )
    depth.fit(vs)
    pair = Pair(
        flow,
        depth,
        flow.score_views(cal),
        agg_layers(depth.score_layer_nlls(cal), "k2_late"),
    )
    return {k: pair.score(v) for k, v in test.items()}


def controlled(a, c, dest, ids, smoke):
    n, epochs, seeds = (6, 1, [42]) if smoke else (191, 90, [42, 43, 44])
    cp, cp_log = cp_variants(c, dest, n)
    budget = sum(len(x["z_raw"]) for x in cp["cp"])
    held = {s: [c["bank"][s][i] for i in ids] for s in ("clean", "polluted")}
    for seed in seeds:
        other, logs = external(c, a.work, n, seed)
        views = dict(cp, **other)
        order = sorted(range(n), key=lambda i: stable([seed, cp_log[i]["uid"]]))
        m = round(n / 6)
        views["e6_ap"] = other["e6"][:-m] + other["ap"][:m]
        views["e6_cp"] = other["e6"][:-m] + [cp["cp"][i] for i in order[:m]]
        for arm in CP:
            logs[arm] = [
                dict(
                    sid=row["sid"],
                    uid=row["uid"],
                    tokens=row[arm],
                    tools=row["tools"],
                    events=len(v["z_raw"]),
                )
                for v, row in zip(cp[arm], cp_log)
            ]
        logs["e6_ap"] = logs["e6"][:-m] + logs["ap"][:m]
        logs["e6_cp"] = logs["e6"][:-m] + [logs["cp"][i] for i in order[:m]]
        for arm in CELLS:
            vs, log = views[arm], logs[arm]
            if len(vs) != n or len(log) != n:
                raise ValueError("Training size mismatch")
            meta = dict(
                arm=arm,
                seed=seed,
                n=n,
                unique_sources=len({r["sid"] for r in log}),
                tokens=sum(r["tokens"] for r in log),
                events=sum(r["events"] for r in log),
                support_13_or_15=sum(r["tools"] in (13, 15) for r in log),
                tags=dict(Counter(r.get("tag", "cp") for r in log)),
                flow_draws=budget * epochs,
                flow_steps=math.ceil(budget / 256) * epochs,
                depth_steps=math.ceil(n / 32) * epochs,
                epochs=epochs,
            )
            print(
                "matched budget",
                arm,
                seed,
                "n",
                n,
                "steps",
                meta["flow_steps"],
                meta["depth_steps"],
            )
            tag = stable([c["tag"], ids, log, meta])
            data = cached(
                dest / "fits" / f"{arm}-{seed}.json",
                tag,
                lambda: dict(
                    meta=meta,
                    records=log,
                    indices=ids,
                    scores=measure(
                        vs, c["bank"]["cal"], held, a.device, seed, epochs, budget
                    ),
                ),
            )
            yield arm, seed, meta, data["scores"]
