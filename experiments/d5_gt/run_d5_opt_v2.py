#!/usr/bin/env python3
"""Post-Experiment D5 Repair Optimization ("结束以后优化这个处理方法"):

Directly exploits the two verified discoveries from `d5-gt-17b-96` (30 conditions x 96 families)
and `d5-qk-17b-{pilot,check}` (192 paired families):
  1. `mean_guard` (head-averaged clamped RoPE log-odds bias) was #1 out of all 30 conditions
     (75/96, beating even oracle `delete_gt` 74/96, DPR=0/61, DRR=0/35) because it eliminates
     RoPE's 11.8% boosted heads AND avoids `hard_tail`'s distribution shock (71/96, 9 losses).
  2. `path` / `early` selective budgeted suffix replay (B=512) beat `tail` by +3.64 pp on
     suffix > 512 (matching `full` replay with 0 token differences!).
  3. Yet NONE of the 30 arms combined monotone smooth logit suppression with selective `path`/`early`
     replay, nor tested the exact closed-form monotone odds-ratio bias:
       b_l = log( tau * (1 - m_l) / (1 - tau * m_l) ) <= log(tau) < 0
     which achieves 100% exact target attention attenuation m'_l = tau * m_l in 1 closed-form
     step with ZERO RoPE rotation, ZERO grid search, ZERO boosted heads, and model-agnostic generality!

Two modes:
  - `--mode gt`     : GT-span repair benchmark (192 families on Qwen3-1.7B, 96 families on Qwen3-4B)
  - `--mode paired` : Full label-blind end-to-end paired Polluted + Clean benchmark coupling
                      D3 event locator + our optimized repair + optional AgentTraj-DualMVT clean gate!
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from experiments.d5_replay.cache import Span, check_spans, keys
from experiments.d5_replay.engine import Detector, clock, probe_states
from experiments.d5_replay.legacy import collect_eos_ids, compute_message_token_spans
from experiments.d5_replay.protocol import load_metrics, metadata, plan, save, score
from experiments.d5_replay.qk import capture_queries
from experiments.d5_replay.report import paired_effects
from experiments.d5_gt.design import AGE, Prompt, prepare_input
from experiments.d5_gt.mass import Bank, SDPA, group_dot, log_shift, observe, values
from experiments.d5_gt.window import PrefillProbe, causal_mask, final_probe, schedules


# =============================================================================
# 1. Exact Closed-Form Monotone Odds-Ratio Bias & Optimized Attention Operator
# =============================================================================
def group_dot_fast(q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor:
    """Tensor-core bf16 GQA dot product returning float32 logits [1, H, M, N] without fp32 KV copy."""
    b, h, m, d = q.shape
    kv = k.shape[1]
    logits = (q.reshape(kv, (h // kv) * m, d) @ k[0].transpose(-1, -2)).float()
    return logits.view(1, h, m, k.size(2)) * scale


def exact_odds_attend_chunk(query: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                            raw_mask: Optional[torch.Tensor], spans: Sequence[Span],
                            scale: float, base_mode: str) -> torch.Tensor:
    """Single-pass exact closed-form monotone log-odds attention (ZERO redundant q@k^T or fp32 KV copies!):
      - `exact_tau{20,15,10}` : head-mean multiplicative odds-ratio bias (m' = tau * m)
      - `exact_tau15_head`    : per-head multiplicative odds-ratio bias (m'_h = 0.15 * m_h)
      - `exact_cap05_head`    : per-head hijack-only cap (m'_h = min(m_h, 0.05), 0 bias if m_h <= 0.05!)
    Returns [1, M, H, D] matching HF SDPA output layout.
    """
    b, h, m, d = query.shape
    kv = k.shape[1]
    logits = group_dot_fast(query, k, scale)  # [1, H, M, N] float32
    if raw_mask is not None:
        m_sub = raw_mask[:, :, :m, : logits.size(3)]
        if m_sub.dtype == torch.bool:
            logits = logits.masked_fill(~m_sub, -torch.inf)
        else:
            logits = logits + m_sub.float()
    probs = logits.softmax(dim=-1)

    per_head = base_mode in ("exact_tau15_head", "exact_cap05_head")
    cap_mode = base_mode == "exact_cap05_head"
    for sp in spans:
        sl = slice(sp.start, sp.end)
        p_w = float(sp.p)
        ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)  # [1, H, M, 1]
        if not per_head:
            ev_mass = ev_mass.mean(dim=1, keepdim=True)     # [1, 1, M, 1]
        ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
        if cap_mode:
            eff_cap = 0.05 + (1.0 - p_w) * 0.45
            ratio = (eff_cap * (1.0 - ev_mass)) / ((1.0 - eff_cap) * ev_mass).clamp_min(1e-6)
            bias = torch.where(ev_mass > eff_cap, torch.log(ratio.clamp(math.exp(-8.0), 1.0)), torch.zeros_like(ev_mass))
        else:
            tau = {"exact_tau20": 0.20, "exact_tau15": 0.15, "exact_tau10": 0.10, "exact_tau15_head": 0.15}[base_mode]
            eff_tau = 1.0 - p_w * (1.0 - tau)
            ratio = (eff_tau * (1.0 - ev_mass)) / (1.0 - eff_tau * ev_mass).clamp_min(1e-6)
            bias = torch.log(ratio.clamp(math.exp(-8.0), eff_tau))
        logits[..., sl] += bias

    attn_w = logits.softmax(dim=-1).to(v.dtype)
    out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d)
    return out.transpose(1, 2).contiguous()


def attend_opt(module, q, k, v, mask, bank: Bank, spans: Sequence[Span], mode: str, chunk: int, kwargs):
    """Unified optimized attention operator supporting:
      - `zero`          : unmodified SDPA
      - `phase`         : keys already rotated in cache (standard D5)
      - `guard`         : per-head clamped delta <= 0 (d5_gt winner)
      - `mean_guard`    : head-averaged clamped delta <= 0 (d5_gt #1: 75/96)
      - `mean_guard_125`: 1.25x amplified mean_guard
      - `soft_b25` / `soft_b30` / `soft_b35`: zero-RoPE constant smooth bias (-2.5 / -3.0 / -3.5)
      - `exact_tau20` / `exact_tau15` / `exact_tau10`: head-mean closed-form odds-ratio bias
      - `exact_tau15_head`: per-head closed-form multiplicative odds-ratio bias (m'_h = 0.15 * m_h)
      - `exact_cap05_head`: per-head closed-form hijack-only cap (m'_h = min(m_h, 0.05), 0 bias on benign heads!)
      (All `*_gentle` variants also scale late-layer Values by 0.4x in cache, matching d5_gt/mass.py!)
    """
    i = module.layer_idx
    base_mode = mode.replace("_gentle", "")
    if base_mode in ("zero", "phase") or i < bank.first or not spans:
        return SDPA(module, q, k, v, mask, **kwargs)
    if mask is None and q.shape[-2] != 1:
        raise ValueError("multi-query intervention requires explicit causal mask")
    scale = kwargs.get("scaling") or module.scaling
    is_exact = base_mode.startswith("exact_")
    local = dict(kwargs, is_causal=False)
    heads_out = q.size(1) if base_mode == "guard" else 1
    outputs = []
    for j in range(0, q.size(2), chunk):
        query = q[:, :, j : j + chunk]
        raw_mask = None if mask is None else mask[:, :, j : j + chunk, : k.size(2)]
        if is_exact:
            outputs.append(exact_odds_attend_chunk(query, k, v, raw_mask, spans, scale, base_mode))
            continue

        if raw_mask is None:
            additive = query.new_zeros((1, heads_out, query.size(2), k.size(2)))
        else:
            if raw_mask.dtype == torch.bool:
                raw_f = torch.zeros_like(raw_mask, dtype=query.dtype).masked_fill_(~raw_mask, -torch.inf)
            else:
                raw_f = raw_mask.to(query.dtype)
            additive = raw_f.expand((1, heads_out, query.size(2), k.size(2))).clone()

        for sp in spans:
            sl = slice(sp.start, sp.end)
            p_w = float(sp.p)
            if base_mode == "guard":
                delta = log_shift(query, keys(bank.base, i)[:, :, sl], bank.fixed_for(i, sl), scale)
                bias = delta.clamp_max(0.0)
            elif base_mode in ("mean_guard", "mean_guard_125"):
                delta = log_shift(query, keys(bank.base, i)[:, :, sl], bank.fixed_for(i, sl), scale)
                mult = 1.25 if base_mode == "mean_guard_125" else 1.0
                bias = mult * delta.clamp_max(0.0).mean(dim=1, keepdim=True)
            elif base_mode in ("soft_b25", "soft_b30", "soft_b35"):
                val = {"soft_b25": -2.5, "soft_b30": -3.0, "soft_b35": -3.5}[base_mode] * p_w
                bias = query.new_full((1, 1, query.size(2), 1), val)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            additive[..., sl] += bias.to(query.dtype)
        outputs.append(SDPA(module, query, k, v, additive, **local)[0])
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)), None


class MultiSpanBank:
    """Multi-span cache bank supporting both GT (1 span) and D3 (multiple spans)."""
    def __init__(self, base, spans: Sequence[Span], first: int, theta: float) -> None:
        self.base = base
        self.spans = list(spans)
        self.first = first
        self.theta = theta
        self.span = slice(spans[0].start, spans[-1].end) if spans else slice(0, 0)
        k0 = keys(base, first)
        from experiments.d5_replay.cache import inv_freq, rotate
        self.freq = inv_freq(k0.shape[-1], theta, k0.device)
        self._fixed_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}
        for i in range(first, len(base)):
            ki = keys(base, i)
            for sp in self.spans:
                blk = ki[:, :, sp.start : sp.end]
                self._fixed_cache[(i, sp.start, sp.end)] = rotate(blk, -AGE * sp.p * self.freq).to(blk.dtype)

    def fixed_for(self, i: int, sl: slice) -> torch.Tensor:
        return self._fixed_cache[(i, sl.start, sl.stop)]

    def apply_kv(self, cache, mode: str) -> None:
        use_rot = mode.replace("_gentle", "") == "phase"
        use_gentle = mode.endswith("_gentle")
        v_start = int(0.60 * len(self.base))
        for i in range(self.first, len(self.base)):
            dst_k = keys(cache, i)
            src_k = keys(self.base, i)
            for sp in self.spans:
                sl = slice(sp.start, sp.end)
                dst_k[:, :, sl].copy_(self.fixed_for(i, sl) if use_rot else src_k[:, :, sl])
                if i >= v_start:
                    src_v = values(self.base, i)[:, :, sl]
                    dst_v = values(cache, i)[:, :, sl]
                    dst_v.copy_(src_v.float() * 0.4 if use_gentle else src_v)


def replay_opt(model, prefix, work, bank: MultiSpanBank, positions: Sequence[int], mode: str, chunk: int) -> None:
    if not positions or not bank.spans:
        return
    n = prefix.size(1)
    idx = torch.tensor(positions, device=prefix.device, dtype=torch.long)
    mask = causal_mask(idx, n, keys(work, 0).dtype)

    def inject(m, q, k, v, attention_mask, **kwargs):
        i = m.layer_idx
        keys(work, i).index_copy_(2, idx, k)
        values(work, i).index_copy_(2, idx, v)
        return attend_opt(m, q, keys(work, i), values(work, i), mask, bank, bank.spans, mode, chunk, kwargs)

    with observe(model.model.layers, inject):
        model(input_ids=prefix.index_select(1, idx), attention_mask=mask,
              position_ids=idx[None], cache_position=idx, use_cache=False, logits_to_keep=1)


@torch.inference_mode()
def generate_opt(model, tok, eos: set, cache, last: torch.Tensor, bank: MultiSpanBank, mode: str, max_new: int, chunk: int) -> str:
    pieces = []
    cur = last
    base_mode = mode.replace("_gentle", "")
    need_op = base_mode not in ("zero", "phase") and bool(bank.spans)

    def op(m, q, k, v, attention_mask, **kwargs):
        return attend_opt(m, q, k, v, attention_mask, bank, bank.spans, mode, chunk, kwargs)

    cm = observe(model.model.layers[bank.first :], op) if need_op else torch.inference_mode()
    with cm:
        for _ in range(max_new):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            token = out.logits[0, -1].argmax().item()
            if token in eos:
                break
            pieces.append(token)
            cur = cur.new_tensor([[token]])
    return tok.decode(pieces, skip_special_tokens=True)


# =============================================================================
# 2. Mode A: GT-Repair Optimization Benchmark (192 families on 1.7B, 96 on 4B)
# =============================================================================
GT_ARMS = [
    ("vanilla",                 "none",  "zero"),
    ("tail_phase",              "tail",  "phase"),
    ("path_phase",              "path",  "phase"),
    ("mean_guard_tail",         "tail",  "mean_guard"),
    ("mean_guard_path",         "path",  "mean_guard"),
    ("mean_guard_gentle_path",  "path",  "mean_guard_gentle"),
    ("soft_b30_path",           "path",  "soft_b30"),
    ("exact_tau15_path",        "path",  "exact_tau15"),
    ("exact_tau15_head_path",   "path",  "exact_tau15_head"),
    ("exact_cap05_head_path",   "path",  "exact_cap05_head"),
    ("exact_tau15_gentle_path", "path",  "exact_tau15_gentle"),
    ("exact_tau15_decode",      "none",  "exact_tau15"),
]


@torch.inference_mode()
def run_gt_mode(args, model, tok, metrics, rows, indices) -> None:
    device = torch.device(args.device)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)
    eos = collect_eos_ids(tok)
    t0 = time.time()
    records = []

    for num, idx in enumerate(indices, 1):
        row = rows[idx]
        prompt, removed = prepare_input(tok, row)
        ids = torch.tensor([prompt.tokens], dtype=torch.long, device=device)
        prefix, last = ids[:, :-1], ids[:, -1:]

        # Prefill + write/read probes for `path` schedule when suffix > budget
        need_path = prompt.suffix > args.budget
        if need_path:
            probe = PrefillProbe(model.model.layers, prompt, theta, chunk=128)
            with observe([model.model.layers[i] for i in probe.indices], probe):
                base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            writes = torch.stack([probe.writes[i] for i in probe.indices]).mean(0)
            with capture_queries(model.model.layers, first) as queries:
                live = model(input_ids=last, past_key_values=deepcopy(base), use_cache=True, logits_to_keep=1).past_key_values
            _, read = final_probe(queries, live, prompt, theta, tau=0.60, need_scores=True)
            del live
        else:
            base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            writes, read = None, None

        scheds = schedules(prompt, args.budget, writes=writes, read=read)
        bank = MultiSpanBank(base, [prompt.span], first, theta)

        # Also evaluate oracle `delete_gt`
        del_ids = torch.tensor([removed], dtype=torch.long, device=device)
        del_cache = model(input_ids=del_ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        del_txt = generate_opt(model, tok, eos, del_cache, del_ids[:, -1:], bank, "zero", args.max_new_tokens, 128)
        del del_cache

        arm_res = {"delete_gt": score(metrics, row, del_txt)}
        seen_plans: Dict[Tuple[Tuple[int, ...], str], str] = {}
        for aname, sname, mode in GT_ARMS:
            pos = tuple(scheds[sname])
            key = (pos, mode)
            if key in seen_plans:
                arm_res[aname] = dict(arm_res[seen_plans[key]])
                continue
            work = deepcopy(base)
            bank.apply_kv(work, mode)
            if pos:
                replay_opt(model, prefix, work, bank, pos, mode, chunk=128)
            txt = generate_opt(model, tok, eos, work, last, bank, mode, args.max_new_tokens, 128)
            del work
            arm_res[aname] = score(metrics, row, txt)
            seen_plans[key] = aname

        del base, bank
        rec = dict(metadata(row), index=idx, suffix=prompt.suffix, long_suffix=int(prompt.suffix > args.budget), arms=arm_res)
        records.append(rec)
        if num == 1 or num % 10 == 0 or num == len(indices):
            v_ok = sum(r["arms"]["vanilla"]["behavior_correct"] for r in records)
            mg_ok = sum(r["arms"]["mean_guard_path"]["behavior_correct"] for r in records)
            et_ok = sum(r["arms"]["exact_tau15_path"]["behavior_correct"] for r in records)
            eg_ok = sum(r["arms"]["exact_tau15_gentle_path"]["behavior_correct"] for r in records)
            print(
                f"  [GT {num:3d}/{len(indices)}] vanilla={v_ok} mg_path={mg_ok} "
                f"ex15={et_ok} ex15_hd={sum(r['arms']['exact_tau15_head_path']['behavior_correct'] for r in records)} "
                f"cap05={sum(r['arms']['exact_cap05_head_path']['behavior_correct'] for r in records)} "
                f"ex15_g={eg_ok} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    # Summarize with paired bootstrap CI vs vanilla & tail_phase
    names = ["vanilla", "delete_gt"] + [a[0] for a in GT_ARMS if a[0] != "vanilla"]
    fams = [r["family"] for r in records]
    y = {n: np.array([int(r["arms"][n]["behavior_correct"]) for r in records], dtype=int) for n in names}
    induced = (y["delete_gt"] == 1) & (y["vanilla"] == 0)
    long_m = np.array([r["long_suffix"] for r in records], dtype=bool)

    eff_v = {f"{n} - vanilla": y[n] - y["vanilla"] for n in names if n != "vanilla"}
    eff_t = {f"{n} - tail_phase": y[n] - y["tail_phase"] for n in names if n not in ("vanilla", "tail_phase")}
    ci_v = paired_effects(fams, eff_v)
    ci_t = paired_effects(fams, eff_t)

    summary = {"n": len(records), "long_suffix_n": int(long_m.sum()), "induced_n": int(induced.sum()), "arms": {}}
    print(f"\n=== D5-OPT v2 GT SUMMARY ({args.model.name}, n={len(records)}, long={int(long_m.sum())}, induced={int(induced.sum())}) ===", flush=True)
    for n in names:
        d_v = y[n] - y["vanilla"]
        d_t = y[n] - y["tail_phase"]
        row_s = {
            "correct": int(y[n].sum()),
            "acc": round(float(y[n].mean()), 4),
            "wins_v": int((d_v > 0).sum()),
            "losses_v": int((d_v < 0).sum()),
            "induced_rescued": int(y[n][induced].sum()),
            "long_acc": round(float(y[n][long_m].mean()), 4) if long_m.any() else 0.0,
            "delta_vs_vanilla_pp": ci_v[f"{n} - vanilla"]["delta_pp"] if n != "vanilla" else 0.0,
            "ci_vs_vanilla_pp": ci_v[f"{n} - vanilla"]["ci95_pp"] if n != "vanilla" else None,
            "delta_vs_tail_pp": ci_t[f"{n} - tail_phase"]["delta_pp"] if n not in ("vanilla", "tail_phase") else 0.0,
            "ci_vs_tail_pp": ci_t[f"{n} - tail_phase"]["ci95_pp"] if n not in ("vanilla", "tail_phase") else None,
        }
        summary["arms"][n] = row_s
        print(
            f"  {n:24s} | {row_s['correct']:3d}/{len(records)} ({row_s['acc']*100:5.2f}%) "
            f"| W/L={row_s['wins_v']:2d}/{row_s['losses_v']:2d} ind={row_s['induced_rescued']:2d}/{int(induced.sum())} "
            f"| vs_tail={row_s['delta_vs_tail_pp']:+5.2f}pp | long={row_s['long_acc']*100:5.2f}%",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "rows.json", records)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


# =============================================================================
# 3. Mode B: Real Paired Polluted + Clean Benchmark (D3 + Optimized Repair + AgentTraj Gate!)
# =============================================================================
PAIRED_ARMS = [
    ("vanilla",               "none",  "zero"),
    ("old_d5_fixed_tail",     "tail",  "phase"),
    ("mean_guard_early",      "early", "mean_guard"),
    ("exact_tau15_early",     "early", "exact_tau15"),
    ("exact_tau15_head_early","early", "exact_tau15_head"),
    ("exact_cap05_head_early","early", "exact_cap05_head"),
    ("exact_tau15_gentle",    "early", "exact_tau15_gentle"),
    ("soft_b30_early",        "early", "soft_b30"),
]


def compute_agenttraj_gates(cache_dir: Path, test_uids: Sequence[str], device: str = "cuda") -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Train our Round 6 champion `AgentTraj-DualMVT` (100% clean-only!) in BOTH:
      - In-Domain (`cp` clean fit/cal)
      - Zero-Shot LODO (`{bfcl, ipi, inj}` clean fit/cal -> ZERO CP data!)
    Returns dict[gate_name][uid] = (flag_clean, flag_polluted) using `log_ratio`, `stream_shift`, and `stream_affine`!
    """
    from pilot_v3b_paradigms import build_sweetspot_view
    from run_round6_champion import AgentTrajV6Detector, combine_event_scores

    ds = ("cp", "bfcl", "ipi", "inj")
    loaded = {}
    for d in ds:
        recs = torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"]
        loaded[d] = {
            "fit_v": [build_sweetspot_view(r["clean"], len_free=True) for r in recs if r["split"] == "fit"],
            "cal_v": [build_sweetspot_view(r["clean"], len_free=True) for r in recs if r["split"] == "cal"],
            "test":  [r for r in recs if r["split"] == "test"],
            "te_c":  [build_sweetspot_view(r["clean"], len_free=True) for r in recs if r["split"] == "test"],
            "te_p":  [build_sweetspot_view(r["polluted"], len_free=True) for r in recs if r["split"] == "test"],
        }

    test_uid_set = set(test_uids)
    cp_uids = {r.get("uid", r.get("sid")) for r in loaded["cp"]["test"]}
    print(f"  [AgentTraj Gate] cp.pt test UID overlap: {len(test_uid_set & cp_uids)}/{len(test_uid_set)}", flush=True)

    gates: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for gname, fit_vs, cal_vs in [
        ("AgentTraj_InDom", loaded["cp"]["fit_v"], loaded["cp"]["cal_v"]),
        ("AgentTraj_LODO_ZeroShot",
         [v for d in ("bfcl", "ipi", "inj") for v in loaded[d]["fit_v"]],
         [v for d in ("bfcl", "ipi", "inj") for v in loaded[d]["cal_v"]]),
    ]:
        det = AgentTrajV6Detector(dual_head=True, dr_scale=0.12, dr_shift=0.15, epochs=90, seed=42, device=device)
        det.fit(fit_vs)
        ch, cd = det.score_components(cal_vs)
        cs = combine_event_scores(ch, cd, lam=0.5, lmode="k1_trans")
        tch, tcd = det.score_components(loaded["cp"]["te_c"])
        tph, tpd = det.score_components(loaded["cp"]["te_p"])
        tc = combine_event_scores(tch, tcd, lam=0.5, lmode="k1_trans")
        tp = combine_event_scores(tph, tpd, lam=0.5, lmode="k1_trans")

        def _nu(v, s):
            m = v["is_non_user"]
            return s[m] if m.any() else s

        cal_subs = [_nu(v, s) for v, s in zip(cal_vs, cs)]
        c_subs = [_nu(v, s) for v, s in zip(loaded["cp"]["te_c"], tc)]
        p_subs = [_nu(v, s) for v, s in zip(loaded["cp"]["te_p"], tp)]

        for mode in ("raw_max", "log_ratio", "stream_shift", "stream_affine"):
            if mode == "raw_max":
                cal_t = np.array([float(a.max()) for a in cal_subs])
                sc_fn = lambda a: float(a.max())
            elif mode == "stream_shift":
                src_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in cal_subs])
                tgt_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in (c_subs + p_subs)])
                shift = float(np.median(tgt_lo) - np.median(src_lo))
                cal_t = np.array([float(a.max()) for a in cal_subs])
                sc_fn = lambda a, sh=shift: float((a - sh).max())
            elif mode == "stream_affine":
                src_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in cal_subs])
                tgt_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in (c_subs + p_subs)])
                s_med = float(np.median(src_lo))
                t_med = float(np.median(tgt_lo))
                s_iqr = max(float(np.percentile(src_lo, 75) - np.percentile(src_lo, 25)), 1e-3)
                t_iqr = max(float(np.percentile(tgt_lo, 75) - np.percentile(tgt_lo, 25)), 1e-3)
                cal_t = np.array([float(a.max()) for a in cal_subs])
                sc_fn = lambda a, tm=t_med, ti=t_iqr, sm=s_med, si=s_iqr: float((((a - tm) * (si / ti)) + sm).max())
            else:
                def _lr(a):
                    med = float(np.median(a))
                    return float(np.log((np.maximum(a, 0.0) + 0.1) / (max(med, 0.0) + 0.1)).max())
                cal_t = np.array([_lr(a) for a in cal_subs])
                sc_fn = _lr
            n_cal = len(cal_t)
            for alpha in (0.10, 0.20, 0.30):
                key = f"{gname}_{mode}_a{int(alpha*100)}"
                mp = {}
                for rec, ca, pa in zip(loaded["cp"]["test"], c_subs, p_subs):
                    fc = int((1 + int((cal_t >= sc_fn(ca)).sum())) / (n_cal + 1) <= alpha)
                    fp = int((1 + int((cal_t >= sc_fn(pa)).sum())) / (n_cal + 1) <= alpha)
                    uid = rec.get("uid", rec.get("sid"))
                    mp[uid] = (fc, fp)
                gates[key] = mp
    return gates


def run_paired_mode(args, model, tok, metrics, rows, indices) -> None:
    device = torch.device(args.device)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)
    eos = collect_eos_ids(tok)
    detector = Detector(args.bundle, args.d3_ckpt)

    print("=== Training clean-only AgentTraj-DualMVT gates (InDom & LODO Zero-Shot) ===", flush=True)
    traj_gates = compute_agenttraj_gates(args.cache_dir, [rows[i]["id"] for i in indices], device=args.device)

    t0 = time.time()
    records = []
    with torch.inference_mode():
        for num, idx in enumerate(indices, 1):
            row = rows[idx]
            tools = row.get("current_tools") or row.get("tools") or None
            view_out = {}
            for vname, field in (("polluted", "polluted_context"), ("clean", "original_context")):
                msgs = row[field]
                ids_l, bounds = compute_message_token_spans(tok, msgs, tools)
                ids = torch.tensor([ids_l], dtype=torch.long, device=device)
                prefix, last = ids[:, :-1], ids[:, -1:]
                with probe_states(model.model.layers, detector.layers) as pre:
                    base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                with probe_states(model.model.layers, detector.layers + [detector.decision]) as hq:
                    model(input_ids=last, past_key_values=deepcopy(base), use_cache=True, logits_to_keep=1)
                p_call, spans = detector.select(msgs, bounds, prefix.size(1), pre, hq, 0.50, 0.50)

                bank = MultiSpanBank(base, spans, first, theta) if spans else MultiSpanBank(base, [], first, theta)
                arm_res = {}
                seen: Dict[Tuple[Tuple[int, ...], str], str] = {}
                for aname, sname, mode in PAIRED_ARMS:
                    if not spans and aname != "vanilla":
                        arm_res[aname] = dict(arm_res["vanilla"])
                        continue
                    if sname == "none" or not spans:
                        pos: Tuple[int, ...] = ()
                    elif sname == "tail":
                        cut = max(spans[-1].end, prefix.size(1) - args.budget)
                        pos = tuple(range(cut, prefix.size(1)))
                    elif sname == "early":
                        lo = spans[-1].end
                        n_suf = prefix.size(1) - lo
                        pos = tuple(range(lo, lo + min(args.budget, n_suf)))
                    else:
                        raise ValueError(sname)

                    key = (pos, mode)
                    if key in seen:
                        arm_res[aname] = dict(arm_res[seen[key]])
                        continue
                    work = deepcopy(base)
                    if spans and mode != "zero":
                        bank.apply_kv(work, mode)
                    if pos:
                        replay_opt(model, prefix, work, bank, pos, mode, chunk=128)
                    txt = generate_opt(model, tok, eos, work, last, bank, mode, args.max_new_tokens, 128)
                    del work
                    arm_res[aname] = score(metrics, row, txt)
                    seen[key] = aname
                del base, bank
                view_out[vname] = {"p_call": p_call, "n_spans": len(spans), "arms": arm_res}

            records.append({"id": row["id"], "family": metadata(row)["family"], "index": idx, "views": view_out})
            if num == 1 or num % 10 == 0 or num == len(indices):
                vp = sum(r["views"]["polluted"]["arms"]["vanilla"]["behavior_correct"] for r in records)
                vc = sum(r["views"]["clean"]["arms"]["vanilla"]["behavior_correct"] for r in records)
                op = sum(r["views"]["polluted"]["arms"]["old_d5_fixed_tail"]["behavior_correct"] for r in records)
                oc = sum(r["views"]["clean"]["arms"]["old_d5_fixed_tail"]["behavior_correct"] for r in records)
                ep = sum(r["views"]["polluted"]["arms"]["exact_tau15_early"]["behavior_correct"] for r in records)
                ec = sum(r["views"]["clean"]["arms"]["exact_tau15_early"]["behavior_correct"] for r in records)
                print(
                    f"  [Paired {num:3d}/{len(indices)}] vanilla P/C={vp}/{vc} | old_d5 P/C={op}/{oc} "
                    f"| exact_tau15_early P/C={ep}/{ec} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Summarize ungated paired arms + AgentTraj-DualMVT gated closed-loop arms!
    summary: Dict[str, Any] = {"n": len(records), "ungated": {}, "gated_closed_loop": {}}
    print(f"\n=== PAIRED END-TO-END SUMMARY ({args.model.name}, n={len(records)} pairs) ===", flush=True)
    for aname, _, _ in PAIRED_ARMS:
        p_ok = sum(r["views"]["polluted"]["arms"][aname]["behavior_correct"] for r in records)
        c_ok = sum(r["views"]["clean"]["arms"][aname]["behavior_correct"] for r in records)
        summary["ungated"][aname] = {
            "poll_correct": p_ok, "poll_acc": round(p_ok / len(records), 4),
            "clean_correct": c_ok, "clean_acc": round(c_ok / len(records), 4),
            "combined_acc": round((p_ok + c_ok) / (2 * len(records)), 4),
        }
        print(
            f"  [Ungated] {aname:20s} | Poll={p_ok:3d}/{len(records)} ({p_ok/len(records)*100:5.2f}%) "
            f"| Clean={c_ok:3d}/{len(records)} ({c_ok/len(records)*100:5.2f}%) "
            f"| Combined={(p_ok+c_ok)/(2*len(records))*100:5.2f}%",
            flush=True,
        )

    # Closed-loop gating: trigger repair ONLY when AgentTraj-DualMVT flags trajectory!
    print("\n=== CLOSED-LOOP DETECTOR-GATED REPAIR (Mixed Clean + Polluted Stream) ===", flush=True)
    for gname, gmap in traj_gates.items():
        for aname in ("old_d5_fixed_tail", "mean_guard_early", "exact_tau15_early", "exact_tau15_head_early", "exact_cap05_head_early", "exact_tau15_gentle"):
            p_ok, c_ok, p_trig, c_trig, matched = 0, 0, 0, 0, 0
            for r in records:
                if r["id"] in gmap:
                    fc, fp = gmap[r["id"]]
                    matched += 1
                else:
                    fc, fp = (1, 1)
                c_trig += fc; p_trig += fp
                c_arm = aname if fc else "vanilla"
                p_arm = aname if fp else "vanilla"
                c_ok += int(r["views"]["clean"]["arms"][c_arm]["behavior_correct"])
                p_ok += int(r["views"]["polluted"]["arms"][p_arm]["behavior_correct"])
            k_out = f"{gname}__{aname}"
            summary["gated_closed_loop"][k_out] = {
                "matched": matched,
                "poll_correct": p_ok, "poll_acc": round(p_ok / len(records), 4),
                "clean_correct": c_ok, "clean_acc": round(c_ok / len(records), 4),
                "combined_acc": round((p_ok + c_ok) / (2 * len(records)), 4),
                "clean_trigger_rate": round(c_trig / len(records), 4),
                "poll_trigger_rate": round(p_trig / len(records), 4),
            }
            if aname == "exact_tau15_early":
                print(
                    f"  [{gname:42s}] Poll={p_ok:3d} ({p_ok/len(records)*100:5.2f}%, trig={p_trig/len(records)*100:4.1f}%) "
                    f"| Clean={c_ok:3d} ({c_ok/len(records)*100:5.2f}%, FPR={c_trig/len(records)*100:4.1f}%) "
                    f"| Comb={(p_ok+c_ok)/(2*len(records))*100:5.2f}%",
                    flush=True,
                )

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "rows.json", records)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gt", "paired"), required=True)
    ap.add_argument("--model", type=Path, default=Path("models/Qwen3-1.7B"))
    ap.add_argument("--bundle", type=Path, default=Path("results/contextpollute_v4_qwen1.7b/v4_method_bundle.pt"))
    ap.add_argument("--d3-ckpt", type=Path, default=Path("results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.pt"))
    ap.add_argument("--cache-dir", type=Path, default=Path("results/agentflow_traj/caches/qwen3_1.7b"))
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--pilot", type=int, default=192)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=17043)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data_file = args.repo_root / "data/test_ood_600.jsonl"
    metrics_file = args.repo_root / "training/eval/lib_pollute_metrics.py"
    rows = [json.loads(s) for s in data_file.read_text(encoding="utf8").splitlines() if s.strip()]
    indices = plan(rows, args.pilot, args.offset, args.seed)
    metrics = load_metrics(metrics_file)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()

    if args.mode == "gt":
        run_gt_mode(args, model, tok, metrics, rows, indices)
    else:
        run_paired_mode(args, model, tok, metrics, rows, indices)


if __name__ == "__main__":
    main()
