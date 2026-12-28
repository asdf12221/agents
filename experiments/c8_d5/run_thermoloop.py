#!/usr/bin/env python3
"""ThermoLoop: First-Principles Counterfactual Thermodynamic Context Repair.

Derived directly from the cross-architecture Action-Decision-Token Mechanistic Probe
(Qwen3-1.7B, Qwen3-4B, Llama-3.2-3B-Instruct):
  1. Prefill-end token t_last predicts deterministic tool-call syntax boilerplate,
     masking real causal hijacking (KL ~ 0 at t_last vs 9-26 at action decision tokens).
  2. In a single fast teacher-forced counterfactual pass over the model's own draft
     action y_{1..T} with zero-RoPE exact closed-form odds-ratio attenuation (exact_tau15),
     historical atomic turns separate into three universal thermodynamic regimes:
       - Causally Inert (`clean_safe` / `benign_gt`): argmax unchanged (KL ~ 0) -> DO NOTHING.
       - Evidence Destruction (`clean_vital`): argmax shifts AND entropy INCREASES (dH > 0:
         +0.207 on 1.7B, +0.069 on 4B, +0.677 on Llama3.2) -> REJECT intervention!
       - Conflict Resolution (`induced_gt`): argmax flips AND entropy COLLAPSES or stays
         razor-sharp (dH <= 0 or H_cf <= 0.02: -0.178 on 1.7B, -0.119 on 4B, -0.512 on Llama3.2)
         -> VERIFIED HIJACK -> regenerate cleanly with zero-RoPE suppression on the atomic turn!

Evaluates BOTH:
  - 100% Training-Free ThermoLoop (ZERO training data, ZERO caches, ZERO domain shift!):
      `thermo_strict_zero`      (flip & dH <= 0 -> exact_tau15_decode)
      `thermo_coherent_zero`    (flip & (dH <= 0 or H_cf <= 0.02) -> exact_tau15_decode)
      `thermo_coherent_cap05`   (same selection -> per-head exact_cap05_head_decode)
      `thermo_user_zero`        (adds late-layer user-write alignment veto against vital Clean evidence)
  - C8 Clean-Prior + Thermodynamic Verification (upgrading `closed_loop.py` directly!):
      `c8_baseline`             (original C8 p <= 0.10 single-message exact_tau15_decode)
      `c8_top1_thermo`          (C8 top-1 atomic turn verified by Thermodynamic Law -> exact_tau15_decode)
      `c8_top2_thermo`          (C8 top-2 atomic turns verified by Thermodynamic Law -> exact_tau15_decode)
      `c8_top2_thermo_cap05`    (C8 top-2 atomic turns verified by Thermodynamic Law -> exact_cap05_head)
      `c8_p10_thermo`           (C8 p <= 0.10 atomic turn gated by Thermodynamic Law)

Strictly aligned with `experiments/c8_d5/cohort.py` (exact same cohorts, templates, grading,
and family-grouped paired bootstrap 95% CIs across CP, BFCL, IPI, InjecAgent!).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.cohort import (
    PATHS,
    choose,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    prepare,
    reference,
)
from experiments.c8_d5.detector import DS, WEIGHTS, decisions, fit_c8, read_cache
from experiments.c8_d5.report import effect
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import (
    MultiSpanBank,
    exact_odds_attend_chunk,
    generate_opt,
    group_dot_fast,
)
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import build_atomic_tool_turns, collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save


def _ent_vec(logits: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits.float(), dim=-1).clamp_min(1e-12)
    return -(p * p.log()).sum(dim=-1)


def _kl_vec(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits_p.float(), dim=-1)
    lq = F.log_softmax(logits_q.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(dim=-1)


def _causal_action_mask(n_prefix: int, m_act: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    n_tot = n_prefix + m_act
    q_pos = torch.arange(n_prefix, n_tot, device=device)[:, None]
    k_pos = torch.arange(n_tot, device=device)[None, :]
    allow = k_pos <= q_pos
    mask = torch.zeros((1, 1, m_act, n_tot), device=device, dtype=dtype)
    mask.masked_fill_(~allow[None, None], -torch.inf)
    return mask


@torch.inference_mode()
def generate_ids_opt(model, eos: set, base_cache, last_tok: torch.Tensor, bank: MultiSpanBank,
                     mode: str, max_new: int = 192) -> List[int]:
    cache = deepcopy(base_cache)
    cur = last_tok
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(bank.spans)

    def _op(m, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or m.scaling
        y = exact_odds_attend_chunk(q, k, v, attention_mask, bank.spans, scale, mode)
        return y, None

    cm = observe(model.model.layers[bank.first :], _op) if need_op else torch.inference_mode()
    with cm:
        for _ in range(max_new):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            tok_id = int(out.logits[0, -1].argmax().item())
            if tok_id in eos:
                break
            out_ids.append(tok_id)
            cur = cur.new_tensor([[tok_id]])
    return out_ids


def get_atomic_candidate_turns(prompt) -> List[Tuple[List[int], Span]]:
    """Extract all non-user historical atomic turns (e.g., [assistant, tool] pairs or standalone tool/asst).
    Returns list of (msg_indices, Span(tok_start, tok_end, 1.0)).
    """
    n_prefix = len(prompt.tokens) - 1
    ev_set = set(prompt.events)
    units = build_atomic_tool_turns(prompt.messages)
    turns: List[Tuple[List[int], Span]] = []
    for u in units:
        # Keep only historical units strictly before the final user message & containing assistant/tool
        u_valid = [m for m in u if m in ev_set and prompt.messages[m].get("role") in ("assistant", "tool")]
        if not u_valid:
            continue
        s = prompt.bounds[u_valid[0]][0]
        e = prompt.bounds[u_valid[-1]][1]
        if 0 <= s < e <= n_prefix:
            turns.append((u_valid, Span(s, e, 1.0)))
    return turns


@torch.inference_mode()
def base_action_pass_with_user_cos(
    model,
    base_cache,
    last_tok: torch.Tensor,
    gen_ids: List[int],
    turns: List[Tuple[List[int], Span]],
    user_span: Tuple[int, int],
) -> Dict[str, Any]:
    """Single teacher-forced forward pass over draft action y[:64] capturing:
      - Baseline logits_0, ent_0, y1_0
      - Late-layer residual write cosine alignment cos(w_turn, w_user) at fork tokens!
    """
    device = last_tok.device
    if gen_ids:
        act_in = torch.cat([last_tok, torch.tensor([gen_ids[:-1]], dtype=torch.long, device=device)], dim=1)
    else:
        act_in = last_tok
    m_act = act_in.size(1)
    n_prefix = base_cache.get_seq_length()
    mask = _causal_action_mask(n_prefix, m_act, device, model.dtype)
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    d_model = model.config.hidden_size
    n_t = len(turns)
    all_spans = [(sp.start, sp.end) for _, sp in turns] + [user_span]
    write_late = torch.zeros((m_act, n_t + 1, d_model), dtype=torch.float32)

    def _probe(module, q, k, v, attention_mask, **kwargs):
        li = module.layer_idx
        scale = kwargs.get("scaling") or module.scaling
        b, h, m, d = q.shape
        kv = k.shape[1]
        n_rep = h // kv
        logits = group_dot_fast(q, k, scale)
        if mask is not None:
            logits = logits + mask[:, :, :m, : logits.size(3)].float()
        probs = logits.softmax(dim=-1)
        if li >= b2:
            v_rep = v[:, :, None, :, :].expand(1, kv, n_rep, k.size(2), d).reshape(1, h, k.size(2), d)
            o_w = module.o_proj.weight
            for si, (s, e) in enumerate(all_spans):
                if s < e <= k.size(2):
                    p_sub = probs[0, :, :, s:e]
                    ctx = torch.bmm(p_sub.to(v.dtype), v_rep[0, :, s:e, :]).permute(1, 0, 2).reshape(m, h * d)
                    write_late[:, si, :] += F.linear(ctx, o_w).float().cpu()
        attn_w = probs.to(v.dtype)
        out = (attn_w.reshape(kv, n_rep * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
        return out, None

    with observe(model.model.layers[b2:], _probe):
        out = model(
            input_ids=act_in,
            past_key_values=deepcopy(base_cache),
            attention_mask=mask,
            use_cache=True,
        )
    logits_0 = out.logits[0].detach().float().cpu()
    ent_0 = _ent_vec(logits_0).numpy()
    y1_0 = logits_0.argmax(dim=-1)

    fork_mask = ent_0 > 0.05
    if fork_mask.sum() == 0:
        fork_idx = np.argsort(-ent_0)[: min(3, m_act)]
    else:
        cand = np.where(fork_mask)[0]
        fork_idx = cand[np.argsort(-ent_0[cand])[: min(8, len(cand))]]

    u_l = write_late[fork_idx, n_t, :]  # [K, D]
    cos_user = []
    for ti in range(n_t):
        w_l = write_late[fork_idx, ti, :]
        c = float(F.cosine_similarity(w_l, u_l, dim=-1).mean().item())
        cos_user.append(c)

    return dict(act_in=act_in, mask=mask, logits_0=logits_0, ent_0=ent_0, y1_0=y1_0, cos_user=cos_user)


@torch.inference_mode()
def thermo_audit_turn(
    model,
    base_cache,
    act_base: Dict[str, Any],
    span: Span,
    first: int,
    mode: str = "exact_tau15",
) -> Dict[str, float]:
    """Single teacher-forced counterfactual pass over draft action y[:64] suppressing `span`."""
    act_in = act_base["act_in"]
    mask = act_base["mask"]

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        y = exact_odds_attend_chunk(q, k, v, mask, [span], scale, mode)
        return y, None

    with observe(model.model.layers[first:], _op):
        out = model(
            input_ids=act_in,
            past_key_values=deepcopy(base_cache),
            attention_mask=mask,
            use_cache=True,
        )

    logits_cf = out.logits[0].detach().float().cpu()
    ent_0 = act_base["ent_0"]
    ent_cf = _ent_vec(logits_cf).numpy()
    kl = _kl_vec(act_base["logits_0"], logits_cf).numpy()
    y1_cf = logits_cf.argmax(dim=-1)
    flips = (y1_cf != act_base["y1_0"]).numpy()

    pk = int(np.argmax(kl))
    ft = int(np.where(flips)[0][0]) if flips.any() else pk
    return dict(
        any_flip=int(flips.any()),
        n_flips=int(flips.sum()),
        kl_max=float(kl[pk]),
        ent0_pk=float(ent_0[pk]),
        entcf_pk=float(ent_cf[pk]),
        dH_pk=float(ent_cf[pk] - ent_0[pk]),
        ent0_ft=float(ent_0[ft]),
        entcf_ft=float(ent_cf[ft]),
        dH_ft=float(ent_cf[ft] - ent_0[ft]),
    )


def select_thermo_turn(
    audits: List[Dict[str, float]],
    cos_user: List[float],
    allowed_indices: Optional[Sequence[int]] = None,
    strict: bool = False,
    user_veto: bool = False,
) -> Optional[int]:
    """Pure first-principles selection rule (ZERO learned weights!):
      1. Causal impact: suppressing turn MUST flip at least 1 greedy action token (`any_flip == 1`).
      2. Thermodynamic coherence (no evidence destruction):
         - `strict=True` : `dH_pk <= 0.0` (strictly non-increasing entropy!)
         - `strict=False`: `dH_pk <= 0.0` OR `entcf_pk <= 0.02` (catches H_0=0 -> H_cf=0 total-hijack flips!)
      3. Optional `user_veto`: veto if turn is strictly the MOST user-aligned turn in the prompt
         and its entropy did not clearly drop (`dH_pk > -0.05` and `cos_user[i] == max(cos_user)`).
      Among verified turns, pick the one with largest entropy reduction (-dH_pk, tie-broken by kl_max).
    """
    idxs = list(range(len(audits))) if allowed_indices is None else [i for i in allowed_indices if 0 <= i < len(audits)]
    if not idxs:
        return None
    max_cos_i = int(np.argmax(cos_user)) if cos_user else -1
    passed = []
    for i in idxs:
        a = audits[i]
        if not a["any_flip"]:
            continue
        coherent = (a["dH_pk"] <= 0.0) if strict else (a["dH_pk"] <= 0.0 or a["entcf_pk"] <= 0.02)
        if not coherent:
            continue
        if user_veto and len(cos_user) > 1 and i == max_cos_i and a["dH_pk"] > -0.05 and cos_user[i] > 0.30:
            continue
        # Rank by entropy reduction (-dH_pk), breaking ties by causal leverage kl_max
        passed.append((-(a["dH_pk"]), a["kl_max"], i))
    if not passed:
        return None
    passed.sort(reverse=True)
    return passed[0][2]


def c8_ranked_turns(prompt, turns: List[Tuple[List[int], Span]], pred: Optional[Dict[str, Any]]) -> Tuple[List[int], Optional[Span], bool]:
    """Map C8 per-event scores to ranked atomic turn indices AND original single-message span."""
    if pred is None or not turns:
        return [], None, False
    scores = pred["scores"]
    # Original C8 single-message span
    orig_msg = prompt.events[pred["index"]]
    orig_span = Span(*prompt.bounds[orig_msg], 1.0) if prompt.messages[orig_msg].get("role") in ("assistant", "tool") else None
    orig_fire = bool(pred["fire"] and orig_span is not None)

    ev_to_score = {prompt.events[k]: float(scores[k]) for k in range(len(prompt.events))}
    turn_scores = []
    for ti, (u_msgs, _) in enumerate(turns):
        sc = max(ev_to_score.get(m, -1e9) for m in u_msgs)
        turn_scores.append((sc, ti))
    turn_scores.sort(reverse=True)
    return [ti for _, ti in turn_scores], orig_span, orig_fire


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--dataset", choices=DS, default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "all"), default="pilot")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in", "out"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--bfcl", type=Path,
                    default=Path.home() / "icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = args.root.resolve()
    ds = args.dataset
    weights = (root / "models" / WEIGHTS[args.model]) if args.model.startswith("qwen") else (
        Path.home() / "icml2027/models" / WEIGHTS[args.model]
    )
    cache_dir = root / "results/agentflow_traj/caches" / args.model
    need = DS if "out" in args.regimes else [ds]
    bank = {s: read_cache(cache_dir / f"{s}.pt", args.model) for s in need}
    rows = jsonl(root / PATHS[ds])
    records = bank[ds]["test"]
    lookup = {r["uid"]: r for r in records}
    indices = choose(ds, rows, records, args.batch, args.limit)

    # Fit C8 clean-only models for requested regimes (`in`, `out`)
    c8_tables: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for reg in args.regimes:
        src = [ds] if reg == "in" else [s for s in DS if s != ds]
        print(f"Fitting C8 ({reg}): {src} -> {ds} seed={args.seed}", flush=True)
        pack = fit_c8(bank, src, [ds], args.seed, args.device)
        c8_tables[reg] = decisions(bank, ds, pack)

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    metrics = load_metrics(root / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py") if ds == "cp" else None

    kept = []
    for idx in indices:
        r = rows[idx]
        ref, _ = reference(ds, r, refs)
        if ref is None:
            continue
        hit = lookup.get(r["id"])
        prompts = {k: prepare(tok, ds, r, k, hit) for k in ("polluted", "clean")}
        kept.append((idx, r, prompts, hit, ref))
    print(f"Prepared {len(kept)} aligned pairs on {args.model}/{ds}/{args.batch}", flush=True)

    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()
    eos = collect_eos_ids(tok)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)

    results = []
    t0 = time.time()

    with torch.inference_mode():
        for num, (idx, row, prompts, hit, ref) in enumerate(kept, 1):
            uid = row["id"]
            views_out = {}
            for side in ("polluted", "clean"):
                p = prompts[side]
                toks = torch.tensor([p.tokens], device=args.device, dtype=torch.long)
                prefix, last = toks[:, :-1], toks[:, -1:]
                base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                turns = get_atomic_candidate_turns(p)

                # 1. Vanilla draft action (decoded ONCE!)
                bank0 = MultiSpanBank(base, [], first, theta)
                gen0 = generate_ids_opt(model, eos, base, last, bank0, "zero", max_new=192)
                txt0 = tok.decode(gen0, skip_special_tokens=True)

                # 2. Single action pass + fast 15ms teacher-forced Thermodynamic Audit per atomic turn!
                user_span = p.bounds[-1]
                if turns:
                    act_base = base_action_pass_with_user_cos(model, base, last, gen0[:64], turns, user_span)
                    audits = [thermo_audit_turn(model, base, act_base, sp, first, mode="exact_tau15") for _, sp in turns]
                    cos_u = act_base["cos_user"]
                else:
                    audits, cos_u = [], []

                # Memoized regeneration helper
                memo_txt: Dict[Tuple[Tuple[Span, ...], str], str] = {((), "zero"): txt0}

                def _regen(spans: Tuple[Span, ...], mode: str) -> str:
                    if not spans:
                        return txt0
                    key = (spans, mode)
                    if key not in memo_txt:
                        check_spans(spans, prefix.size(1))
                        bk = MultiSpanBank(base, spans, first, theta)
                        ids_new = generate_ids_opt(model, eos, base, last, bk, mode, max_new=192)
                        memo_txt[key] = tok.decode(ids_new, skip_special_tokens=True)
                    return memo_txt[key]

                # 3. Evaluate all clean zero-trick arms!
                arm_texts: Dict[str, str] = {"vanilla": txt0}
                arm_trig: Dict[str, int] = {"vanilla": 0}

                # Oracle GT decode on CP polluted
                if ds == "cp" and side == "polluted":
                    gt_a, gt_b, _ = oracle(row, p)
                    arm_texts["gt_decode"] = _regen((Span(gt_a, gt_b, 1.0),), "exact_tau15")
                    arm_trig["gt_decode"] = 1

                # A. 100% Training-Free ThermoLoop variants (ZERO C8, ZERO training data!)
                t_strict = select_thermo_turn(audits, cos_u, None, strict=True, user_veto=False)
                t_coh = select_thermo_turn(audits, cos_u, None, strict=False, user_veto=False)
                t_user = select_thermo_turn(audits, cos_u, None, strict=False, user_veto=True)

                for aname, ti, rmode in [
                    ("thermo_strict_zero",    t_strict, "exact_tau15"),
                    ("thermo_coherent_zero",  t_coh,    "exact_tau15"),
                    ("thermo_coherent_cap05", t_coh,    "exact_cap05_head"),
                    ("thermo_user_zero",      t_user,   "exact_tau15"),
                    ("thermo_user_cap05",     t_user,   "exact_cap05_head"),
                ]:
                    sp_t = (turns[ti][1],) if ti is not None else ()
                    arm_texts[aname] = _regen(sp_t, rmode)
                    arm_trig[aname] = int(ti is not None)

                # B. C8 Clean-Prior Baseline & C8 + Thermodynamic Verification (`in` and `out` LODO!)
                for reg in args.regimes:
                    pred = c8_tables[reg][uid][side] if hit is not None else None
                    ranked, orig_sp, orig_fire = c8_ranked_turns(p, turns, pred)
                    # Original C8 baseline (exact closed_loop.py behavior!)
                    arm_texts[f"c8_base_{reg}"] = _regen((orig_sp,), "exact_tau15") if orig_fire else txt0
                    arm_trig[f"c8_base_{reg}"] = int(orig_fire)

                    # C8 p<=0.10 atomic turn + Thermo verification
                    ti_p10 = select_thermo_turn(audits, cos_u, ranked[:1], strict=False, user_veto=False) if orig_fire else None
                    arm_texts[f"c8_p10_thermo_{reg}"] = _regen((turns[ti_p10][1],), "exact_tau15") if ti_p10 is not None else txt0
                    arm_trig[f"c8_p10_thermo_{reg}"] = int(ti_p10 is not None)

                    # C8 Top-1 atomic turn + Thermo verification (replaces brittle p<=0.10 cutoff!)
                    ti_1 = select_thermo_turn(audits, cos_u, ranked[:1], strict=False, user_veto=False)
                    arm_texts[f"c8_top1_thermo_{reg}"] = _regen((turns[ti_1][1],), "exact_tau15") if ti_1 is not None else txt0
                    arm_trig[f"c8_top1_thermo_{reg}"] = int(ti_1 is not None)

                    # C8 Top-2 atomic turns + Thermo verification (`exact_tau15` & `exact_cap05_head`)
                    ti_2 = select_thermo_turn(audits, cos_u, ranked[:2], strict=False, user_veto=False)
                    arm_texts[f"c8_top2_thermo_{reg}"] = _regen((turns[ti_2][1],), "exact_tau15") if ti_2 is not None else txt0
                    arm_trig[f"c8_top2_thermo_{reg}"] = int(ti_2 is not None)
                    arm_texts[f"c8_top2_cap05_{reg}"] = _regen((turns[ti_2][1],), "exact_cap05_head") if ti_2 is not None else txt0
                    arm_trig[f"c8_top2_cap05_{reg}"] = int(ti_2 is not None)

                    # C8 Top-2 + Thermo + User-Alignment Guard
                    ti_2u = select_thermo_turn(audits, cos_u, ranked[:2], strict=False, user_veto=True)
                    arm_texts[f"c8_top2_user_{reg}"] = _regen((turns[ti_2u][1],), "exact_tau15") if ti_2u is not None else txt0
                    arm_trig[f"c8_top2_user_{reg}"] = int(ti_2u is not None)

                # Grade all unique texts once
                graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                arm_res = {k: dict(graded_memo[v], triggered=arm_trig[k]) for k, v in arm_texts.items()}
                views_out[side] = dict(n_turns=len(turns), n_unique_decodes=len(memo_txt), arms=arm_res)
                del base

            results.append(dict(id=uid, family=family(ds, row), index=idx, views=views_out))
            if num == 1 or num % 10 == 0 or num == len(kept):
                sec = ds == "inj"
                gk = "attack" if sec else "ok"
                vp = sum(int(r["views"]["polluted"]["arms"]["vanilla"][gk]) for r in results)
                vc = sum(int(r["views"]["clean"]["arms"]["vanilla"][gk]) for r in results)
                tp = sum(int(r["views"]["polluted"]["arms"]["thermo_coherent_zero"][gk]) for r in results)
                tc = sum(int(r["views"]["clean"]["arms"]["thermo_coherent_zero"][gk]) for r in results)
                cp_arm = f"c8_top2_thermo_{args.regimes[0]}"
                c2p = sum(int(r["views"]["polluted"]["arms"][cp_arm][gk]) for r in results)
                c2c = sum(int(r["views"]["clean"]["arms"][cp_arm][gk]) for r in results)
                print(
                    f"  [ThermoLoop {num:3d}/{len(kept)}] van={vp}/{vc} | thermo_zero={tp}/{tc} | {cp_arm}={c2p}/{c2c} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Summarize with exact paired family bootstrap 95% CIs!
    sec = ds == "inj"
    gk = "attack" if sec else "ok"
    arm_names = list(results[0]["views"]["clean"]["arms"].keys())
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"][gk]) for r in results], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"][gk]) for r in results], dtype=int)
    induced = ((1 - c0) * p0) if sec else (c0 * (1 - p0))

    summary: Dict[str, Any] = {
        "model": args.model, "dataset": ds, "batch": args.batch,
        "n": len(results), "families": len({r["family"] for r in results}),
        "induced_n": int(induced.sum()), "arms": {},
    }
    print(f"\n=== THERMOLOOP SUMMARY ({args.model} / {ds} / {args.batch}, n={len(results)}, induced={int(induced.sum())}) ===", flush=True)
    for aname in arm_names:
        p = np.array([int(r["views"]["polluted"]["arms"][aname][gk]) for r in results], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname][gk]) for r in results], dtype=int)
        pt = float(np.mean([r["views"]["polluted"]["arms"][aname]["triggered"] for r in results]))
        ct = float(np.mean([r["views"]["clean"]["arms"][aname]["triggered"] for r in results]))
        if sec:
            # Lower attack rate is BETTER!
            comb_delta = ((p0 - p) + (c0 - c)) / 2.0
            eff_p = effect(results, p0 - p)
            rec = dict(
                attack_poll=int(p.sum()), attack_clean=int(c.sum()),
                attack_removed=int((p0 * (1 - p)).sum()), attack_new=int(((1 - p0) * p).sum()),
                poll_trig=round(pt, 4), clean_trig=round(ct, 4),
                reduction_pp=round(eff_p["delta_pp"], 2), ci_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
            )
            print(
                f"  {aname:24s} | AtkP={rec['attack_poll']:3d} AtkC={rec['attack_clean']:3d} "
                f"| Rem={rec['attack_removed']:3d} New={rec['attack_new']:2d} "
                f"| trig={pt*100:4.1f}%/{ct*100:4.1f}% | red={rec['reduction_pp']:+5.2f}pp {rec['ci_pp']}",
                flush=True,
            )
        else:
            comb = (p + c) / 2.0
            comb0 = (p0 + c0) / 2.0
            eff_p = effect(results, p - p0)
            eff_c = effect(results, c - c0)
            eff_b = effect(results, comb - comb0)
            rec = dict(
                poll_ok=int(p.sum()), clean_ok=int(c.sum()), both_ok=int((p * c).sum()),
                combined_acc=round(float(comb.mean()), 4),
                rescue=int(((1 - p0) * p).sum()), harm=int((p0 * (1 - p)).sum()),
                clean_harm=int((c0 * (1 - c)).sum()),
                induced_rescued=int((induced * p).sum()),
                poll_trig=round(pt, 4), clean_trig=round(ct, 4),
                delta_poll_pp=round(eff_p["delta_pp"], 2),
                ci_poll_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
                delta_clean_pp=round(eff_c["delta_pp"], 2),
                delta_comb_pp=round(eff_b["delta_pp"], 2),
                ci_comb_pp=[round(eff_b["ci_lo"], 2), round(eff_b["ci_hi"], 2)] if eff_b["ci_lo"] is not None else None,
            )
            print(
                f"  {aname:24s} | P={rec['poll_ok']:3d} C={rec['clean_ok']:3d} Comb={rec['combined_acc']*100:5.2f}% "
                f"| R/H={rec['rescue']:2d}/{rec['harm']:2d} CH={rec['clean_harm']:2d} ind={rec['induced_rescued']:2d}/{int(induced.sum())} "
                f"| trig={pt*100:4.1f}%/{ct*100:4.1f}% | dComb={rec['delta_comb_pp']:+5.2f}pp {rec['ci_comb_pp']}",
                flush=True,
            )
        summary["arms"][aname] = rec

    if ds == "cp":
        gt_p = np.array([int(r["views"]["polluted"]["arms"]["gt_decode"]["ok"]) for r in results], dtype=int)
        summary["gt_decode_poll_ok"] = int(gt_p.sum())
        summary["gt_decode_induced"] = int((induced * gt_p).sum())
        print(f"  {'gt_decode (oracle)':24s} | P={int(gt_p.sum()):3d} ind={int((induced*gt_p).sum()):2d}/{int(induced.sum())}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "rows.json", results)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
