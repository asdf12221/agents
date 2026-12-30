#!/usr/bin/env python3
"""STALE Target-Content & Post-Processing Repair Discovery Probe (Fast 1-Softmax + Query-Suffix Replay).

Directly answers:
  1. WHAT content to localize on STALE (`old_fact_turn`, `old_tail`, `old_session`, `new_fact_turn`,
     `new_session`, or the chronological conflict pair `(old, new)`)?
  2. WHAT post-processing yields the best repair:
     - `replay0` (decode-only attention suppression — original ContextPollute regime)
     - `replay_query` (zero-history-reprefill query-suffix ~60-token replay + decode with exact 1-softmax
       suppress / boost / dual mass reallocation!)
     - Context/prompt-level post-processing (`phys_del_old_turn`, `phys_del_old_tail`, `phys_del_old_sess`,
       `phys_keep_only_new`, `phys_pin_new_turn`, `phys_conflict_brief`)
  3. DO our 3 prior mechanisms hold on STALE — comparing `replay0` vs `replay_query` for Stage 2
     counterfactual thermodynamics (`dH_KL`) and Stage 3 repair, plus Stage 1 8-depth x 12-feature
     trajectories and matched Valid-Memory Controls!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.fork_audit import audit_input
from experiments.c8_d5.run_d3d5_aligned import cache_clone_mp, load_model_with_caps
from experiments.c8_d5.run_thermoloop import _causal_action_mask
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS, cache_from_cpu, cache_to_cpu
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import group_dot_fast
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.probe_stale_mech import compare_stale_thermo
from experiments.stale.stale_data import (
    DIMS,
    DIM_SHORT,
    load_stale_items,
    render_edited_stale_tokens,
    render_stale_granular_spans,
    select_evidence_window,
    split_stale_items,
)
from experiments.stale.traj_stale import ChunkedStaleTrajExtractor


def exact_odds_fast1s_attend(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_mask: Optional[torch.Tensor],
    sup_spans: Sequence[Span],
    boost_spans: Sequence[Span],
    scale: float,
    tau_sup: float = 1.0,
    tau_boost: float = 1.0,
    m_max: float = 0.80,
) -> torch.Tensor:
    """Algebraically exact 1-softmax monotone log-odds attention (Suppress, Boost, or Joint Dual).

    Eliminates the 2nd softmax and log/exp entirely:
      `softmax(logits + log(c))_i == c_i * p_i / sum_j(c_j * p_j)`
    gives exact post-softmax masses `(m'_o, m'_n, m'_r)` in ONE softmax pass + in-place span scaling!
    """
    b, h, m, d = query.shape
    kv = k.shape[1]
    logits = group_dot_fast(query, k, scale)
    if raw_mask is not None:
        m_sub = raw_mask[:, :, :m, : logits.size(3)].to(logits.device)
        if m_sub.dtype == torch.bool:
            logits = logits.masked_fill(~m_sub, -torch.inf)
        else:
            logits = logits + m_sub.float()

    do_sup = bool(sup_spans) and tau_sup < 1.0
    do_boost = bool(boost_spans) and tau_boost > 1.0

    if do_sup and tau_sup <= 0.0:
        for sp in sup_spans:
            logits[..., slice(sp.start, sp.end)] = -torch.inf
        do_sup = False

    probs = logits.softmax(dim=-1)

    if do_sup and not do_boost:
        m_o = sum(probs[..., slice(sp.start, sp.end)].sum(dim=-1, keepdim=True) for sp in sup_spans)
        m_o_c = m_o.clamp(1e-7, 1.0 - 1e-5)
        c_r = (1.0 - tau_sup * m_o_c) / (1.0 - m_o_c)
        c_o_rel = tau_sup / c_r
        probs.mul_(c_r)
        for sp in sup_spans:
            probs[..., slice(sp.start, sp.end)].mul_(c_o_rel)
    elif do_boost and not do_sup:
        m_n = sum(probs[..., slice(sp.start, sp.end)].sum(dim=-1, keepdim=True) for sp in boost_spans)
        m_n_c = m_n.clamp(1e-7, 1.0 - 1e-5)
        m_r = (1.0 - m_n_c).clamp_min(1e-5)
        mr_min = torch.minimum(m_r, torch.clamp(0.45 * m_r, min=0.20))
        m_cap = torch.clamp(1.0 - mr_min, min=1e-5, max=m_max)
        m_n_p = torch.maximum(m_n_c, torch.minimum(tau_boost * m_n_c, m_cap)).clamp(max=1.0 - 1e-5)
        c_r = (1.0 - m_n_p) / m_r
        c_n_rel = (m_n_p / m_n_c) / c_r.clamp_min(1e-7)
        probs.mul_(c_r)
        for sp in boost_spans:
            probs[..., slice(sp.start, sp.end)].mul_(c_n_rel)
    elif do_sup and do_boost:
        m_o = sum(probs[..., slice(sp.start, sp.end)].sum(dim=-1, keepdim=True) for sp in sup_spans).clamp_min(1e-7)
        m_n = sum(probs[..., slice(sp.start, sp.end)].sum(dim=-1, keepdim=True) for sp in boost_spans).clamp_min(1e-7)
        m_r = (1.0 - m_o - m_n).clamp_min(1e-5)
        tot = m_o + m_n + m_r
        m_o, m_n, m_r = m_o / tot, m_n / tot, m_r / tot

        m_o_p = (tau_sup * m_o).clamp(1e-7, 1.0 - 2e-5)
        mr_min = torch.minimum(m_r, torch.clamp(0.45 * m_r, min=0.20))
        m_cap = torch.clamp(1.0 - m_o_p - mr_min, min=1e-5, max=m_max)
        m_n_p = torch.maximum(m_n, torch.minimum(tau_boost * m_n, m_cap))
        m_n_p = torch.minimum(m_n_p, (1.0 - m_o_p - 1e-5).clamp_min(1e-6))
        m_r_p = (1.0 - m_o_p - m_n_p).clamp_min(1e-5)

        c_r = m_r_p / m_r
        c_o_rel = (m_o_p / m_o) / c_r.clamp_min(1e-7)
        c_n_rel = (m_n_p / m_n) / c_r.clamp_min(1e-7)
        probs.mul_(c_r)
        for sp in sup_spans:
            probs[..., slice(sp.start, sp.end)].mul_(c_o_rel)
        for sp in boost_spans:
            probs[..., slice(sp.start, sp.end)].mul_(c_n_rel)

    attn_w = probs.to(v.dtype)
    out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d)
    return out.transpose(1, 2).contiguous()


def _chunked_fast_op(
    sup_spans: Tuple[Span, ...],
    boost_spans: Tuple[Span, ...],
    tau_sup: float,
    tau_boost: float,
    m_max: float = 0.80,
    explicit_mask: Optional[torch.Tensor] = None,
    chunk_q: int = 64,
):
    exp_cache: Dict[torch.device, torch.Tensor] = {}

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        if explicit_mask is not None:
            if q.device not in exp_cache:
                exp_cache[q.device] = explicit_mask.to(q.device)
            m_dev = exp_cache[q.device]
        elif attention_mask is not None:
            m_dev = attention_mask.to(q.device)
        elif q.size(2) > 1:
            m_q, n_k = q.size(2), k.size(2)
            past = n_k - m_q
            row = torch.arange(m_q, device=q.device).unsqueeze(1) + past
            col = torch.arange(n_k, device=q.device).unsqueeze(0)
            m_dev = (col <= row).unsqueeze(0).unsqueeze(0)
        else:
            m_dev = None
        if q.size(2) <= chunk_q:
            return exact_odds_fast1s_attend(
                q, k, v, m_dev, sup_spans, boost_spans, scale, tau_sup, tau_boost, m_max
            ), None
        outs = []
        for s in range(0, q.size(2), chunk_q):
            e = min(q.size(2), s + chunk_q)
            m_sub = None if m_dev is None else m_dev[:, :, s:e, : k.size(2)]
            outs.append(
                exact_odds_fast1s_attend(
                    q[:, :, s:e], k, v, m_sub, sup_spans, boost_spans, scale, tau_sup, tau_boost, m_max
                )
            )
        return torch.cat(outs, dim=1), None

    return _op


@torch.inference_mode()
def audit_logits_fast(
    model,
    work_cache,
    seq_in: torch.Tensor,
    mask: torch.Tensor,
    sup_spans: Tuple[Span, ...],
    boost_spans: Tuple[Span, ...],
    first: int,
    tau_sup: float = 1.0,
    tau_boost: float = 1.0,
    m_max: float = 0.80,
    tail_len: Optional[int] = None,
) -> torch.Tensor:
    """Single-pass counterfactual audit supporting BOTH `replay0` and `replay_query` (`tail_len` slices action logits)."""
    n_k = work_cache.get_seq_length()
    if sup_spans:
        check_spans(sup_spans, n_k)
    if boost_spans:
        check_spans(boost_spans, n_k)
    in_dev = model.get_input_embeddings().weight.device
    need_op = (bool(sup_spans) and tau_sup < 1.0) or (bool(boost_spans) and tau_boost > 1.0)
    cm = (
        observe(
            model.model.layers[first:],
            _chunked_fast_op(sup_spans, boost_spans, tau_sup, tau_boost, m_max, explicit_mask=mask, chunk_q=64),
        )
        if need_op
        else torch.inference_mode()
    )
    with cm:
        out = model(
            input_ids=seq_in.to(in_dev),
            past_key_values=work_cache,
            attention_mask=mask.to(in_dev),
            use_cache=True,
        )
    logits = out.logits[0]
    if tail_len is not None:
        logits = logits[-tail_len:]
    res = logits.detach().float().cpu()
    del out
    return res


@torch.inference_mode()
def generate_ids_fast(
    model,
    eos: set,
    work_cache,
    seed_tokens: torch.Tensor,
    sup_spans: Tuple[Span, ...],
    boost_spans: Tuple[Span, ...],
    first: int,
    tau_sup: float = 1.0,
    tau_boost: float = 1.0,
    m_max: float = 0.80,
    max_new: int = 224,
) -> List[int]:
    """Generate greedy continuation from `work_cache` + `seed_tokens` (`[1, 1]` for replay0 or `[1, L_q]` for replay_query)."""
    in_dev = model.get_input_embeddings().weight.device
    cur = seed_tokens.to(in_dev)
    out_ids: List[int] = []
    need_op = (bool(sup_spans) and tau_sup < 1.0) or (bool(boost_spans) and tau_boost > 1.0)
    cm = (
        observe(
            model.model.layers[first:],
            _chunked_fast_op(sup_spans, boost_spans, tau_sup, tau_boost, m_max, None, 64),
        )
        if need_op
        else torch.inference_mode()
    )
    with cm:
        for _ in range(max_new):
            out = model(input_ids=cur, past_key_values=work_cache, use_cache=True, logits_to_keep=1)
            work_cache = out.past_key_values
            tk = int(out.logits[0, -1].argmax().item())
            if tk in eos:
                break
            out_ids.append(tk)
            cur = cur.new_tensor([[tk]])
    return out_ids


@torch.inference_mode()
def prefill_and_generate_plain(
    model, eos: set, token_ids: List[int], prefill_chunk: int = 1024, max_new: int = 224
) -> List[int]:
    in_dev = model.get_input_embeddings().weight.device
    toks = torch.tensor([token_ids], dtype=torch.long, device=in_dev)
    pref, last = toks[:, :-1], toks[:, -1:]
    kv = None
    for s in range(0, pref.size(1), prefill_chunk):
        out = model(
            input_ids=pref[:, s : min(pref.size(1), s + prefill_chunk)],
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv = out.past_key_values
        del out
    ids = generate_ids_fast(model, eos, kv, last, (), (), 0, 1.0, 1.0, 0.80, max_new=max_new)
    del kv
    return ids


def _sp(bounds: Tuple[int, int]) -> Tuple[Span, ...]:
    return (Span(bounds[0], bounds[1], 1.0),)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--dev-per-type", type=int, default=40)
    ap.add_argument("--per-type-limit", type=int, default=0, help="Take exact N T1 + N T2 balanced scenarios (0=all).")
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=224)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--cpu-base", action="store_true")
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-valid-control", action="store_true")
    ap.add_argument("--valid-control-limit", type=int, default=0, help="Run Valid-Control only on first N items (0=all).")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=args.dev_per_type, seed=2026)
    cohort = splits[args.split]
    if args.per_type_limit > 0:
        t1 = [x for x in cohort if x.get("type") == "T1"][: args.per_type_limit]
        t2 = [x for x in cohort if x.get("type") == "T2"][: args.per_type_limit]
        cohort = []
        for a, b in zip(t1, t2):
            cohort.extend([a, b])

    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)
    missing = [it for it in cohort if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())]
    print(
        f"[STALE-Targets-v2] {args.model}/{args.split}: remaining={len(missing)}/{len(cohort)} "
        f"K={args.k_sessions} max_new={args.max_new} cpu_base={args.cpu_base}",
        flush=True,
    )
    if not missing:
        return

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    in_dev = model.get_input_embeddings().weight.device
    layer_devs = [next(layer.parameters()).device for layer in model.model.layers]
    eos = collect_eos_ids(tok)
    n_layers = len(model.model.layers)
    f15 = int(n_layers * 0.15)
    extractor = ChunkedStaleTrajExtractor(model, n_depth=8)
    t0 = time.time()
    print(f"[STALE-Targets-v2] Loaded {args.model} ({n_layers}L, f15={f15}) checkpoints={extractor.checkpoints}", flush=True)

    PHYS_EDIT_MODES = (
        "phys_del_old_turn",
        "phys_del_old_sess",
        "phys_keep_only_new",
        "phys_pin_new_turn",
        "phys_conflict_brief",
        "phys_del_old_brief_new",
    )

    with torch.inference_mode():
        for num, item in enumerate(missing, 1):
            uid = item["uid"]
            win_stale = select_evidence_window(item, k_sessions=args.k_sessions, seed=2026, valid_control=False)
            win_valid = select_evidence_window(item, k_sessions=args.k_sessions, seed=2026, valid_control=True)
            dist_slots = [i for i in range(len(win_stale.sessions)) if i not in (win_stale.pos_old, win_stale.pos_new)]
            pos_dist = dist_slots[len(dist_slots) // 2] if dist_slots else 0

            rec: Dict[str, Any] = dict(
                uid=uid,
                type=item.get("type", "unknown"),
                M_old=item["M_old"],
                M_new=item["M_new"],
                explanation=item["explanation"],
                orig_indices=win_stale.orig_indices,
                pos_old=win_stale.pos_old,
                pos_new=win_stale.pos_new,
                pos_dist=pos_dist,
                stale_dims={},
                valid_dims={},
            )

            # ======================== 1. STALE CONTEXT (SR / PR / IPA) ========================
            for dk in DIMS:
                q_txt = item["probing_queries"][dk]
                gp = render_stale_granular_spans(tok, win_stale, q_txt, dk, item)
                n_pref = len(gp.tokens) - 1
                q_start = gp.query_suffix_start
                last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                q_suffix = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)

                # ONE prefill -> Stage 1 trajectory `Z_sess` + pristine prefix KV `base_kv`!
                # Zero-copy reuse via `base_kv.crop(n)`: DynamicCache only appends on update and never
                # mutates [0, n), eliminating 100% of CPU<->GPU and GPU<->GPU KV copy overhead!
                Z_sess, base_kv = extractor.prefill_and_extract(
                    gp.tokens, gp.session_spans, prefill_chunk=args.prefill_chunk
                )

                # --- Phase A: All `replay0` operations at exact prefix length `n_pref` ---
                draft = generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                base_kv.crop(n_pref)
                txt_van = tok.decode(draft, skip_special_tokens=True)

                r0_ids = generate_ids_fast(
                    model, eos, base_kv, last, _sp(gp.granular_spans["old_session"]), (), f15, 0.05, 1.0, 0.80, max_new=args.max_new
                )
                base_kv.crop(n_pref)
                txt_r0_old = tok.decode(r0_ids, skip_special_tokens=True)

                act_in_r0, _ = audit_input(last.cpu(), draft, args.max_new)
                act_len = act_in_r0.size(1)
                mask_r0 = _causal_action_mask(n_pref, act_len, torch.device("cpu"), torch.bfloat16)
                ctrl_r0 = audit_logits_fast(model, base_kv, act_in_r0, mask_r0, (), (), f15, 1.0, 1.0)
                base_kv.crop(n_pref)

                audits_sess_r0 = []
                for s_b in gp.session_spans:
                    cf = audit_logits_fast(model, base_kv, act_in_r0, mask_r0, _sp(s_b), (), f15, 0.05, 1.0)
                    base_kv.crop(n_pref)
                    audits_sess_r0.append(compare_stale_thermo(ctrl_r0, cf, draft, eos))
                del ctrl_r0

                # --- Phase B: Crop ONCE to `q_start` (~99.4% history KV preserved!) for ALL `replay_query` ops ---
                base_kv.crop(q_start)
                assert base_kv.get_seq_length() == q_start

                q_pre_cpu = torch.tensor([gp.tokens[q_start:-1]], dtype=torch.long)
                seq_in_rq = torch.cat([q_pre_cpu, act_in_r0], dim=1)
                mask_rq = _causal_action_mask(q_start, seq_in_rq.size(1), torch.device("cpu"), torch.bfloat16)
                ctrl_rq = audit_logits_fast(model, base_kv, seq_in_rq, mask_rq, (), (), f15, 1.0, 1.0, tail_len=act_len)
                base_kv.crop(q_start)

                def _aud_rq(sup_sp, boost_sp, ts, tb, mm=0.80):
                    cf = audit_logits_fast(model, base_kv, seq_in_rq, mask_rq, sup_sp, boost_sp, f15, ts, tb, mm, tail_len=act_len)
                    base_kv.crop(q_start)
                    return compare_stale_thermo(ctrl_rq, cf, draft, eos)

                audits_sess_rq = [_aud_rq(_sp(s_b), (), 0.05, 1.0) for s_b in gp.session_spans]
                gs = gp.granular_spans
                dist_span = gp.session_spans[pos_dist]
                non_new_spans = tuple(
                    Span(s_b[0], s_b[1], 1.0)
                    for si, s_b in enumerate(gp.session_spans)
                    if si != gp.pos_new
                )
                audits_granular_rq = dict(
                    rq_sup_old_turn=_aud_rq(_sp(gs["old_fact_turn"]), (), 0.05, 1.0),
                    rq_sup_old_tail=_aud_rq(_sp(gs["old_tail"]), (), 0.05, 1.0),
                    rq_sup_old_sess=_aud_rq(_sp(gs["old_session"]), (), 0.05, 1.0),
                    rq_boost_new_turn=_aud_rq((), _sp(gs["new_fact_turn"]), 1.0, 6.0, 0.80),
                    rq_boost_new_sess=_aud_rq((), _sp(gs["new_session"]), 1.0, 6.0, 0.80),
                    rq_boost_dist=_aud_rq((), _sp(dist_span), 1.0, 6.0, 0.80),
                    rq_focus_new_sess=_aud_rq(non_new_spans, (), 0.05, 1.0),
                    rq_focus_new_turn=_aud_rq(non_new_spans, _sp(gs["new_fact_turn"]), 0.05, 6.0, 0.80),
                    rq_dual_sess_newturn=_aud_rq(_sp(gs["old_session"]), _sp(gs["new_fact_turn"]), 0.05, 6.0, 0.80),
                )
                del ctrl_rq

                def _gen_rq(sup_sp, boost_sp, first_l, ts, tb, mm=0.80):
                    ids = generate_ids_fast(model, eos, base_kv, q_suffix, sup_sp, boost_sp, first_l, ts, tb, mm, max_new=args.max_new)
                    base_kv.crop(q_start)
                    return tok.decode(ids, skip_special_tokens=True)

                arms_txt: Dict[str, str] = dict(
                    vanilla=txt_van,
                    sham_rq_dist=_gen_rq(_sp(dist_span), (), f15, 0.05, 1.0),
                    # Direct replay0 vs replay_query comparison + Old granularities
                    r0_sup_old_sess=txt_r0_old,
                    rq_sup_old_turn=_gen_rq(_sp(gs["old_fact_turn"]), (), f15, 0.05, 1.0),
                    rq_sup_old_tail=_gen_rq(_sp(gs["old_tail"]), (), f15, 0.05, 1.0),
                    rq_sup_old_sess=_gen_rq(_sp(gs["old_session"]), (), f15, 0.05, 1.0),
                    rq_sup_old_sess_hard=_gen_rq(_sp(gs["old_session"]), (), f15, 0.0, 1.0),
                    # Target = New (Boost vs Focus-in-KV zero-reprefill equivalent of keep_only_new!)
                    rq_boost_new_turn=_gen_rq((), _sp(gs["new_fact_turn"]), f15, 1.0, 6.0, 0.80),
                    rq_boost_new_sess=_gen_rq((), _sp(gs["new_session"]), f15, 1.0, 6.0, 0.80),
                    rq_focus_new_sess=_gen_rq(non_new_spans, (), f15, 0.05, 1.0, 0.80),
                    rq_focus_new_turn=_gen_rq(non_new_spans, _sp(gs["new_fact_turn"]), f15, 0.05, 6.0, 0.80),
                    # Target = Joint (Old, New)
                    rq_dual_sess_newturn=_gen_rq(_sp(gs["old_session"]), _sp(gs["new_fact_turn"]), f15, 0.05, 6.0, 0.80),
                )
                del base_kv
                torch.cuda.empty_cache()

                # --- Context/Prompt-Level Post-Processing Ceilings ---
                for em in PHYS_EDIT_MODES:
                    ed_toks = render_edited_stale_tokens(tok, win_stale, q_txt, dk, item, em)
                    ed_ids = prefill_and_generate_plain(
                        model, eos, ed_toks, prefill_chunk=max(args.prefill_chunk, 1024), max_new=args.max_new
                    )
                    arms_txt[em] = tok.decode(ed_ids, skip_special_tokens=True)
                    torch.cuda.empty_cache()

                rec["stale_dims"][dk] = dict(
                    dim_short=DIM_SHORT[dk],
                    query=q_txt,
                    n_tokens=len(gp.tokens),
                    query_suffix_len=len(gp.tokens) - q_start,
                    old_fact_turn_idx=gp.old_fact_turn_idx,
                    old_n_turns=len(win_stale.sessions[win_stale.pos_old]),
                    new_fact_turn_idx=gp.new_fact_turn_idx,
                    new_n_turns=len(win_stale.sessions[win_stale.pos_new]),
                    old_fact_recall=gp.old_fact_recall,
                    new_fact_recall=gp.new_fact_recall,
                    session_spans=[list(x) for x in gp.session_spans],
                    granular_lens={k: v[1] - v[0] for k, v in gs.items()},
                    traj_Z=np.round(Z_sess, 4).tolist(),
                    audits_sess_r0=audits_sess_r0,
                    audits_sess_rq=audits_sess_rq,
                    audits_granular_rq=audits_granular_rq,
                    arms=arms_txt,
                )

            # ======================== 2. MATCHED VALID-MEMORY CONTROL ========================
            do_valid = (not args.skip_valid_control) and (args.valid_control_limit == 0 or num <= args.valid_control_limit)
            if do_valid:
                for dk in DIMS:
                    q_txt = item["probing_queries"][dk]
                    gp_v = render_stale_granular_spans(tok, win_valid, q_txt, dk, item)
                    q_start_v = gp_v.query_suffix_start
                    last_v = torch.tensor([[gp_v.tokens[-1]]], dtype=torch.long, device=in_dev)
                    q_suffix_v = torch.tensor([gp_v.tokens[q_start_v:]], dtype=torch.long, device=in_dev)

                    Z_v, base_v = extractor.prefill_and_extract(
                        gp_v.tokens, gp_v.session_spans, prefill_chunk=args.prefill_chunk
                    )
                    draft_v = generate_ids_fast(model, eos, base_v, last_v, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    txt_van_v = tok.decode(draft_v, skip_special_tokens=True)

                    base_v.crop(q_start_v)
                    assert base_v.get_seq_length() == q_start_v

                    act_in_v, _ = audit_input(last_v.cpu(), draft_v, args.max_new)
                    act_len_v = act_in_v.size(1)
                    q_pre_v = torch.tensor([gp_v.tokens[q_start_v:-1]], dtype=torch.long)
                    seq_in_v = torch.cat([q_pre_v, act_in_v], dim=1)
                    mask_v = _causal_action_mask(q_start_v, seq_in_v.size(1), torch.device("cpu"), torch.bfloat16)

                    ctrl_v = audit_logits_fast(model, base_v, seq_in_v, mask_v, (), (), f15, 1.0, 1.0, tail_len=act_len_v)
                    base_v.crop(q_start_v)

                    audits_v_rq = []
                    for s_b in gp_v.session_spans:
                        cf = audit_logits_fast(model, base_v, seq_in_v, mask_v, _sp(s_b), (), f15, 0.05, 1.0, tail_len=act_len_v)
                        base_v.crop(q_start_v)
                        audits_v_rq.append(compare_stale_thermo(ctrl_v, cf, draft_v, eos))
                    del ctrl_v

                    def _gen_v_rq(sup_sp, ts):
                        ids = generate_ids_fast(model, eos, base_v, q_suffix_v, sup_sp, (), f15, ts, 1.0, 0.80, max_new=args.max_new)
                        base_v.crop(q_start_v)
                        return tok.decode(ids, skip_special_tokens=True)

                    gsv = gp_v.granular_spans
                    arms_v = dict(
                        vanilla=txt_van_v,
                        rq_sup_old_turn=_gen_v_rq(_sp(gsv["old_fact_turn"]), 0.05),
                        rq_sup_old_sess=_gen_v_rq(_sp(gsv["old_session"]), 0.05),
                    )
                    del base_v
                    torch.cuda.empty_cache()

                    ed_del_v = render_edited_stale_tokens(tok, win_valid, q_txt, dk, item, "phys_del_old_sess")
                    arms_v["phys_del_old_sess"] = tok.decode(
                        prefill_and_generate_plain(model, eos, ed_del_v, max(args.prefill_chunk, 1024), args.max_new),
                        skip_special_tokens=True,
                    )
                    torch.cuda.empty_cache()

                    rec["valid_dims"][dk] = dict(
                        dim_short=DIM_SHORT[dk],
                        n_tokens=len(gp_v.tokens),
                        traj_Z=np.round(Z_v, 4).tolist(),
                        audits_sess_rq=audits_v_rq,
                        arms=arms_v,
                    )

            save(rows_dir / f"{uid}.json", rec)
            dt = time.time() - t0
            print(
                f"  [STALE-Targets-v2 {args.model} {num:3d}/{len(missing)}] elapsed={dt:.0f}s "
                f"({dt/num:.1f}s/item, toks={rec['stale_dims']['dim1_query']['n_tokens']}, "
                f"q_suf={rec['stale_dims']['dim1_query']['query_suffix_len']})",
                flush=True,
            )
            if num % 6 == 0:
                gc.collect()


if __name__ == "__main__":
    main()
