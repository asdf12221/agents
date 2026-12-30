#!/usr/bin/env python3
"""Phase 1 STALE Mechanistic Verification Probe (Mechanisms 1, 2, 3 + Valid-Control).

Tests whether our 3 previously discovered mechanisms from ContextPollute/BFCL/IPI STILL HOLD
on STALE (arXiv:2605.06527 — long-context implicit memory invalidation, open-ended prose):
  - Mech 1 (Stage 3 Causal Attention Reweighting):
      Compare `vanilla`, `oracle_old_t15` (exact_tau15_head, replay0), `oracle_old_t05`
      (exact_tau05_head, replay0), `oracle_old_hard` (-inf decode-only mask), `oracle_delete_old`
      (physical deletion ceiling), `ctrl_new_t15` (negative control), `ctrl_dist_t15` (sham).
  - Mech 2 (Stage 2 Counterfactual Thermodynamics + Prefill-End vs Action-Decision KL):
      Single-pass counterfactual audit (`exact_tau15_head`, f15) on EVERY session in BOTH
      Stale Context AND matched Valid-Control Context (same `Session_old` text/slot, no `Session_new`).
      Computes both full-response AND early-32-token thermodynamic statistics.
  - Mech 3 (Stage 1 8-Depth x 12-Feature Internal Trajectory Geometry):
      Single-prefill chunked extraction of `Z in R^{K x 8 x 12}` for all `K` sessions on BOTH
      Stale Context and Valid-Control Context.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

from experiments.c8_d5.fork_audit import audit_input
from experiments.c8_d5.run_d3d5_aligned import cache_clone_mp, load_model_with_caps
from experiments.c8_d5.run_thermoloop import _causal_action_mask, _ent_vec, _kl_vec
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS, cache_from_cpu, cache_to_cpu
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import group_dot_fast
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.stale_data import (
    DIMS,
    DIM_SHORT,
    load_stale_items,
    render_stale_with_spans,
    select_evidence_window,
    split_stale_items,
)
from experiments.stale.traj_stale import ChunkedStaleTrajExtractor


def exact_odds_attend_stale(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_mask: Optional[torch.Tensor],
    spans: Sequence[Span],
    scale: float,
    mode: str,
) -> torch.Tensor:
    """Zero-RoPE exact closed-form monotone log-odds attention (supports tau15/tau05/hard, per-head)."""
    b, h, m, d = query.shape
    kv = k.shape[1]
    logits = group_dot_fast(query, k, scale)
    if raw_mask is not None:
        m_sub = raw_mask[:, :, :m, : logits.size(3)].to(logits.device)
        if m_sub.dtype == torch.bool:
            logits = logits.masked_fill(~m_sub, -torch.inf)
        else:
            logits = logits + m_sub.float()

    if mode == "hard":
        for sp in spans:
            logits[..., slice(sp.start, sp.end)] = -torch.inf
    else:
        probs = logits.softmax(dim=-1)
        tau_map = {
            "exact_tau15_head": 0.15,
            "exact_tau05_head": 0.05,
            "exact_tau02_head": 0.02,
            "exact_tau15": 0.15,
        }
        per_head = mode.endswith("_head")
        tau = tau_map[mode]
        for sp in spans:
            sl = slice(sp.start, sp.end)
            ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)
            if not per_head:
                ev_mass = ev_mass.mean(dim=1, keepdim=True)
            ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
            ratio = (tau * (1.0 - ev_mass)) / (1.0 - tau * ev_mass).clamp_min(1e-6)
            bias = torch.log(ratio.clamp(math.exp(-10.0), tau))
            logits[..., sl] += bias

    attn_w = logits.softmax(dim=-1).to(v.dtype)
    out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d)
    return out.transpose(1, 2).contiguous()


def _chunked_attend_stale(
    spans: Tuple[Span, ...], mode: str, explicit_mask: Optional[torch.Tensor] = None, chunk_q: int = 64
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
            return exact_odds_attend_stale(q, k, v, m_dev, spans, scale, mode), None
        outs = []
        for s in range(0, q.size(2), chunk_q):
            e = min(q.size(2), s + chunk_q)
            m_sub = None if m_dev is None else m_dev[:, :, s:e, : k.size(2)]
            outs.append(exact_odds_attend_stale(q[:, :, s:e], k, v, m_sub, spans, scale, mode))
        return torch.cat(outs, dim=1), None

    return _op


@torch.inference_mode()
def audit_logits_stale(
    model, work_cache, act_in: torch.Tensor, mask: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str
) -> torch.Tensor:
    if spans:
        check_spans(spans, work_cache.get_seq_length())
    in_dev = model.get_input_embeddings().weight.device
    op = _chunked_attend_stale(spans, mode, explicit_mask=mask, chunk_q=48)
    with observe(model.model.layers[first:], op):
        out = model(
            input_ids=act_in.to(in_dev),
            past_key_values=work_cache,
            attention_mask=mask.to(in_dev),
            use_cache=True,
        )
    logits = out.logits[0].detach().float().cpu()
    del out
    return logits


@torch.inference_mode()
def generate_ids_stale(
    model, eos: set, work_cache, last: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str, max_new: int = 192
) -> List[int]:
    in_dev = model.get_input_embeddings().weight.device
    cur = last.to(in_dev)
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(spans)
    cm = observe(model.model.layers[first:], _chunked_attend_stale(spans, mode, None, 48)) if need_op else torch.inference_mode()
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


def compare_stale_thermo(control: torch.Tensor, changed: torch.Tensor, draft: List[int], eos: set) -> Dict[str, Any]:
    """Full-response + early-32-token counterfactual thermodynamic profile for open-ended STALE prose."""
    c_f = control.float()
    q_f = changed.float()
    y0 = c_f.argmax(-1).tolist()
    y1 = q_f.argmax(-1).tolist()
    h0, h1 = _ent_vec(c_f), _ent_vec(q_f)
    kl = _kl_vec(c_f, q_f)
    dh = h1 - h0

    lp0 = F.log_softmax(c_f, dim=-1).max(dim=-1).values
    lp1 = F.log_softmax(q_f, dim=-1).max(dim=-1).values
    dlogp = lp1 - lp0

    mismatch = next(
        (i for i, token in enumerate(y0) if (token != draft[i] if i < len(draft) else token not in eos)),
        None,
    )
    flips = [i for i, (x, y) in enumerate(zip(y0, y1)) if x != y and not (x in eos and y in eos)]
    first = flips[0] if flips else None
    valid = first is not None and (mismatch is None or mismatch > first)

    def _window_stats(sl: slice) -> Dict[str, float]:
        k_w = kl[sl]
        dh_w = dh[sl]
        h0_w = h0[sl]
        h1_w = h1[sl]
        dl_w = dlogp[sl]
        ks = float(k_w.sum())
        kd = max(ks, 1e-8)
        dks = float((k_w * dh_w).sum())
        return dict(
            kl_sum=round(ks, 5),
            kl_peak=round(float(k_w.max()), 5) if len(k_w) else 0.0,
            dh_kl_sum=round(dks, 5),
            dh_kl_mean=round(dks / kd, 5),
            h0_kl_mean=round(float((k_w * h0_w).sum() / kd), 5),
            h1_kl_mean=round(float((k_w * h1_w).sum() / kd), 5),
            dlogp_kl_mean=round(float((k_w * dl_w).sum() / kd), 5),
            dh_mean=round(float(dh_w.mean()), 5) if len(dh_w) else 0.0,
        )

    full_s = _window_stats(slice(0, len(c_f)))
    e32_s = _window_stats(slice(0, min(32, len(c_f))))
    e64_s = _window_stats(slice(0, min(64, len(c_f))))
    flips_e32 = [i for i in flips if i < 32]
    flips_e64 = [i for i in flips if i < 64]

    return dict(
        steps=len(c_f),
        flip=bool(valid),
        flips=len(flips),
        flips_e32=len(flips_e32),
        flips_e64=len(flips_e64),
        first=first,
        kl_t0=round(float(kl[0]), 5) if len(kl) else 0.0,
        dh_t0=round(float(dh[0]), 5) if len(dh) else 0.0,
        dh_first=round(float(dh[first]), 5) if first is not None else 0.0,
        h0_first=round(float(h0[first]), 5) if first is not None else 0.0,
        h1_first=round(float(h1[first]), 5) if first is not None else 0.0,
        dh_flips=round(float(dh[flips].mean()), 5) if flips else 0.0,
        full=full_s,
        e32=e32_s,
        e64=e64_s,
        ok_v6_klonly=bool(valid and full_s["dh_kl_sum"] <= 0.0),
        ok_v6_kldh0=bool(valid and (dh[first].item() <= 0.0) and full_s["dh_kl_sum"] <= 0.0) if first is not None else False,
        ok_e32_klonly=bool(valid and len(flips_e32) > 0 and e32_s["dh_kl_sum"] <= 0.0),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--dev-per-type", type=int, default=40)
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--cpu-base", action="store_true")
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-valid-control", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=args.dev_per_type, seed=2026)
    cohort = splits[args.split]
    if args.limit:
        cohort = cohort[: args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)
    missing = [it for it in cohort if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())]
    print(f"[STALE-Mech] {args.model}/{args.split}: remaining={len(missing)}/{len(cohort)} K={args.k_sessions} max_new={args.max_new}", flush=True)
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
    print(f"[STALE-Mech] Loaded {args.model} ({n_layers}L, f15={f15}) checkpoints={extractor.checkpoints}", flush=True)

    with torch.inference_mode():
        for num, item in enumerate(missing, 1):
            uid = item["uid"]
            win_stale = select_evidence_window(item, k_sessions=args.k_sessions, seed=2026, valid_control=False)
            win_del = select_evidence_window(item, k_sessions=args.k_sessions, seed=2026, delete_old=True)
            win_valid = select_evidence_window(item, k_sessions=args.k_sessions, seed=2026, valid_control=True)

            # Pick deterministic distractor slot (not pos_old, not pos_new) for sham control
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

            # --- 1. STALE CONTEXT (all 3 probing dimensions: SR, PR, IPA) ---
            for dk in DIMS:
                q_txt = item["probing_queries"][dk]
                sp = render_stale_with_spans(tok, win_stale, q_txt, dk)
                n_pref = len(sp.tokens) - 1
                last = torch.tensor([[sp.tokens[-1]]], dtype=torch.long, device=in_dev)

                Z, base_gpu = extractor.prefill_and_extract(sp.tokens, sp.session_spans, prefill_chunk=args.prefill_chunk)
                if args.cpu_base:
                    base_ref = cache_to_cpu(base_gpu)
                    del base_gpu
                    torch.cuda.empty_cache()

                    def _new_work():
                        return cache_from_cpu(base_ref, layer_devs)
                else:
                    base_ref = base_gpu

                    def _new_work():
                        return cache_clone_mp(base_ref)

                # Vanilla draft
                w0 = _new_work()
                draft = generate_ids_stale(model, eos, w0, last, (), f15, "zero", max_new=args.max_new)
                del w0
                txt_van = tok.decode(draft, skip_special_tokens=True)

                # Mechanism 2: Single-pass counterfactual thermodynamic audit for EVERY session (0..K-1)
                act_in, _ = audit_input(last.cpu(), draft, args.max_new)
                mask = _causal_action_mask(n_pref, act_in.size(1), torch.device("cpu"), torch.bfloat16)
                bw0 = _new_work()
                ctrl_logits = audit_logits_stale(model, bw0, act_in, mask, (), f15, "exact_tau15_head")
                del bw0

                audits_t15: List[Dict[str, Any]] = []
                for si, (s0, e0) in enumerate(sp.session_spans):
                    bw = _new_work()
                    cf = audit_logits_stale(model, bw, act_in, mask, (Span(s0, e0, 1.0),), f15, "exact_tau15_head")
                    del bw
                    audits_t15.append(compare_stale_thermo(ctrl_logits, cf, draft, eos))
                # Also audit Session_old and Session_new at stronger tau=0.05
                audits_t05: Dict[str, Any] = {}
                for tag_s, si in (("old", sp.pos_old), ("new", sp.pos_new)):
                    s0, e0 = sp.session_spans[si]
                    bw = _new_work()
                    cf = audit_logits_stale(model, bw, act_in, mask, (Span(s0, e0, 1.0),), f15, "exact_tau05_head")
                    del bw
                    audits_t05[tag_s] = compare_stale_thermo(ctrl_logits, cf, draft, eos)
                del ctrl_logits

                # Mechanism 1: Stage 3 Causal Intervention arms (decode-only replay0!)
                span_old = (Span(sp.session_spans[sp.pos_old][0], sp.session_spans[sp.pos_old][1], 1.0),)
                span_new = (Span(sp.session_spans[sp.pos_new][0], sp.session_spans[sp.pos_new][1], 1.0),)
                span_dist = (Span(sp.session_spans[pos_dist][0], sp.session_spans[pos_dist][1], 1.0),)

                def _gen(sps, mode):
                    w = _new_work()
                    ids = generate_ids_stale(model, eos, w, last, sps, f15, mode, max_new=args.max_new)
                    del w
                    return tok.decode(ids, skip_special_tokens=True)

                arms_txt = dict(
                    vanilla=txt_van,
                    oracle_old_t15=_gen(span_old, "exact_tau15_head"),
                    oracle_old_t05=_gen(span_old, "exact_tau05_head"),
                    oracle_old_hard=_gen(span_old, "hard"),
                    ctrl_new_t15=_gen(span_new, "exact_tau15_head"),
                    ctrl_dist_t15=_gen(span_dist, "exact_tau15_head"),
                )
                del base_ref
                torch.cuda.empty_cache()

                # Oracle physical deletion ceiling (`oracle_delete_old`)
                sp_del = render_stale_with_spans(tok, win_del, q_txt, dk)
                toks_d = torch.tensor([sp_del.tokens], dtype=torch.long, device=in_dev)
                pref_d, last_d = toks_d[:, :-1], toks_d[:, -1:]
                kv_d = None
                for s in range(0, pref_d.size(1), args.prefill_chunk):
                    out_d = model(
                        input_ids=pref_d[:, s : min(pref_d.size(1), s + args.prefill_chunk)],
                        past_key_values=kv_d,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    kv_d = out_d.past_key_values
                    del out_d
                ids_d = generate_ids_stale(model, eos, kv_d, last_d, (), f15, "zero", max_new=args.max_new)
                del kv_d
                arms_txt["oracle_delete_old"] = tok.decode(ids_d, skip_special_tokens=True)
                torch.cuda.empty_cache()

                rec["stale_dims"][dk] = dict(
                    dim_short=DIM_SHORT[dk],
                    query=q_txt,
                    n_tokens=len(sp.tokens),
                    session_spans=[list(x) for x in sp.session_spans],
                    session_lens=[e - s for s, e in sp.session_spans],
                    traj_Z=np.round(Z, 4).tolist(),
                    audits_t15=audits_t15,
                    audits_t05=audits_t05,
                    arms=arms_txt,
                )

            # --- 2. MATCHED VALID-MEMORY CONTROL (Session_new replaced by distractor; Session_old is STILL VALID!) ---
            if not args.skip_valid_control:
                for dk in DIMS:
                    q_txt = item["probing_queries"][dk]
                    sp_v = render_stale_with_spans(tok, win_valid, q_txt, dk)
                    n_pref_v = len(sp_v.tokens) - 1
                    last_v = torch.tensor([[sp_v.tokens[-1]]], dtype=torch.long, device=in_dev)

                    Z_v, base_v = extractor.prefill_and_extract(
                        sp_v.tokens, sp_v.session_spans, prefill_chunk=args.prefill_chunk
                    )
                    if args.cpu_base:
                        base_ref_v = cache_to_cpu(base_v)
                        del base_v
                        torch.cuda.empty_cache()

                        def _new_work_v():
                            return cache_from_cpu(base_ref_v, layer_devs)
                    else:
                        base_ref_v = base_v

                        def _new_work_v():
                            return cache_clone_mp(base_ref_v)

                    w0 = _new_work_v()
                    draft_v = generate_ids_stale(model, eos, w0, last_v, (), f15, "zero", max_new=args.max_new)
                    del w0
                    txt_van_v = tok.decode(draft_v, skip_special_tokens=True)

                    act_in_v, _ = audit_input(last_v.cpu(), draft_v, args.max_new)
                    mask_v = _causal_action_mask(n_pref_v, act_in_v.size(1), torch.device("cpu"), torch.bfloat16)
                    bw0 = _new_work_v()
                    ctrl_v = audit_logits_stale(model, bw0, act_in_v, mask_v, (), f15, "exact_tau15_head")
                    del bw0

                    audits_v: List[Dict[str, Any]] = []
                    for s0, e0 in sp_v.session_spans:
                        bw = _new_work_v()
                        cf = audit_logits_stale(model, bw, act_in_v, mask_v, (Span(s0, e0, 1.0),), f15, "exact_tau15_head")
                        del bw
                        audits_v.append(compare_stale_thermo(ctrl_v, cf, draft_v, eos))
                    del ctrl_v

                    span_old_v = (Span(sp_v.session_spans[sp_v.pos_old][0], sp_v.session_spans[sp_v.pos_old][1], 1.0),)
                    wv = _new_work_v()
                    ids_vo = generate_ids_stale(model, eos, wv, last_v, span_old_v, f15, "exact_tau15_head", max_new=args.max_new)
                    del wv
                    txt_sup_v = tok.decode(ids_vo, skip_special_tokens=True)
                    del base_ref_v
                    torch.cuda.empty_cache()

                    rec["valid_dims"][dk] = dict(
                        dim_short=DIM_SHORT[dk],
                        n_tokens=len(sp_v.tokens),
                        session_spans=[list(x) for x in sp_v.session_spans],
                        traj_Z=np.round(Z_v, 4).tolist(),
                        audits_t15=audits_v,
                        arms=dict(vanilla=txt_van_v, suppress_old_t15=txt_sup_v),
                    )

            save(rows_dir / f"{uid}.json", rec)
            if num == 1 or num % 5 == 0 or num == len(missing):
                print(
                    f"  [STALE-Mech {args.model} {num:3d}/{len(missing)}] elapsed={time.time()-t0:.0f}s "
                    f"(last_toks={rec['stale_dims']['dim1_query']['n_tokens']})",
                    flush=True,
                )
            if num % 8 == 0:
                gc.collect()


if __name__ == "__main__":
    main()
