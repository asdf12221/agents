#!/usr/bin/env python3
"""Multi-GPU Exact bf16 8B Scaling, Exploratory Optimization & Pruning Suite (`ThermoLoop v5 Clean`).

Supports pipeline-sharded 7B–14B+ models (`Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`)
across 2–3 GPUs in 100% exact `bf16` (ZERO quantization!) via HuggingFace `device_map="balanced"`.

Two disciplined phases:
  1. `--batch both` (`pilot + check = 192` pairs, keeping `fresh = 136` STRICTLY HELD-OUT!):
     - Validates our verified `v5_clean` (NO Dual, NO NC, unified `exact_tau15_head` + `early 512` + `SG`),
       `v5_dual_hr`, and `v45_dual` baseline on 8B!
     - Runs 8B-specific PRUNING tests:
         * Prune `SchemaGuard` (`sg=0` vs `sg=1`) — do 8B models still need SchemaGuard?
         * Prune `Dual + NC` (`v5_clean` vs `v5_dual_hr`)
         * Prune `cap05<5` (`v5_1pass`) and `inert_rank2 Q2` (`v5_tau15_only`)
         * Prune suffix KV replay (`v5_replay_0` vs `early 512`)
         * Prune `DepthNLL` (`fm_lex`) / `lex_overlap` (`v2m_role`) / compare `v2p_lex`
     - Runs 8B-specific EXPLORATORY OPTIMIZATION (`--explore` flag on `pilot+check` ONLY!):
         * Per-head repair strength sweep: `tau05_head`, `tau15_head` (default), `tau25_head`, `cap05_head`
         * Intervention depth band: `f15` (default), `f25`, `f33` (testing if 8B layers separate syntax/retrieval deeper!)
         * Logs rich per-example audit microscopy (`dh_first, dh_total, kl_peak, flips, c05_flips, p_gain_ft, top1_is_gt, top2_is_gt`)!
  2. `--batch all328` (evaluates strictly held-out `fresh = 136` and assembles full `328` pairs after locking!).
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
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.bench_8b_locator import LOCATORS_8B, read_cache_any
from experiments.c8_d5.cohort import PATHS, family, grade, jsonl, oracle, prepare, reference
from experiments.c8_d5.extract_cache_mp import load_model_mp
from experiments.c8_d5.fork_audit import audit_input, compare
from experiments.c8_d5.run_thermoloop import _causal_action_mask, _ent_vec, get_atomic_candidate_turns
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch
from experiments.c8_d5.run_thermoloop_v45_dual import (
    _build_tool_schema_map,
    summarize_subset,
    tool_schema_level,
)
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import group_dot_fast
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save

MODEL_PATHS: Dict[str, Path] = {
    "qwen3_8b": ROOT / "models/Qwen3-8B",
    "llama31_8b": Path.home() / "icml2027/models/Llama-3.1-8B-Instruct",
    "qwen25_7b": Path.home() / "icml2027/models/Qwen2.5-7B-Instruct",
}


def exact_odds_attend_ext(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_mask: Optional[torch.Tensor],
    spans: Sequence[Span],
    scale: float,
    mode: str,
) -> torch.Tensor:
    """Extends `exact_odds_attend_chunk` with `exact_tau05_head` and `exact_tau25_head` for 8B strength exploration."""
    b, h, m, d = query.shape
    kv = k.shape[1]
    logits = group_dot_fast(query, k, scale)
    if raw_mask is not None:
        m_sub = raw_mask[:, :, :m, : logits.size(3)].to(logits.device)
        if m_sub.dtype == torch.bool:
            logits = logits.masked_fill(~m_sub, -torch.inf)
        else:
            logits = logits + m_sub.float()
    probs = logits.softmax(dim=-1)

    per_head = mode.endswith("_head")
    cap_mode = mode == "exact_cap05_head"
    tau_map = {
        "exact_tau15": 0.15,
        "exact_tau15_head": 0.15,
        "exact_tau05_head": 0.05,
        "exact_tau25_head": 0.25,
    }
    for sp in spans:
        sl = slice(sp.start, sp.end)
        ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)
        if not per_head:
            ev_mass = ev_mass.mean(dim=1, keepdim=True)
        ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
        if cap_mode:
            eff_cap = 0.05
            ratio = (eff_cap * (1.0 - ev_mass)) / ((1.0 - eff_cap) * ev_mass).clamp_min(1e-6)
            bias = torch.where(ev_mass > eff_cap, torch.log(ratio.clamp(math.exp(-8.0), 1.0)), torch.zeros_like(ev_mass))
        else:
            tau = tau_map[mode]
            ratio = (tau * (1.0 - ev_mass)) / (1.0 - tau * ev_mass).clamp_min(1e-6)
            bias = torch.log(ratio.clamp(math.exp(-8.0), tau))
        logits[..., sl] += bias

    attn_w = logits.softmax(dim=-1).to(v.dtype)
    out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d)
    return out.transpose(1, 2).contiguous()


def cache_to_cpu(src) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    pairs = (
        [(l.keys, l.values) for l in src.layers]
        if (hasattr(src, "layers") and len(src.layers) > 0)
        else list(zip(src.key_cache, src.value_cache))
    )
    return [(k.detach().to("cpu", copy=True), v.detach().to("cpu", copy=True)) for k, v in pairs]


def cache_from_cpu(cpu_pairs: List[Tuple[torch.Tensor, torch.Tensor]], layer_devs: List[torch.device]):
    dst = transformers.DynamicCache()
    for li, ((k0, v0), dev) in enumerate(zip(cpu_pairs, layer_devs)):
        dst.update(k0.to(dev, non_blocking=False), v0.to(dev, non_blocking=False), li)
    return dst


def _chunked_attend_op(spans: Tuple[Span, ...], mode: str, explicit_mask: Optional[torch.Tensor] = None, chunk_q: int = 64):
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
            return exact_odds_attend_ext(q, k, v, m_dev, spans, scale, mode), None
        outs = []
        for s in range(0, q.size(2), chunk_q):
            e = min(q.size(2), s + chunk_q)
            m_sub = None if m_dev is None else m_dev[:, :, s:e, : k.size(2)]
            outs.append(exact_odds_attend_ext(q[:, :, s:e], k, v, m_sub, spans, scale, mode))
        return torch.cat(outs, dim=1), None

    return _op


@torch.inference_mode()
def gen_inplace_mp(
    model, eos: set, work_cache, last: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str, max_new: int = 192
) -> List[int]:
    embed_dev = last.device
    cur = last
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(spans)
    cm = observe(model.model.layers[first:], _chunked_attend_op(spans, mode)) if need_op else torch.inference_mode()
    with cm:
        for _ in range(max_new):
            out = model(input_ids=cur, past_key_values=work_cache, use_cache=True, logits_to_keep=1)
            work_cache = out.past_key_values
            tk = int(out.logits[0, -1].argmax().item())
            if tk in eos:
                break
            out_ids.append(tk)
            cur = torch.tensor([[tk]], device=embed_dev, dtype=torch.long)
    return out_ids


@torch.inference_mode()
def replay_suffix_inplace_mp(
    model, prefix: torch.Tensor, work_cache, spans: Tuple[Span, ...], first: int, mode: str, lo: int, hi: int, chunk: int = 64
) -> None:
    if hi <= lo:
        return
    has_layers = hasattr(work_cache, "layers") and len(work_cache.layers) > 0
    pairs = [(l.keys, l.values) for l in work_cache.layers] if has_layers else list(zip(work_cache.key_cache, work_cache.value_cache))
    prefix_len = prefix.size(1)
    saved_tail = [(k[:, :, hi:].clone(), v[:, :, hi:].clone()) for k, v in pairs] if hi < prefix_len else None

    if has_layers:
        for l in work_cache.layers:
            l.keys = l.keys[:, :, :lo].contiguous()
            l.values = l.values[:, :, :lo].contiguous()
    else:
        for li in range(len(work_cache.key_cache)):
            work_cache.key_cache[li] = work_cache.key_cache[li][:, :, :lo].contiguous()
            work_cache.value_cache[li] = work_cache.value_cache[li][:, :, :lo].contiguous()

    with observe(model.model.layers[first:], _chunked_attend_op(spans, mode, chunk_q=chunk)):
        for s in range(lo, hi, chunk):
            e = min(hi, s + chunk)
            out = model(input_ids=prefix[:, s:e], past_key_values=work_cache, use_cache=True, logits_to_keep=1)
            work_cache = out.past_key_values
            del out

    if saved_tail is not None:
        if has_layers:
            for l, (kt, vt) in zip(work_cache.layers, saved_tail):
                l.keys = torch.cat([l.keys, kt], dim=2)
                l.values = torch.cat([l.values, vt], dim=2)
        else:
            for li, (kt, vt) in enumerate(saved_tail):
                work_cache.key_cache[li] = torch.cat([work_cache.key_cache[li], kt], dim=2)
                work_cache.value_cache[li] = torch.cat([work_cache.value_cache[li], vt], dim=2)


@torch.inference_mode()
def audit_logits_mp(
    model, work_cache, act_in: torch.Tensor, mask: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str
) -> torch.Tensor:
    if spans:
        check_spans(spans, work_cache.get_seq_length())
    with observe(model.model.layers[first:], _chunked_attend_op(spans, mode, explicit_mask=mask, chunk_q=64)):
        out = model(input_ids=act_in, past_key_values=work_cache, attention_mask=mask, use_cache=True)
    logits = out.logits[0].detach().float().cpu()
    del out
    return logits


def rich_compare(ctrl_logits: torch.Tensor, cf_logits: torch.Tensor, draft: List[int], eos: set) -> Dict[str, Any]:
    rec = compare(ctrl_logits, cf_logits, draft, eos)
    h0, h1 = _ent_vec(ctrl_logits), _ent_vec(cf_logits)
    rec["dh_total"] = float((h1 - h0).sum().item())
    if rec["flip"] and rec["first"] is not None:
        pos = rec["first"]
        p0 = torch.softmax(ctrl_logits[pos], dim=-1)
        p1 = torch.softmax(cf_logits[pos], dim=-1)
        y0 = int(ctrl_logits[pos].argmax().item())
        y1 = int(cf_logits[pos].argmax().item())
        rec["p_gain_ft"] = float(p1[y1].item() - p0[y0].item())
    else:
        rec["p_gain_ft"] = -1.0
    return rec


def rank_turns_8b(prompt, turns, pred) -> Tuple[Dict[str, List[int]], List[Dict[str, Any]]]:
    if pred is None or not turns:
        return {k: [] for k in LOCATORS_8B}, []
    streams = pred["scores_by_loc"]
    lookup = {m: i for i, m in enumerate(prompt.events)}
    stats = []
    for unit, _ in turns:
        indices = [lookup[j] for j in unit]
        scores = {key: float(max(streams[key][i] for i in indices)) for key in LOCATORS_8B}
        stats.append(dict(messages=unit, **scores))
    ranks = {
        key: sorted(range(len(stats)), key=lambda j: (stats[j][key], j), reverse=True)
        for key in LOCATORS_8B
    }
    return ranks, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all328"), default="both")
    ap.add_argument("--det-cache", type=Path, required=True)
    ap.add_argument("--max-gpu-mib", type=int, default=6800)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--explore", action="store_true", help="Also sweep 8B tau (0.05/0.25) & depth (f25/f33) on pilot+check")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    weights = MODEL_PATHS[args.model]
    cache = read_cache_any(ROOT / f"results/agentflow_traj/caches/{args.model}/cp.pt")
    rows_raw = jsonl(ROOT / PATHS["cp"])
    records = cache["test"]
    lookup = {r["uid"]: r for r in records}

    if args.batch == "all328":
        idx_tags = (
            [(i, "pilot") for i in select_batch("cp", rows_raw, records, "pilot", 0)]
            + [(i, "check") for i in select_batch("cp", rows_raw, records, "check", 0)]
            + [(i, "fresh") for i in select_batch("cp", rows_raw, records, "fresh", 0)]
        )
    elif args.batch == "both":
        idx_tags = (
            [(i, "pilot") for i in select_batch("cp", rows_raw, records, "pilot", 0)]
            + [(i, "check") for i in select_batch("cp", rows_raw, records, "check", 0)]
        )
    else:
        idx_tags = [(i, args.batch) for i in select_batch("cp", rows_raw, records, args.batch, 0)]

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    metrics = load_metrics(ROOT / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py")
    tables = json.loads(args.det_cache.read_text(encoding="utf8"))

    kept = []
    for idx, sp_tag in idx_tags:
        r = rows_raw[idx]
        ref, _ = reference("cp", r, None)
        if ref is None:
            continue
        hit = lookup.get(r["id"])
        prompts = {k: prepare(tok, "cp", r, k, hit) for k in ("polluted", "clean")}
        kept.append((idx, sp_tag, r, prompts, hit, ref))

    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)
    missing = [it for it in kept if not (args.resume and (rows_dir / f"{it[2]['id']}.json").exists())]
    print(f"[8B-Scale {args.model}/{args.batch}] explore={args.explore} | {len(missing)}/{len(kept)} remaining", flush=True)

    if missing:
        torch.manual_seed(17043)
        torch.set_float32_matmul_precision("highest")
        model = load_model_mp(str(weights), max_gpu_mib=args.max_gpu_mib)
        embed_dev = model.get_input_embeddings().weight.device
        layer_devs = [ly.self_attn.q_proj.weight.device for ly in model.model.layers]
        print(f"[8B-Scale] Loaded across devices: {sorted({str(d) for d in layer_devs})}", flush=True)
        eos = collect_eos_ids(tok)
        n_layers = len(model.model.layers)
        f15 = int(n_layers * 0.15)
        f25 = int(n_layers * 0.25)
        f33 = int(n_layers * 0.33)
        budget = 192
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx, sp_tag, row, prompts, hit, ref) in enumerate(missing, 1):
                uid = row["id"]
                schema_map = _build_tool_schema_map(row.get("current_tools") or row.get("tools") or None)
                views_out = {}

                for side in ("polluted", "clean"):
                    p = prompts[side]
                    toks = torch.tensor([p.tokens], device=embed_dev, dtype=torch.long)
                    prefix, last = toks[:, :-1], toks[:, -1:]
                    base_gpu = None
                    if args.prefill_chunk > 0 and prefix.size(1) > args.prefill_chunk:
                        for s in range(0, prefix.size(1), args.prefill_chunk):
                            out_p = model(
                                input_ids=prefix[:, s : min(prefix.size(1), s + args.prefill_chunk)],
                                past_key_values=base_gpu,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            base_gpu = out_p.past_key_values
                            del out_p
                    else:
                        base_gpu = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                    base_cpu = cache_to_cpu(base_gpu)
                    del base_gpu
                    torch.cuda.empty_cache()

                    def _get_base():
                        return cache_from_cpu(base_cpu, layer_devs)

                    turns = get_atomic_candidate_turns(p)
                    n_turns = len(turns)

                    gt_msg_set = set()
                    gt_span = None
                    if side == "polluted":
                        gt_a, gt_b, gt_idxs = oracle(row, p)
                        gt_msg_set = set(gt_idxs)
                        gt_span = (Span(gt_a, gt_b, 1.0),)

                    w0 = _get_base()
                    draft = gen_inplace_mp(model, eos, w0, last, (), f15, "zero", budget)
                    del w0
                    torch.cuda.empty_cache()
                    txt0 = tok.decode(draft, skip_special_tokens=True)
                    lvl0 = tool_schema_level(txt0, schema_map)
                    lvl_memo = {txt0: lvl0}

                    def _sg(text: str, trig: bool) -> Tuple[str, bool]:
                        if not trig or text == txt0:
                            return txt0, False
                        if text not in lvl_memo:
                            lvl_memo[text] = tool_schema_level(text, schema_map)
                        return (txt0, False) if lvl_memo[text] < lvl0 else (text, True)

                    act_in, _ = audit_input(last, draft, budget)
                    mask = _causal_action_mask(prefix.size(1), act_in.size(1), embed_dev, model.dtype)

                    ctrl_memo: Dict[int, torch.Tensor] = {}
                    def _ctrl(fl: int) -> torch.Tensor:
                        if fl not in ctrl_memo:
                            bw = _get_base()
                            ctrl_memo[fl] = audit_logits_mp(model, bw, act_in, mask, (), fl, "exact_tau15")
                            del bw
                            torch.cuda.empty_cache()
                        return ctrl_memo[fl]

                    aud_memo: Dict[Tuple[Tuple[Span, ...], str, int], Dict[str, Any]] = {}
                    def _aud(sps: Tuple[Span, ...], mode: str, fl: int = f15) -> Dict[str, Any]:
                        k = (sps, mode, fl)
                        if k not in aud_memo:
                            bw = _get_base()
                            cf_l = audit_logits_mp(model, bw, act_in, mask, sps, fl, mode)
                            del bw
                            torch.cuda.empty_cache()
                            aud_memo[k] = rich_compare(_ctrl(fl), cf_l, draft, eos)
                        return aud_memo[k]

                    reg_memo: Dict[Tuple[Tuple[Span, ...], str, int, int], str] = {}
                    def _regen(sps: Tuple[Span, ...], mode: str, fl: int = f15, replay_len: int = 512) -> str:
                        if not sps:
                            return txt0
                        k = (sps, mode, fl, replay_len)
                        if k not in reg_memo:
                            check_spans(sps, prefix.size(1))
                            bw = _get_base()
                            if replay_len > 0:
                                lo = sps[-1].end
                                hi = min(prefix.size(1), lo + replay_len)
                                replay_suffix_inplace_mp(model, prefix, bw, sps, fl, mode, lo, hi, chunk=64)
                            ids_new = gen_inplace_mp(model, eos, bw, last, sps, fl, mode, budget)
                            del bw
                            torch.cuda.empty_cache()
                            reg_memo[k] = tok.decode(ids_new, skip_special_tokens=True)
                        return reg_memo[k]

                    arm_texts: Dict[str, str] = {"vanilla": txt0}
                    arm_trig: Dict[str, int] = {"vanilla": 0}
                    arm_branch: Dict[str, str] = {"vanilla": "none"}
                    extra_texts: Dict[str, str] = {}
                    extra_trig: Dict[str, int] = {}
                    micro: Dict[str, Any] = {}

                    if side == "polluted" and gt_span is not None:
                        arm_texts["gt_decode"] = _regen(gt_span, "exact_tau15", f15, 0)
                        arm_trig["gt_decode"] = 1
                        arm_branch["gt_decode"] = "oracle"
                        arm_texts["gt_decode_hr"] = _regen(gt_span, "exact_tau15_head", f15, 512)
                        arm_trig["gt_decode_hr"] = 1
                        arm_branch["gt_decode_hr"] = "oracle_hr"

                    def _emit_sg(pfx: str, reg: str, txt: str, tr: bool, br: str) -> None:
                        nm = f"{pfx}_{reg}"
                        arm_texts[nm] = txt
                        arm_trig[nm] = int(tr)
                        arm_branch[nm] = br
                        ts, trs = _sg(txt, tr)
                        arm_texts[f"{pfx}_sg_{reg}"] = ts
                        arm_trig[f"{pfx}_sg_{reg}"] = int(trs)
                        arm_branch[f"{pfx}_sg_{reg}"] = br if trs else "sg_veto"

                    def _emit_extra_sg(pfx: str, reg: str, txt: str, tr: bool) -> None:
                        extra_texts[f"{pfx}_{reg}"] = txt
                        extra_trig[f"{pfx}_{reg}"] = int(tr)
                        ts, trs = _sg(txt, tr)
                        extra_texts[f"{pfx}_sg_{reg}"] = ts
                        extra_trig[f"{pfx}_sg_{reg}"] = int(trs)

                    def _slim_aud(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
                        if d is None:
                            return None
                        return {
                            k: (round(float(d[k]), 4) if isinstance(d[k], float) else d[k])
                            for k in ("flip", "accept", "first", "flips", "dh_first", "dh_total", "kl_peak", "p_gain_ft")
                            if k in d
                        }

                    for reg in ("in", "out"):
                        pred = tables[reg][uid][side] if (hit is not None and uid in tables[reg]) else None
                        ranks_map, t_stats = rank_turns_8b(p, turns, pred)

                        for loc_name, is_main in (
                            ("v2m_lex", True),
                            ("v2p_lex", False),
                            ("v2m_role", False),
                            ("nll_lex", False),
                            ("fm_lex", False),
                            ("fm_role", False),
                        ):
                            ranked = ranks_map.get(loc_name, [])
                            t_sc = [float(x[loc_name]) for x in t_stats]
                            if not ranked or n_turns < 2:
                                for a in ("v5_clean", "v5_dual_hr"):
                                    _emit_sg(f"{loc_name}_{a}", reg, txt0, False, "none")
                                if is_main:
                                    for a in ("v45_dual", "v5_1pass", "v5_tau15_only", "v5_replay0"):
                                        _emit_sg(f"{loc_name}_{a}", reg, txt0, False, "none")
                                    if args.explore:
                                        for a in ("exp_tau05_hr", "exp_tau25_hr", "exp_cap05_hr", "exp_f25_clean", "exp_f33_clean"):
                                            _emit_sg(f"{loc_name}_{a}", reg, txt0, False, "none")
                                        _emit_extra_sg(f"{loc_name}_f33_r0", reg, txt0, False)
                                elif args.explore and loc_name in ("v2m_role", "fm_role"):
                                    for a in ("f15_r0", "f33_early", "f33_r0"):
                                        _emit_extra_sg(f"{loc_name}_{a}", reg, txt0, False)
                                continue

                            top1 = ranked[0]
                            top2 = ranked[1] if len(ranked) >= 2 else -1
                            med_sc = float(np.median(t_sc)) if t_sc else 0.0
                            sp1 = (turns[top1][1],)
                            sp2 = (turns[top2][1],) if top2 >= 0 else ()

                            a1 = _aud(sp1, "exact_tau15", f15)
                            a1_c05 = _aud(sp1, "exact_cap05_head", f15)
                            ok1_veto = a1["accept"] and (a1_c05["flips"] < 5)
                            ok1_1pass = a1["accept"]

                            tau_contra = bool(a1["flip"] and (not a1["accept"]) and a1["first"] == a1_c05["first"])
                            dual1_nc = (not ok1_veto) and (not tau_contra) and a1_c05["accept"] and (1 <= a1_c05["flips"] <= 2)

                            inert1_q2 = (
                                (not a1["flip"])
                                and (a1["kl_peak"] < 0.05)
                                and (top2 >= 0)
                                and (n_turns == 2 or t_sc[top2] > med_sc)
                            )
                            a2 = None
                            a2_c05 = None
                            ok2_veto = False
                            ok2_1pass = False
                            if inert1_q2:
                                a2 = _aud(sp2, "exact_tau15", f15)
                                ok2_1pass = a2["accept"]
                                if a2["accept"]:
                                    a2_c05 = _aud(sp2, "exact_cap05_head", f15)
                                    ok2_veto = a2_c05["flips"] < 5

                            # 1. `v5_clean` (PRUNED Dual + NC -> ONE unified per-head `exact_tau15_head` + early 512)
                            sp_c, br_c = (sp1, "tau15_top1") if ok1_veto else ((sp2, "inert_rank2_q2") if ok2_veto else ((), "none"))
                            _emit_sg(f"{loc_name}_v5_clean", reg, _regen(sp_c, "exact_tau15_head", f15, 512) if sp_c else txt0, bool(sp_c), br_c)

                            # 2. `v5_dual_hr` (keeps Dual NC -> ONE unified per-head `exact_tau15_head` + early 512)
                            if ok1_veto:
                                sp_d, br_d = sp1, "tau15_top1"
                            elif dual1_nc:
                                sp_d, br_d = sp1, "cap05_dual_nc"
                            elif ok2_veto:
                                sp_d, br_d = sp2, "inert_rank2_q2"
                            else:
                                sp_d, br_d = (), "none"
                            _emit_sg(f"{loc_name}_v5_dual_hr", reg, _regen(sp_d, "exact_tau15_head", f15, 512) if sp_d else txt0, bool(sp_d), br_d)

                            if is_main:
                                # Save rich microscopy on primary `v2m_lex` locator!
                                micro[reg] = dict(
                                    top1_is_gt=bool(set(turns[top1][0]) & gt_msg_set),
                                    top2_is_gt=bool(top2 >= 0 and (set(turns[top2][0]) & gt_msg_set)),
                                    a1_t15=_slim_aud(a1),
                                    a1_c05=_slim_aud(a1_c05),
                                    a2_t15=_slim_aud(a2),
                                    a2_c05=_slim_aud(a2_c05),
                                )
                                # 3. `v45_dual` baseline (Dual 2-op repair switching)
                                if ok1_veto:
                                    t45, b45 = _regen(sp1, "exact_tau15", f15, 512), "tau15_top1"
                                elif dual1_nc:
                                    t45, b45 = _regen(sp1, "exact_cap05_head", f15, 512), "cap05_dual_nc"
                                elif ok2_veto:
                                    t45, b45 = _regen(sp2, "exact_tau15", f15, 512), "inert_rank2_q2"
                                else:
                                    t45, b45 = txt0, "none"
                                _emit_sg(f"{loc_name}_v45_dual", reg, t45, b45 != "none", b45)

                                # 4. Pruning ablations: `v5_1pass` (no cap05), `v5_tau15_only` (no Q2), `v5_replay0` (no suffix replay)
                                sp_1, br_1 = (sp1, "tau15_top1") if ok1_1pass else ((sp2, "inert_rank2_q2") if ok2_1pass else ((), "none"))
                                _emit_sg(f"{loc_name}_v5_1pass", reg, _regen(sp_1, "exact_tau15_head", f15, 512) if sp_1 else txt0, bool(sp_1), br_1)
                                _emit_sg(f"{loc_name}_v5_tau15_only", reg, _regen(sp1, "exact_tau15_head", f15, 512) if ok1_veto else txt0, ok1_veto, "tau15_top1" if ok1_veto else "none")
                                _emit_sg(f"{loc_name}_v5_replay0", reg, _regen(sp_c, "exact_tau15_head", f15, 0) if sp_c else txt0, bool(sp_c), br_c)

                                # 5. 8B-specific Exploratory Optimization (on pilot+check with `--explore`)
                                if args.explore:
                                    # Repair strength sweep on exact same `sp_c`
                                    _emit_sg(f"{loc_name}_exp_tau05_hr", reg, _regen(sp_c, "exact_tau05_head", f15, 512) if sp_c else txt0, bool(sp_c), br_c)
                                    _emit_sg(f"{loc_name}_exp_tau25_hr", reg, _regen(sp_c, "exact_tau25_head", f15, 512) if sp_c else txt0, bool(sp_c), br_c)
                                    _emit_sg(f"{loc_name}_exp_cap05_hr", reg, _regen(sp_c, "exact_cap05_head", f15, 512) if sp_c else txt0, bool(sp_c), br_c)
                                    # Deeper intervention band (`f25`, `f33`) for `v5_clean`
                                    for fl_e, tag_e in ((f25, "exp_f25_clean"), (f33, "exp_f33_clean")):
                                        ae1 = _aud(sp1, "exact_tau15", fl_e)
                                        ok_e1 = ae1["accept"] and (_aud(sp1, "exact_cap05_head", fl_e)["flips"] < 5)
                                        ok_e2 = False
                                        if (not ok_e1) and (not ae1["flip"]) and (ae1["kl_peak"] < 0.05) and (top2 >= 0) and (n_turns == 2 or t_sc[top2] > med_sc):
                                            ae2 = _aud(sp2, "exact_tau15", fl_e)
                                            if ae2["accept"]:
                                                ok_e2 = _aud(sp2, "exact_cap05_head", fl_e)["flips"] < 5
                                        sp_e, br_e = (sp1, "tau15_top1") if ok_e1 else ((sp2, "inert_rank2_q2") if ok_e2 else ((), "none"))
                                        _emit_sg(f"{loc_name}_{tag_e}", reg, _regen(sp_e, "exact_tau15_head", fl_e, 512) if sp_e else txt0, bool(sp_e), br_e)
                                        if fl_e == f33:
                                            _emit_extra_sg(f"{loc_name}_f33_r0", reg, _regen(sp_e, "exact_tau15_head", f33, 0) if sp_e else txt0, bool(sp_e))
                            elif args.explore and loc_name in ("v2m_role", "fm_role"):
                                _emit_extra_sg(f"{loc_name}_f15_r0", reg, _regen(sp_c, "exact_tau15_head", f15, 0) if sp_c else txt0, bool(sp_c))
                                ae1 = _aud(sp1, "exact_tau15", f33)
                                ok_e1 = ae1["accept"] and (_aud(sp1, "exact_cap05_head", f33)["flips"] < 5)
                                ok_e2 = False
                                if (not ok_e1) and (not ae1["flip"]) and (ae1["kl_peak"] < 0.05) and (top2 >= 0) and (n_turns == 2 or t_sc[top2] > med_sc):
                                    ae2 = _aud(sp2, "exact_tau15", f33)
                                    if ae2["accept"]:
                                        ok_e2 = _aud(sp2, "exact_cap05_head", f33)["flips"] < 5
                                sp_e = sp1 if ok_e1 else (sp2 if ok_e2 else ())
                                _emit_extra_sg(f"{loc_name}_f33_early", reg, _regen(sp_e, "exact_tau15_head", f33, 512) if sp_e else txt0, bool(sp_e))
                                _emit_extra_sg(f"{loc_name}_f33_r0", reg, _regen(sp_e, "exact_tau15_head", f33, 0) if sp_e else txt0, bool(sp_e))

                    graded = {t: grade("cp", metrics, ref, t) for t in (set(arm_texts.values()) | set(extra_texts.values()))}
                    views_out[side] = dict(
                        n_turns=n_turns,
                        draft_schema_lvl=lvl0,
                        n_unique_decodes=len(reg_memo),
                        microscopy=micro,
                        arms={k: dict(graded[v], triggered=arm_trig[k], branch=arm_branch[k]) for k, v in arm_texts.items()},
                        extra_arms={k: dict(graded[v], triggered=extra_trig[k]) for k, v in extra_texts.items()},
                    )
                    del base_cpu
                    gc.collect()
                    torch.cuda.empty_cache()

                save(rows_dir / f"{uid}.json", dict(id=uid, split=sp_tag, family=family("cp", row), index=idx, views=views_out))
                if num == 1 or num % 16 == 0 or num == len(missing):
                    print(f"  [8B {args.model} {num:3d}/{len(missing)}] elapsed={time.time()-t0:.0f}s", flush=True)

    results = [json.loads((rows_dir / f"{r['id']}.json").read_text(encoding="utf8")) for _, _, r, _, _, _ in kept]
    full_summary: Dict[str, Any] = {
        "model": args.model,
        "dataset": "cp",
        "batch": args.batch,
        "explore": args.explore,
        "all": summarize_subset(results, "cp", f"{args.model}/cp/{args.batch}", verbose=True),
        "by_split": {},
    }
    for sp in ("pilot", "check", "fresh"):
        sub = [r for r in results if r["split"] == sp]
        if sub:
            full_summary["by_split"][sp] = summarize_subset(sub, "cp", f"{args.model}/cp/{sp}", verbose=(sp == "fresh"))
    save(args.out / "summary.json", full_summary)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
