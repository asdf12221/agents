#!/usr/bin/env python3
"""ThermoLoop v6 Pure: De-Tricked, De-Redundant First-Principles Agent Context Repair.

Systematically replaces every dataset-smelling heuristic and redundant operation in `v5 Clean`
with principled, parameter-free, unified mechanisms and tests them head-to-head under strict
zero-peeking protocol (`pilot+check` discovery across all 5 models -> locked blind `fresh`
verification + external `BFCL / IPI`):

  Eliminated Tricks & Redundancies vs `v5 Clean`:
    1. PRUNED `early 512` suffix KV replay (arbitrary `512` token budget, ~60 LOC chunked KV
       mutation, ~3x slower repair) AND PRUNED dead RoPE `MultiSpanBank` key rotation.
    2. PRUNED 2nd-operator `exact_cap05_head` cascade veto (2nd forward pass, 2nd operator,
       arbitrary `0.05` cap & magic integer `< 5`) -> replaced by ZERO-hyperparameter
       Single-Pass Sequence Thermodynamics computed directly from the single audit pass:
         - `kl_dh`      : `flip & (dH_first <= 0) & (sum_t KL_t * dH_t <= 0)`
         - `kl_dh_only` : `flip & (sum_t KL_t * dH_t <= 0)` (single scalar law!)
         - `seq_dh`     : `flip & (dH_first <= 0) & (mean_t dH_t <= 0)`
         - `post_dh`    : `flip & (dH_first <= 0) & (mean_{t>=first} dH_t <= 0)`
         - `flip_dh`    : `flip & (dH_first <= 0) & (mean_{t in flips} dH_t <= 0)`
         - `max_dh0`    : `flip & all(dH_t <= 0 for t in flips)`
    3. UNIFIED Audit & Repair into ONE SINGLE zero-RoPE attention operator:
         - `uni_head` : `exact_tau15_head` for BOTH single-pass audit AND decode-only repair
         - `uni_mean` : `exact_tau15` for BOTH single-pass audit AND decode-only repair
         - (Control) `asym`: `exact_tau15` audit -> `exact_tau15_head` repair
    4. PRUNED `Q2` 3-clause ad-hoc fallback (`kl_peak < 0.05`, `n_turns == 2` special case,
       `S > median`, hardcoded `n_turns >= 2` block) -> replaced by clean Causal-First Top-2:
         - `k2_pure`       : if Top-1 is causally inactive (`not flip`), check Top-2; stop at
                             the first causally active turn (works for `n_turns >= 1`, ZERO thresholds!)
         - `k2_above_mean` : same, requiring `S(T_2) > mean(S)`
         - `k1`            : Top-1 only
    5. TESTED clean structural depth bands: `f00` (`0`, ZERO layer cutoff), `f25` (`L // 4`,
       exact first-quarter syntax band), and `f15` (`int(0.15 * L)` legacy control).
    6. EVALUATED pure single-model structural `fm_role` (ZERO `DepthNLL`, ZERO `lex_overlap`)
       and `v2m_role` (ZERO `lex_overlap`) vs `v2m_lex` control, BOTH Pure Mechanism (NO
       `SchemaGuard`) AND `+ SchemaGuard`!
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

from experiments.c8_d5.bench_8b_locator import read_cache_any
from experiments.c8_d5.cohort import (
    PATHS,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    prepare,
    reference,
)
from experiments.c8_d5.extract_cache_mp import load_model_mp
from experiments.c8_d5.fork_audit import audit_input
from experiments.c8_d5.report import effect
from experiments.c8_d5.run_thermoloop import _causal_action_mask, _ent_vec, _kl_vec, get_atomic_candidate_turns
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch
from experiments.c8_d5.run_thermoloop_v45_dual import (
    _build_tool_schema_map,
    cache_clone_to,
    tool_schema_level,
)
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import group_dot_fast
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save

MODEL_PATHS: Dict[str, Path] = {
    "qwen3_1.7b": ROOT / "models/Qwen3-1.7B",
    "qwen3_4b": ROOT / "models/Qwen3-4B",
    "qwen3_8b": ROOT / "models/Qwen3-8B",
    "llama32_3b": Path.home() / "icml2027/models/Llama-3.2-3B-Instruct",
    "llama31_8b": Path.home() / "icml2027/models/Llama-3.1-8B-Instruct",
}


def exact_odds_attend_v6(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_mask: Optional[torch.Tensor],
    spans: Sequence[Span],
    scale: float,
    mode: str,
) -> torch.Tensor:
    """Zero-RoPE exact closed-form monotone log-odds attention suppression."""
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
        "exact_tau20": 0.20,
        "exact_tau20_head": 0.20,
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


def compare_v6(control: torch.Tensor, changed: torch.Tensor, draft: List[int], eos: set) -> Dict[str, Any]:
    """Single-pass sequence-level counterfactual thermodynamic audit (ZERO magic constants!)."""
    if control.shape != changed.shape or len(control) not in (len(draft), len(draft) + 1):
        raise ValueError("unaligned draft logits")
    y0 = control.argmax(-1).tolist()
    y1 = changed.argmax(-1).tolist()
    h0, h1 = _ent_vec(control), _ent_vec(changed)
    kl = _kl_vec(control, changed)
    if not all(torch.isfinite(t).all() for t in (kl, h0, h1)):
        raise ValueError("nonfinite audit statistics")
    mismatch = next(
        (i for i, token in enumerate(y0) if (token != draft[i] if i < len(draft) else token not in eos)),
        None,
    )
    flips = [i for i, (x, y) in enumerate(zip(y0, y1)) if x != y and not (x in eos and y in eos)]
    first = flips[0] if flips else None
    peak = int(kl.argmax())
    valid = first is not None and (mismatch is None or mismatch > first)
    dh_vec = h1 - h0
    dh_first = float(dh_vec[first]) if first is not None else None
    dh_seq = float(dh_vec.mean())
    dh_post = float(dh_vec[first:].mean()) if first is not None else None
    dh_flips = float(dh_vec[flips].mean()) if flips else 0.0
    dh_max_flip = float(dh_vec[flips].max()) if flips else 0.0
    dh_kl = float((kl * dh_vec).sum())
    dh_kl_post = float((kl[first:] * dh_vec[first:]).sum()) if first is not None else None
    return dict(
        steps=len(control),
        mismatch=mismatch,
        flips=len(flips),
        first=first,
        kl_peak=float(kl[peak]),
        dh_first=dh_first,
        dh_seq=dh_seq,
        dh_post=dh_post,
        dh_flips=dh_flips,
        dh_max_flip=dh_max_flip,
        dh_kl=dh_kl,
        dh_kl_post=dh_kl_post,
        flip=valid,
        # Zero-parameter thermodynamic acceptance predicates from ONE pass:
        ok_first=bool(valid and dh_first <= 0.0),
        ok_kl_dh=bool(valid and dh_first <= 0.0 and dh_kl <= 0.0),
        ok_kl_only=bool(valid and dh_kl <= 0.0),
        ok_kl_post=bool(valid and dh_first <= 0.0 and dh_kl_post <= 0.0),
        ok_seq_dh=bool(valid and dh_first <= 0.0 and dh_seq <= 0.0),
        ok_post_dh=bool(valid and dh_first <= 0.0 and dh_post <= 0.0),
        ok_flip_dh=bool(valid and dh_first <= 0.0 and dh_flips <= 0.0),
        ok_max_dh0=bool(valid and dh_max_flip <= 0.0),
    )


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


def _chunked_attend_op(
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
            return exact_odds_attend_v6(q, k, v, m_dev, spans, scale, mode), None
        outs = []
        for s in range(0, q.size(2), chunk_q):
            e = min(q.size(2), s + chunk_q)
            m_sub = None if m_dev is None else m_dev[:, :, s:e, : k.size(2)]
            outs.append(exact_odds_attend_v6(q[:, :, s:e], k, v, m_sub, spans, scale, mode))
        return torch.cat(outs, dim=1), None

    return _op


@torch.inference_mode()
def audit_logits_v6(
    model, work_cache, act_in: torch.Tensor, mask: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str
) -> torch.Tensor:
    if spans:
        check_spans(spans, work_cache.get_seq_length())
    in_dev = model.get_input_embeddings().weight.device
    op = _chunked_attend_op(spans, mode, explicit_mask=mask, chunk_q=64)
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
def generate_ids_v6(
    model, eos: set, work_cache, last: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str, max_new: int = 192
) -> List[int]:
    """Pure decode-only greedy generation (ZERO suffix KV replay, ZERO RoPE rotation)."""
    in_dev = model.get_input_embeddings().weight.device
    cur = last.to(in_dev)
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(spans)
    cm = observe(model.model.layers[first:], _chunked_attend_op(spans, mode, None, 64)) if need_op else torch.inference_mode()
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


def summarize_v6(results: List[Dict[str, Any]], tag: str, compute_ci: bool = False) -> Dict[str, Any]:
    arm_names = list(results[0]["views"]["clean"]["arms"].keys())
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    induced = c0 * (1 - p0)
    comb0 = (p0 + c0) / 2.0
    out: Dict[str, Any] = {
        "tag": tag,
        "n": len(results),
        "families": len({r["family"] for r in results}),
        "induced_n": int(induced.sum()),
        "arms": {},
    }
    for aname in arm_names:
        p = np.array([int(r["views"]["polluted"]["arms"][aname]["ok"]) for r in results], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname]["ok"]) for r in results], dtype=int)
        comb = (p + c) / 2.0
        dpp = round(float((comb - comb0).mean() * 100.0), 2)
        ci = None
        if compute_ci:
            eff = effect(results, comb - comb0)
            ci = [round(eff["ci_lo"], 2), round(eff["ci_hi"], 2)] if eff["ci_lo"] is not None else None
        out["arms"][aname] = dict(
            poll_ok=int(p.sum()),
            clean_ok=int(c.sum()),
            both_ok=int((p * c).sum()),
            combined_acc=round(float(comb.mean()), 4),
            rescue=int(((1 - p0) * p).sum()),
            harm=int((p0 * (1 - p)).sum()),
            clean_harm=int((c0 * (1 - c)).sum()),
            clean_rescue=int(((1 - c0) * c).sum()),
            induced_rescued=int((induced * p).sum()),
            poll_trig=round(float(np.mean([r["views"]["polluted"]["arms"][aname]["triggered"] for r in results])), 4),
            clean_trig=round(float(np.mean([r["views"]["clean"]["arms"][aname]["triggered"] for r in results])), 4),
            delta_comb_pp=dpp,
            ci_comb_pp=ci,
        )
    return out


def rank_turns_from_pred(prompt, turns, pred, loc_names: Sequence[str]) -> Tuple[Dict[str, List[int]], Dict[str, List[float]]]:
    if pred is None or not turns:
        return {k: [] for k in loc_names}, {k: [] for k in loc_names}
    streams = pred["scores_by_loc"]
    lookup = {m: i for i, m in enumerate(prompt.events)}
    ranks: Dict[str, List[int]] = {}
    scores: Dict[str, List[float]] = {}
    for k in loc_names:
        if k not in streams:
            continue
        sc = [float(max(streams[k][lookup[j]] for j in unit)) for unit, _ in turns]
        scores[k] = sc
        ranks[k] = sorted(range(len(sc)), key=lambda j: (sc[j], j), reverse=True)
    return ranks, scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all328", "all"), default="both")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in", "out"])
    ap.add_argument("--det-cache", type=Path, required=True, help="Cached Stage 1 scores JSON")
    ap.add_argument("--max-gpu-mib", type=int, default=0, help=">0 enables balanced multi-GPU bf16 sharding")
    ap.add_argument("--cpu-base", action="store_true", help="Offload base KV cache to CPU (for tight 1-GPU VRAM like 4B)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--explore", action="store_true", help="Full de-tricking matrix (f00/f15/f25, all thermodynamic laws)")
    ap.add_argument("--locked-gate", type=str, default="ok_kl_dh", help="Locked gate predicate when not --explore")
    ap.add_argument("--locked-depth", choices=("f00", "f15", "f25"), default="f15")
    ap.add_argument("--locked-op", choices=("uni_head", "uni_mean", "asym"), default="uni_head")
    ap.add_argument("--locked-tau", choices=("15", "20"), default="15")
    ap.add_argument("--locked-k2", choices=("k2_pure", "k2_above_mean", "k1"), default="k2_pure")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--bfcl",
        type=Path,
        default=Path.home() / "icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    ds = args.dataset
    weights = MODEL_PATHS[args.model]
    cache_path = root / "results/agentflow_traj/caches" / args.model / f"{ds}.pt"
    bank_ds = read_cache_any(cache_path)
    rows = jsonl(root / PATHS[ds])
    records = bank_ds["test"]
    lookup = {r["uid"]: r for r in records}

    if args.batch in ("both", "all328"):
        if ds != "cp":
            raise ValueError(f"{args.batch} is for CP only")
        idx_tags = (
            [(i, "pilot") for i in select_batch("cp", rows, records, "pilot", 0)]
            + [(i, "check") for i in select_batch("cp", rows, records, "check", 0)]
        )
        if args.batch == "all328":
            idx_tags += [(i, "fresh") for i in select_batch("cp", rows, records, "fresh", 0)]
        if args.limit:
            idx_tags = idx_tags[: args.limit]
    else:
        idx_tags = [(i, args.batch) for i in select_batch(ds, rows, records, args.batch, args.limit)]

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    metrics = load_metrics(root / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py") if ds == "cp" else None

    kept = []
    for idx, sp_tag in idx_tags:
        r = rows[idx]
        ref, _ = reference(ds, r, refs)
        if ref is None:
            continue
        hit = lookup.get(r["id"])
        prompts = {k: prepare(tok, ds, r, k, hit) for k in ("polluted", "clean")}
        kept.append((idx, sp_tag, r, prompts, hit, ref))
    print(f"[V6-Pure] {args.model}/{ds}/{args.batch}: {len(kept)} pairs (explore={args.explore})", flush=True)

    tables = json.loads(args.det_cache.read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)

    missing_kept = [item for item in kept if not (args.resume and (rows_dir / f"{item[2]['id']}.json").exists())]
    print(f"[V6-Pure] Remaining rows: {len(missing_kept)}/{len(kept)}", flush=True)

    if missing_kept:
        torch.manual_seed(17043)
        torch.set_float32_matmul_precision("highest")
        if args.max_gpu_mib > 0:
            model = load_model_mp(weights, max_gpu_mib=args.max_gpu_mib)
            layer_devs = [next(layer.parameters()).device for layer in model.model.layers]
            in_dev = model.get_input_embeddings().weight.device
        else:
            model = (
                transformers.AutoModelForCausalLM.from_pretrained(
                    weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
                )
                .to(args.device)
                .eval()
            )
            in_dev = torch.device(args.device)
            layer_devs = [in_dev] * len(model.model.layers)

        eos = collect_eos_ids(tok)
        n_layers = len(model.model.layers)
        depths = {"f00": 0, "f15": int(n_layers * 0.15), "f25": n_layers // 4}
        budget = 192
        t0 = time.time()
        print(f"[V6-Pure] Loaded {args.model} ({n_layers}L) depths={depths} devices={sorted(set(str(d) for d in layer_devs))}", flush=True)

        locs_eval = ("v2m_lex", "v2m_role", "fm_role")

        with torch.inference_mode():
            for num, (idx, sp_tag, row, prompts, hit, ref) in enumerate(missing_kept, 1):
                uid = row["id"]
                tools = row.get("current_tools") or row.get("tools") or None
                schema_map = _build_tool_schema_map(tools)
                views_out = {}

                for side in ("polluted", "clean"):
                    p = prompts[side]
                    toks = torch.tensor([p.tokens], device=in_dev, dtype=torch.long)
                    prefix, last = toks[:, :-1], toks[:, -1:]
                    if args.prefill_chunk > 0 and prefix.size(1) > args.prefill_chunk:
                        base_gpu = None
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

                    use_cpu_kv = (args.max_gpu_mib > 0) or args.cpu_base
                    if use_cpu_kv:
                        base_cpu = cache_to_cpu(base_gpu)
                        del base_gpu
                        torch.cuda.empty_cache()

                        def _new_work():
                            return cache_from_cpu(base_cpu, layer_devs)
                    else:
                        base_store = base_gpu

                        def _new_work():
                            return cache_clone_to(base_store, in_dev)

                    turns = get_atomic_candidate_turns(p)
                    n_turns = len(turns)

                    work0 = _new_work()
                    draft = generate_ids_v6(model, eos, work0, last, (), depths["f15"], "zero", max_new=budget)
                    del work0
                    txt0 = tok.decode(draft, skip_special_tokens=True)
                    lvl0 = tool_schema_level(txt0, schema_map)

                    act_in, _ = audit_input(last.cpu(), draft, budget)
                    mask = _causal_action_mask(prefix.size(1), act_in.size(1), torch.device("cpu"), torch.bfloat16)

                    ctrl_memo: Dict[int, torch.Tensor] = {}
                    audit_memo: Dict[Tuple[Tuple[Span, ...], str, int], Dict[str, Any]] = {}
                    regen_memo: Dict[Tuple[Tuple[Span, ...], str, int], str] = {}
                    lvl_memo: Dict[str, int] = {txt0: lvl0}

                    def _ctrl(fl: int) -> torch.Tensor:
                        if fl not in ctrl_memo:
                            bw = _new_work()
                            ctrl_memo[fl] = audit_logits_v6(model, bw, act_in, mask, (), fl, "exact_tau15_head")
                            del bw
                        return ctrl_memo[fl]

                    def _sg(text: str, trig: bool) -> Tuple[str, bool]:
                        if not trig or text == txt0:
                            return txt0, False
                        if text not in lvl_memo:
                            lvl_memo[text] = tool_schema_level(text, schema_map)
                        return (txt0, False) if lvl_memo[text] < lvl0 else (text, True)

                    def _audit(sps: Tuple[Span, ...], mode: str, fl: int) -> Dict[str, Any]:
                        key = (sps, mode, fl)
                        if key not in audit_memo:
                            bw = _new_work()
                            cf_logits = audit_logits_v6(model, bw, act_in, mask, sps, fl, mode)
                            del bw
                            audit_memo[key] = compare_v6(_ctrl(fl), cf_logits, draft, eos)
                        return audit_memo[key]

                    def _regen(sps: Tuple[Span, ...], mode: str, fl: int) -> str:
                        if not sps:
                            return txt0
                        key = (sps, mode, fl)
                        if key not in regen_memo:
                            check_spans(sps, prefix.size(1))
                            work = _new_work()
                            ids_new = generate_ids_v6(model, eos, work, last, sps, fl, mode, max_new=budget)
                            del work
                            regen_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                        return regen_memo[key]

                    arm_texts: Dict[str, str] = {"vanilla": txt0}
                    arm_trig: Dict[str, int] = {"vanilla": 0}
                    arm_branch: Dict[str, str] = {"vanilla": "none"}

                    def _emit(prefix_nm: str, reg: str, sps: Tuple[Span, ...], rep_mode: str, fl: int, br: str) -> None:
                        text = _regen(sps, rep_mode, fl) if sps else txt0
                        trig = bool(sps)
                        nm = f"{prefix_nm}_{reg}"
                        arm_texts[nm] = text
                        arm_trig[nm] = int(trig)
                        arm_branch[nm] = br
                        ts, trs = _sg(text, trig)
                        arm_texts[f"{prefix_nm}_sg_{reg}"] = ts
                        arm_trig[f"{prefix_nm}_sg_{reg}"] = int(trs)
                        arm_branch[f"{prefix_nm}_sg_{reg}"] = br if trs else "sg_veto"

                    def _select_pure(
                        sp1: Tuple[Span, ...],
                        sp2: Tuple[Span, ...],
                        aud_mode: str,
                        fl: int,
                        pred_key: str,
                        k2_mode: str,
                        t_sc: List[float],
                        top2: int,
                    ) -> Tuple[Tuple[Span, ...], str]:
                        a1 = _audit(sp1, aud_mode, fl)
                        if a1[pred_key]:
                            return sp1, "top1"
                        if k2_mode == "k1" or not sp2:
                            return (), "none"
                        if a1["flip"]:
                            return (), "none"
                        if k2_mode == "k2_pure":
                            pass
                        elif k2_mode == "k2_above_mean":
                            if not (t_sc and t_sc[top2] > float(np.mean(t_sc))):
                                return (), "none"
                        elif k2_mode == "k2_q2":
                            med = float(np.median(t_sc)) if t_sc else 0.0
                            if not (a1["kl_peak"] < 0.05 and (n_turns == 2 or t_sc[top2] > med)):
                                return (), "none"
                        a2 = _audit(sp2, aud_mode, fl)
                        return (sp2, "top2") if a2[pred_key] else ((), "none")

                    for reg in args.regimes:
                        pred = tables[reg][uid][side] if (hit is not None and uid in tables[reg]) else None
                        ranks_map, scores_map = rank_turns_from_pred(p, turns, pred, locs_eval)

                        for loc_name in locs_eval:
                            ranked = ranks_map.get(loc_name, [])
                            t_sc = scores_map.get(loc_name, [])
                            sp1 = (turns[ranked[0]][1],) if ranked else ()
                            top2 = ranked[1] if len(ranked) >= 2 else -1
                            sp2 = (turns[top2][1],) if top2 >= 0 else ()

                            if args.explore:
                                # 1. Legacy v5_replay0 control (`cap05<5` + `Q2` + `n_turns>=2` + `asym` + `f15`)
                                if sp1 and n_turns >= 2:
                                    f15 = depths["f15"]
                                    a1_m = _audit(sp1, "exact_tau15", f15)
                                    ok1_c = a1_m["ok_first"] and (_audit(sp1, "exact_cap05_head", f15)["flips"] < 5)
                                    ok2_c = False
                                    med = float(np.median(t_sc)) if t_sc else 0.0
                                    if (not ok1_c) and (not a1_m["flip"]) and (a1_m["kl_peak"] < 0.05) and sp2 and (n_turns == 2 or t_sc[top2] > med):
                                        a2_m = _audit(sp2, "exact_tau15", f15)
                                        if a2_m["ok_first"]:
                                            ok2_c = _audit(sp2, "exact_cap05_head", f15)["flips"] < 5
                                    sp_c, br_c = (sp1, "top1") if ok1_c else ((sp2, "top2") if ok2_c else ((), "none"))
                                else:
                                    sp_c, br_c = (), "none"
                                _emit(f"{loc_name}_ctrl_v5r0", reg, sp_c, "exact_tau15_head", depths["f15"], br_c)

                                # 2. Full zero-trick single-pass thermodynamic law sweep on `f15` (all 3 operator styles!)
                                if not sp1:
                                    for tag in (
                                        "f15_uhead_kl", "f15_uhead_klonly", "f15_uhead_klpost", "f15_uhead_seq",
                                        "f15_uhead_post", "f15_uhead_flip", "f15_uhead_max0", "f15_uhead_1p",
                                        "f15_uhead_kl_k1", "f15_uhead_kl_k2m", "f15_uhead_kl_q2",
                                        "f15_umean_kl", "f15_umean_klonly", "f15_umean_seq", "f15_umean_post",
                                        "f15_asym_kl", "f15_asym_klonly", "f15_asym_seq", "f15_asym_post", "f15_asym_flip",
                                        "f25_uhead_kl", "f25_uhead_klonly", "f25_uhead_seq", "f25_uhead_post", "f25_uhead_1p",
                                        "f25_umean_kl", "f25_asym_kl", "f25_asym_post",
                                        "f00_uhead_kl", "f00_uhead_klonly", "f00_uhead_post",
                                        "f15_uhead_t20_kl", "f25_uhead_t20_kl",
                                    ):
                                        _emit(f"{loc_name}_{tag}", reg, (), "exact_tau15_head", depths["f15"], "none")
                                    continue

                                f15, f25, f00 = depths["f15"], depths["f25"], depths["f00"]
                                # 2a. Unified Per-Head (`exact_tau15_head` for BOTH audit & repair) on f15
                                for nm_g, pkey in (
                                    ("kl", "ok_kl_dh"),
                                    ("klonly", "ok_kl_only"),
                                    ("klpost", "ok_kl_post"),
                                    ("seq", "ok_seq_dh"),
                                    ("post", "ok_post_dh"),
                                    ("flip", "ok_flip_dh"),
                                    ("max0", "ok_max_dh0"),
                                    ("1p", "ok_first"),
                                ):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15_head", f15, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f15_uhead_{nm_g}", reg, sp_s, "exact_tau15_head", f15, br_s)

                                # 2b. Top-2 fallback comparison (`k1`, `k2_above_mean`, `k2_q2` vs `k2_pure`) on `f15_uhead_kl`
                                for nm_k, km in (("k1", "k1"), ("k2m", "k2_above_mean"), ("q2", "k2_q2")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15_head", f15, "ok_kl_dh", km, t_sc, top2)
                                    _emit(f"{loc_name}_f15_uhead_kl_{nm_k}", reg, sp_s, "exact_tau15_head", f15, br_s)

                                # 2c. Unified Head-Mean (`exact_tau15` for BOTH audit & repair) on f15
                                for nm_g, pkey in (("kl", "ok_kl_dh"), ("klonly", "ok_kl_only"), ("seq", "ok_seq_dh"), ("post", "ok_post_dh")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15", f15, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f15_umean_{nm_g}", reg, sp_s, "exact_tau15", f15, br_s)

                                # 2d. Asymmetric (`exact_tau15` audit -> `exact_tau15_head` repair, single-pass zero cap05!) on f15
                                for nm_g, pkey in (("kl", "ok_kl_dh"), ("klonly", "ok_kl_only"), ("seq", "ok_seq_dh"), ("post", "ok_post_dh"), ("flip", "ok_flip_dh")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15", f15, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f15_asym_{nm_g}", reg, sp_s, "exact_tau15_head", f15, br_s)

                                # 2e. Clean Quarter-Depth `f25 = L // 4`
                                for nm_g, pkey in (("kl", "ok_kl_dh"), ("klonly", "ok_kl_only"), ("seq", "ok_seq_dh"), ("post", "ok_post_dh"), ("1p", "ok_first")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15_head", f25, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f25_uhead_{nm_g}", reg, sp_s, "exact_tau15_head", f25, br_s)
                                sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15", f25, "ok_kl_dh", "k2_pure", t_sc, top2)
                                _emit(f"{loc_name}_f25_umean_kl", reg, sp_s, "exact_tau15", f25, br_s)
                                for nm_g, pkey in (("kl", "ok_kl_dh"), ("post", "ok_post_dh")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15", f25, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f25_asym_{nm_g}", reg, sp_s, "exact_tau15_head", f25, br_s)

                                # 2f. Zero-Cutoff All-Layers `f00 = 0`
                                for nm_g, pkey in (("kl", "ok_kl_dh"), ("klonly", "ok_kl_only"), ("post", "ok_post_dh")):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau15_head", f00, pkey, "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_f00_uhead_{nm_g}", reg, sp_s, "exact_tau15_head", f00, br_s)

                                # 2g. Clean round tau=0.20 (1/5) sensitivity control on f15 & f25
                                for dnm, dfl in (("f15", f15), ("f25", f25)):
                                    sp_s, br_s = _select_pure(sp1, sp2, "exact_tau20_head", dfl, "ok_kl_dh", "k2_pure", t_sc, top2)
                                    _emit(f"{loc_name}_{dnm}_uhead_t20_kl", reg, sp_s, "exact_tau20_head", dfl, br_s)
                            else:
                                # Locked blind verification mode: ONLY locked v6 Pure + matched legacy v5r0 control!
                                fl = depths[args.locked_depth]
                                tm_head = f"exact_tau{args.locked_tau}_head"
                                tm_mean = f"exact_tau{args.locked_tau}"
                                aud_m = tm_head if args.locked_op == "uni_head" else tm_mean
                                rep_m = tm_mean if args.locked_op == "uni_mean" else tm_head
                                if sp1:
                                    sp_s, br_s = _select_pure(sp1, sp2, aud_m, fl, args.locked_gate, args.locked_k2, t_sc, top2)
                                    _emit(f"{loc_name}_v6_pure", reg, sp_s, rep_m, fl, br_s)
                                    sp_st, br_st = _select_pure(sp1, sp2, aud_m, fl, "ok_kl_dh", args.locked_k2, t_sc, top2)
                                    _emit(f"{loc_name}_v6_pure_dh0", reg, sp_st, rep_m, fl, br_st)
                                    sp_1, br_1 = _select_pure(sp1, sp2, aud_m, fl, args.locked_gate, "k1", t_sc, top2)
                                    _emit(f"{loc_name}_v6_pure_k1", reg, sp_1, rep_m, fl, br_1)
                                    # Also emit matched `v5_replay0` control for exact comparison
                                    if n_turns >= 2:
                                        f15 = depths["f15"]
                                        a1_m = _audit(sp1, "exact_tau15", f15)
                                        ok1_c = a1_m["ok_first"] and (_audit(sp1, "exact_cap05_head", f15)["flips"] < 5)
                                        ok2_c = False
                                        med = float(np.median(t_sc)) if t_sc else 0.0
                                        if (not ok1_c) and (not a1_m["flip"]) and (a1_m["kl_peak"] < 0.05) and sp2 and (n_turns == 2 or t_sc[top2] > med):
                                            a2_m = _audit(sp2, "exact_tau15", f15)
                                            if a2_m["ok_first"]:
                                                ok2_c = _audit(sp2, "exact_cap05_head", f15)["flips"] < 5
                                        sp_c, br_c = (sp1, "top1") if ok1_c else ((sp2, "top2") if ok2_c else ((), "none"))
                                    else:
                                        sp_c, br_c = (), "none"
                                    _emit(f"{loc_name}_ctrl_v5r0", reg, sp_c, "exact_tau15_head", depths["f15"], br_c)
                                else:
                                    for suffix in ("v6_pure", "v6_pure_dh0", "v6_pure_k1", "ctrl_v5r0"):
                                        _emit(f"{loc_name}_{suffix}", reg, (), rep_m, fl, "none")

                    graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                    arm_res = {
                        k: dict(graded_memo[v], triggered=arm_trig[k], branch=arm_branch[k])
                        for k, v in arm_texts.items()
                    }
                    views_out[side] = dict(
                        n_turns=n_turns,
                        draft_schema_lvl=lvl0,
                        n_unique_audits=len(audit_memo),
                        n_unique_decodes=len(regen_memo),
                        arms=arm_res,
                    )
                    if use_cpu_kv:
                        del base_cpu
                    else:
                        del base_store
                    if use_cpu_kv or (num % 16 == 0):
                        torch.cuda.empty_cache()
                    if num % 16 == 0:
                        gc.collect()

                row_rec = dict(id=uid, split=sp_tag, family=family(ds, row), index=idx, views=views_out)
                save(rows_dir / f"{uid}.json", row_rec)
                if num == 1 or num % 16 == 0 or num == len(missing_kept):
                    print(
                        f"  [V6-Pure {args.model}/{ds} {num:3d}/{len(missing_kept)}] elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

    results = [json.loads((rows_dir / f"{r['id']}.json").read_text(encoding="utf8")) for _, _, r, _, _, _ in kept]
    full_summary: Dict[str, Any] = {
        "model": args.model,
        "dataset": ds,
        "batch": args.batch,
        "explore": args.explore,
        "all": summarize_v6(results, f"{args.model}/{ds}/{args.batch}", compute_ci=(not args.explore)),
        "by_split": {},
    }
    if args.batch in ("both", "all328"):
        for sp in ("pilot", "check", "fresh"):
            sub = [r for r in results if r["split"] == sp]
            if sub:
                full_summary["by_split"][sp] = summarize_v6(sub, f"{args.model}/{ds}/{sp}", compute_ci=(not args.explore))
    save(args.out / "summary.json", full_summary)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
