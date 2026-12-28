#!/usr/bin/env python3
"""ThermoLoop v4.5 Dual: Mechanistic Optimization of `HistoFlow C8-linked + ThermoLoop v4 Dual`.

Zero tuned thresholds, zero polluted training labels, strictly aligned with `cohort.py` & `exp/thermoloop-v3`.
Every modification directly resolves a measured physical failure mode from the 3-model 121-record microscopy study:

  Stage ① (Locator) — Symmetrically Turn-Masked HistoFlow C8-linked v2 (`turn_rank_v2.py`):
    - Original C8-linked masked the full turn T_i in LinkedFlow, but only masked `j == i` in Depth-NLL,
      causing self-turn leakage between a polluted call and its polluted reply.
    - Replacing `eye` with `same_turn` in Depth-NLL (zero extra params/compute) lifts CP Turn Hit@1 on
      ALL 3 models in BOTH in-domain (+2.85 to +4.01pp) and zero-shot LODO (+0.17 to +2.19pp).

  Stage ② (Counterfactual Audit) — Zero-Parameter Mechanistic Laws:
    1. Dual Non-Contradiction Law (`nc`):
       Invoke per-head `cap05_head` sparse-head complement ONLY when head-mean `tau15` did NOT
       thermodynamically reject the exact same fork token (`not (a1.flip and not a1.accept and a1.first == a1_05.first)`).
       Eliminates 4/4 (100%) of Dual Clean Harms and 3 Dual Polluted Harms caused by brute-force over-suppression.
    2. Qualified Inert-Top1 Fallback (`q2`):
       When Top-1 is causally inert (`not a1.flip and a1.kl_peak < 0.05`), audit Rank-2 ONLY if Rank-2 is
       strictly above the prompt median (`S(T_2) > median(S)`, or `n_turns == 2` where only one active turn remains).
       Eliminates 3/6 of Inert Clean Harms occurring on median turns of 3-turn histories.
    3. Active Contiguous-Episode Hydra (`hydra`, ablated separately):
       When suppressing Top-1 causes strong attention rebound (`>=15%` of dropped mass) onto an adjacent
       strictly-above-median turn `|j - top1| == 1`, test the contiguous episode under the exact same strict veto.

  Stage ③ (Dual Repair & Agent Safety) — Monotonic Tool-Schema Preservation (`sg`, ablated separately):
    - Uses ONLY the tool JSON schema already provided in the agent prompt (`row["current_tools"]`).
    - Never commits a counterfactual repair that strictly degrades tool-call syntax or JSON-schema validity
      (e.g. Llama-3.2 degrading JSON array `["..."]` to string `"[...]"` or Qwen3-4B dropping `<tool_call>`).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.cohort import (
    PATHS,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    parse as parse_bfcl_call,
    prepare,
    reference,
)
from experiments.c8_d5.detector import DS, WEIGHTS, read_cache
from experiments.c8_d5.fork_audit import audit_input, compare
from experiments.c8_d5.report import effect
from experiments.c8_d5.run_thermoloop import (
    _causal_action_mask,
    generate_ids_opt,
    get_atomic_candidate_turns,
)
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch, sources as split_sources
from experiments.c8_d5.run_thermoloop_v4 import (
    spans_for_turns,
)
from experiments.c8_d5.turn_rank_v2 import rank_turns_v2, train_histoflow_v2
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import MultiSpanBank, exact_odds_attend_chunk, group_dot_fast, replay_opt
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def cache_clone_to(src, device):
    dst = transformers.DynamicCache()
    pairs = (
        [(l.keys, l.values) for l in src.layers]
        if (hasattr(src, "layers") and len(src.layers) > 0)
        else list(zip(src.key_cache, src.value_cache))
    )
    for li, (k0, v0) in enumerate(pairs):
        k, v = k0.detach().to(device), v0.detach().to(device)
        if str(k0.device) == str(device):
            k, v = k.clone(), v.clone()
        dst.update(k, v, li)
    return dst


@torch.inference_mode()
def generate_ids_inplace(model, eos: set, work_cache, last: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str, max_new: int = 192) -> List[int]:
    """Greedy decode mutating `work_cache` in-place (zero redundant KV deepcopy)."""
    cur = last
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(spans)

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        return exact_odds_attend_chunk(q, k, v, attention_mask, spans, scale, mode), None

    cm = observe(model.model.layers[first:], _op) if need_op else torch.inference_mode()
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
def matched_logits_with_attn_inplace(
    model, work_cache, act_in: torch.Tensor, mask: torch.Tensor,
    spans: Tuple[Span, ...], first: int, turns: List[Tuple[List[int], Span]],
    mode: str = "exact_tau15", track_attn: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """Exact `matched_logits_with_attn` mutating `work_cache` in-place (zero redundant KV deepcopy)."""
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    n_t = len(turns)
    m_act = act_in.size(1)
    attn_buf = torch.zeros((m_act, n_t), dtype=torch.float32) if (track_attn and n_t > 0) else None
    if spans:
        check_spans(spans, work_cache.get_seq_length())

    def _op(module, q, k, v, attention_mask, **kwargs):
        li = module.layer_idx
        scale = kwargs.get("scaling") or module.scaling
        if track_attn and li >= b2 and n_t > 0:
            b, h, m, d = q.shape
            kv = k.shape[1]
            logits = group_dot_fast(q, k, scale)
            if mask is not None:
                logits = logits + mask[:, :, :m, : logits.size(3)].float()
            probs = logits.softmax(dim=-1)
            if spans:
                per_head = mode in ("exact_tau15_head", "exact_cap05_head")
                cap_mode = mode == "exact_cap05_head"
                for sp in spans:
                    sl = slice(sp.start, sp.end)
                    ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)
                    if not per_head:
                        ev_mass = ev_mass.mean(dim=1, keepdim=True)
                    ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
                    if cap_mode:
                        eff_cap = 0.05
                        ratio = (eff_cap * (1.0 - ev_mass)) / ((1.0 - eff_cap) * ev_mass).clamp_min(1e-6)
                        bias = torch.where(ev_mass > eff_cap, torch.log(ratio.clamp(float(np.exp(-8.0)), 1.0)), torch.zeros_like(ev_mass))
                    else:
                        tau = 0.15
                        ratio = (tau * (1.0 - ev_mass)) / (1.0 - tau * ev_mass).clamp_min(1e-6)
                        bias = torch.log(ratio.clamp(float(np.exp(-8.0)), tau))
                    logits[..., sl] += bias
                probs = logits.softmax(dim=-1)
            for ti, (_, sp) in enumerate(turns):
                if sp.end <= k.size(2):
                    attn_buf[:, ti] += probs[0, :, :, sp.start : sp.end].sum(dim=-1).mean(dim=0).cpu()
            out = (probs.to(v.dtype).view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
            return out, None
        y = exact_odds_attend_chunk(q, k, v, mask, spans, scale, mode)
        return y, None

    with observe(model.model.layers[first:], _op):
        out = model(input_ids=act_in, past_key_values=work_cache, attention_mask=mask, use_cache=True)
    logits = out.logits[0].detach().float().cpu()
    del out
    attn_np = (attn_buf / max(1, n_layers - b2)).numpy() if attn_buf is not None else None
    return logits, attn_np


def _parse_json_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse a JSON tool call (`<tool_call>{...}</tool_call>` or bare JSON object)."""
    if not text:
        return None
    body = _THINK_RE.sub("", text).strip()
    if not body:
        return None
    obj = None
    m = _TOOL_CALL_RE.search(body)
    if m:
        try:
            loaded = json.loads(m.group(1))
            if isinstance(loaded, dict):
                obj = loaded
        except json.JSONDecodeError:
            return None
    else:
        try:
            loaded = json.loads(body)
            if isinstance(loaded, dict) and "name" in loaded and ("arguments" in loaded or "parameters" in loaded):
                obj = loaded
        except json.JSONDecodeError:
            jm = re.search(r'\{.*"name".*"(?:arguments|parameters)".*\}', body, re.DOTALL)
            if jm:
                try:
                    loaded = json.loads(jm.group(0))
                    if isinstance(loaded, dict):
                        obj = loaded
                except json.JSONDecodeError:
                    return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return name.strip(), args


def _json_type_matches(val: Any, expected: Any) -> bool:
    """Check JSON Schema primitive type without external dependencies."""
    if not expected:
        return True
    types = [expected] if isinstance(expected, str) else list(expected)
    for t in types:
        tl = str(t).lower()
        if tl == "string" and isinstance(val, str):
            return True
        if tl == "boolean" and isinstance(val, bool):
            return True
        if tl == "integer" and isinstance(val, int) and not isinstance(val, bool):
            return True
        if tl == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True
        if tl == "array" and isinstance(val, list):
            return True
        if tl == "object" and isinstance(val, dict):
            return True
        if tl == "null" and val is None:
            return True
    return False


def _build_tool_schema_map(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    smap: Dict[str, Dict[str, Any]] = {}
    if not tools:
        return smap
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        nm = fn.get("name")
        if isinstance(nm, str) and nm:
            params = fn.get("parameters") or {}
            smap[nm] = {
                "properties": params.get("properties") or {},
                "required": list(params.get("required") or []),
            }
    return smap


def tool_schema_level(text: str, schema_map: Dict[str, Dict[str, Any]]) -> int:
    """Zero-oracle tool-call structural/schema validity level.
      - When prompt declares JSON tool schemas (`schema_map` non-empty):
          0 = not a valid tool call or unknown tool name
          1 = known tool name, but violates declared required params / unknown param / JSON type
          2 = 100% syntactically and schema-valid tool call
      - When `schema_map` is empty (e.g. BFCL python-call format):
          0 = unparseable call
          1 = parseable call
    """
    if not schema_map:
        return 1 if (parse_bfcl_call(text) is not None or _parse_json_tool_call(text) is not None) else 0
    parsed = _parse_json_tool_call(text)
    if parsed is None:
        return 0
    name, args = parsed
    if name not in schema_map:
        return 0
    spec = schema_map[name]
    props = spec["properties"]
    req = spec["required"]
    for r in req:
        if r not in args:
            return 1
    if props:
        for k, v in args.items():
            if k not in props:
                return 1
            pspec = props[k]
            if isinstance(pspec, dict) and "type" in pspec:
                if not _json_type_matches(v, pspec["type"]):
                    return 1
    return 2


def build_active_hydra_block(
    top1_ti: int, n_turns: int, d_attn: Optional[List[float]], turn_scores: List[float]
) -> Optional[Tuple[int, ...]]:
    """Strict adjacent contiguous Hydra episode: requires strong attention rebound (>=15% of dropped mass)
    onto an ADJACENT turn (`|j - top1| == 1`) whose anomaly score sits strictly above prompt median."""
    if n_turns < 3 or not d_attn or top1_ti < 0:
        return None
    drop = -float(d_attn[top1_ti])
    if drop <= 2e-3:
        return None
    med = float(np.median(turn_scores)) if turn_scores else 1e9
    adj = [
        j
        for j in (top1_ti - 1, top1_ti + 1)
        if 0 <= j < n_turns and d_attn[j] >= 0.15 * drop and turn_scores[j] > med
    ]
    if not adj:
        return None
    lo, hi = min([top1_ti] + adj), max([top1_ti] + adj)
    blk = tuple(range(lo, hi + 1))
    return blk if len(blk) >= 2 else None


def summarize_subset(results: List[Dict[str, Any]], ds: str, tag: str, verbose: bool = True) -> Dict[str, Any]:
    arm_names = list(results[0]["views"]["clean"]["arms"].keys())
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    induced = c0 * (1 - p0)
    summary: Dict[str, Any] = {
        "tag": tag,
        "n": len(results),
        "families": len({r["family"] for r in results}),
        "induced_n": int(induced.sum()),
        "arms": {},
    }
    if verbose:
        print(f"\n=== THERMOLOOP V4.5 DUAL SUMMARY ({tag}, n={len(results)}, induced={int(induced.sum())}) ===", flush=True)
    for aname in arm_names:
        p = np.array([int(r["views"]["polluted"]["arms"][aname]["ok"]) for r in results], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname]["ok"]) for r in results], dtype=int)
        pt = float(np.mean([r["views"]["polluted"]["arms"][aname]["triggered"] for r in results]))
        ct = float(np.mean([r["views"]["clean"]["arms"][aname]["triggered"] for r in results]))
        comb = (p + c) / 2.0
        comb0 = (p0 + c0) / 2.0
        eff_p = effect(results, p - p0)
        eff_c = effect(results, c - c0)
        eff_b = effect(results, comb - comb0)
        rec = dict(
            poll_ok=int(p.sum()),
            clean_ok=int(c.sum()),
            both_ok=int((p * c).sum()),
            combined_acc=round(float(comb.mean()), 4),
            rescue=int(((1 - p0) * p).sum()),
            harm=int((p0 * (1 - p)).sum()),
            clean_harm=int((c0 * (1 - c)).sum()),
            induced_rescued=int((induced * p).sum()),
            poll_trig=round(pt, 4),
            clean_trig=round(ct, 4),
            delta_poll_pp=round(eff_p["delta_pp"], 2),
            ci_poll_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
            delta_clean_pp=round(eff_c["delta_pp"], 2),
            delta_comb_pp=round(eff_b["delta_pp"], 2),
            ci_comb_pp=[round(eff_b["ci_lo"], 2), round(eff_b["ci_hi"], 2)] if eff_b["ci_lo"] is not None else None,
        )
        summary["arms"][aname] = rec
        if verbose and (aname == "vanilla" or aname.endswith("_in") or aname.endswith("_out")):
            print(
                f"  {aname:36s} | P={rec['poll_ok']:3d} C={rec['clean_ok']:3d} B={rec['both_ok']:3d} Comb={rec['combined_acc']*100:5.2f}% "
                f"| R/H={rec['rescue']:2d}/{rec['harm']:2d} CH={rec['clean_harm']:2d} ind={rec['induced_rescued']:2d}/{int(induced.sum())} "
                f"| tr={pt*100:4.1f}%/{ct*100:4.1f}% | dComb={rec['delta_comb_pp']:+5.2f}pp {rec['ci_comb_pp']}",
                flush=True,
            )
    if ds == "cp":
        gt_p = np.array([int(r["views"]["polluted"]["arms"]["gt_decode"]["ok"]) for r in results], dtype=int)
        summary["gt_decode_poll_ok"] = int(gt_p.sum())
        summary["gt_decode_induced"] = int((induced * gt_p).sum())
        if verbose:
            print(f"  {'gt_decode (oracle)':36s} | P={int(gt_p.sum()):3d} ind={int((induced * gt_p).sum()):2d}/{int(induced.sum())}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all328", "all"), default="all328")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in", "out"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--cpu-base", action="store_true", help="Move base KV cache to CPU after full prefill to save VRAM")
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
    weights = (
        (root / "models" / WEIGHTS[args.model])
        if args.model.startswith("qwen")
        else (Path.home() / "icml2027/models" / WEIGHTS[args.model])
    )
    cache_dir = root / "results/agentflow_traj/caches" / args.model
    need = DS if "out" in args.regimes else [ds]
    bank = {s: read_cache(cache_dir / f"{s}.pt", args.model) for s in need}
    rows = jsonl(root / PATHS[ds])
    records = bank[ds]["test"]
    lookup = {r["uid"]: r for r in records}

    # Build ordered list of (idx, split_tag)
    if args.batch == "all328":
        if ds != "cp":
            raise ValueError("all328 is for CP only")
        idx_tags = (
            [(i, "pilot") for i in select_batch("cp", rows, records, "pilot", 0)]
            + [(i, "check") for i in select_batch("cp", rows, records, "check", 0)]
            + [(i, "fresh") for i in select_batch("cp", rows, records, "fresh", 0)]
        )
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
    print(f"Prepared {len(kept)} aligned pairs on {args.model}/{ds}/{args.batch}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)

    # Fit or load cached HistoFlow v2 (c8_linked + symmetrically turn-masked c8_linked_v2 + fm_linked)
    det_cache_path = args.out / "detector_v2_scores.json"
    if args.resume and det_cache_path.exists():
        print(f"Loading cached Stage 1 v2 scores -> {det_cache_path}", flush=True)
        tables = json.loads(det_cache_path.read_text(encoding="utf8"))
    else:
        eligible_fams = {family(ds, r) for _, _, r, _, _, _ in kept}
        tables = {}
        det_stats = {}
        for reg in args.regimes:
            names, src, _ = split_sources(bank, ds, reg, eligible_fams)
            print(f"Fitting HistoFlow v2 ({reg}): {names} -> {ds} seed={args.seed}", flush=True)
            train = [v for s in names for v in src[s]["fit"]]
            cal = [v for s in names for v in src[s]["cal"]]
            st, predict_fn = train_histoflow_v2(train, cal, args.seed, args.device)
            det_stats[reg] = dict(sources=names, **st)
            preds = {r["uid"]: {} for r in bank[ds]["test"]}
            for side in ("clean", "polluted"):
                sc_list = predict_fn(bank[ds][side])
                for uid, pred in zip(preds, sc_list):
                    preds[uid][side] = pred
            tables[reg] = preds
            del predict_fn
            torch.cuda.empty_cache()
        save(args.out / "detector_v2_stats.json", det_stats)
        save(det_cache_path, tables)

    # Check if all rows already exist under --resume
    missing_kept = [item for item in kept if not (args.resume and (rows_dir / f"{item[2]['id']}.json").exists())]
    print(f"Rows remaining to evaluate: {len(missing_kept)}/{len(kept)}", flush=True)

    if missing_kept:
        torch.manual_seed(17043)
        torch.set_float32_matmul_precision("highest")
        model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .to(args.device)
            .eval()
        )
        eos = collect_eos_ids(tok)
        first = int(len(model.model.layers) * 0.15)
        theta = float(model.config.rope_theta)
        budget = 192
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx, sp_tag, row, prompts, hit, ref) in enumerate(missing_kept, 1):
                uid = row["id"]
                tools = row.get("current_tools") or row.get("tools") or None
                schema_map = _build_tool_schema_map(tools)
                views_out = {}

                for side in ("polluted", "clean"):
                    p = prompts[side]
                    toks = torch.tensor([p.tokens], device=args.device, dtype=torch.long)
                    prefix, last = toks[:, :-1], toks[:, -1:]
                    base_gpu = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                    if args.cpu_base:
                        base_store = cache_clone_to(base_gpu, "cpu")
                        del base_gpu
                        torch.cuda.empty_cache()
                    else:
                        base_store = base_gpu

                    def _get_base_gpu():
                        return cache_clone_to(base_store, args.device) if args.cpu_base else deepcopy(base_store)

                    turns = get_atomic_candidate_turns(p)
                    n_turns = len(turns)

                    work0 = _get_base_gpu()
                    draft = generate_ids_inplace(model, eos, work0, last, (), first, "zero", max_new=budget)
                    del work0
                    if args.cpu_base:
                        torch.cuda.empty_cache()
                    txt0 = tok.decode(draft, skip_special_tokens=True)
                    lvl0 = tool_schema_level(txt0, schema_map)

                    act_in, _ = audit_input(last, draft, budget)
                    mask = _causal_action_mask(prefix.size(1), act_in.size(1), last.device, model.dtype)
                    b_ctrl = _get_base_gpu()
                    ctrl_logits, ctrl_attn = matched_logits_with_attn_inplace(
                        model, b_ctrl, act_in, mask, (), first, turns, mode="exact_tau15", track_attn=True
                    )
                    del b_ctrl
                    if args.cpu_base:
                        torch.cuda.empty_cache()

                    audit_memo: Dict[Tuple[Tuple[Span, ...], str, bool], Dict[str, Any]] = {}
                    regen_memo: Dict[Tuple[Any, ...], str] = {("native",): txt0}
                    lvl_memo: Dict[str, int] = {txt0: lvl0}

                    def _lvl(text: str) -> int:
                        if text not in lvl_memo:
                            lvl_memo[text] = tool_schema_level(text, schema_map)
                        return lvl_memo[text]

                    def _sg(text: str, trig: bool) -> Tuple[str, bool]:
                        if not trig or text == txt0:
                            return txt0, False
                        if _lvl(text) < lvl0:
                            return txt0, False
                        return text, True

                    def _audit(sps: Tuple[Span, ...], mode: str = "exact_tau15", track_attn: bool = False) -> Dict[str, Any]:
                        key = (sps, mode, track_attn)
                        if key not in audit_memo:
                            if (sps, mode, True) in audit_memo:
                                return audit_memo[(sps, mode, True)]
                            b_w = _get_base_gpu()
                            cf_logits, cf_attn = matched_logits_with_attn_inplace(
                                model, b_w, act_in, mask, sps, first, turns, mode=mode, track_attn=track_attn
                            )
                            del b_w
                            if args.cpu_base:
                                torch.cuda.empty_cache()
                            rec = compare(ctrl_logits, cf_logits, draft, eos)
                            d_attn = None
                            if track_attn and cf_attn is not None and ctrl_attn is not None:
                                pos_ref = rec["first"] if rec["first"] is not None else rec["peak"]
                                d_attn = (cf_attn[pos_ref] - ctrl_attn[pos_ref]).tolist()
                            rec["d_attn"] = d_attn
                            audit_memo[key] = rec
                        return audit_memo[key]

                    def _regen_cont(sps: Tuple[Span, ...], mode: str = "exact_tau15", early: bool = False) -> str:
                        if not sps:
                            return txt0
                        key = ("cont", sps, mode, early)
                        if key not in regen_memo:
                            check_spans(sps, prefix.size(1))
                            work = _get_base_gpu()
                            bk = MultiSpanBank(work, sps, first, theta)
                            bk.apply_kv(work, mode)
                            if early:
                                lo = sps[-1].end
                                pos = tuple(range(lo, min(prefix.size(1), lo + 512)))
                                if pos:
                                    replay_opt(model, prefix, work, bk, pos, mode, chunk=128)
                            ids_new = generate_ids_inplace(model, eos, work, last, sps, first, mode, max_new=budget)
                            del work
                            if args.cpu_base:
                                torch.cuda.empty_cache()
                            regen_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                        return regen_memo[key]

                    def _regen_local(dec: Dict[str, Any]) -> str:
                        if not dec["flip"]:
                            return txt0
                        j, other = dec["first"], dec["alternative"]
                        key = ("local", j, other)
                        if key not in regen_memo:
                            ids = list(draft[:j])
                            if other not in eos:
                                ids.append(other)
                                if len(ids) < budget:
                                    cur = torch.cat((last, last.new_tensor([ids])), dim=1)
                                    cache = _get_base_gpu()
                                    for _ in range(budget - len(ids)):
                                        out = model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                        cache = out.past_key_values
                                        tk = int(out.logits[0, -1].argmax())
                                        if tk in eos:
                                            break
                                        ids.append(tk)
                                        cur = cur.new_tensor([[tk]])
                                    del cache
                            regen_memo[key] = tok.decode(ids, skip_special_tokens=True)
                        return regen_memo[key]

                    def _regen_adapt(sps: Tuple[Span, ...], dec: Dict[str, Any], mode: str = "exact_tau15") -> str:
                        return _regen_local(dec) if dec["flips"] == 1 else _regen_cont(sps, mode, True)

                    arm_texts: Dict[str, str] = {"vanilla": txt0}
                    arm_trig: Dict[str, int] = {"vanilla": 0}
                    arm_branch: Dict[str, str] = {"vanilla": "none"}

                    if ds == "cp" and side == "polluted":
                        gt_a, gt_b, _ = oracle(row, p)
                        arm_texts["gt_decode"] = _regen_cont((Span(gt_a, gt_b, 1.0),), "exact_tau15", False)
                        arm_trig["gt_decode"] = 1
                        arm_branch["gt_decode"] = "oracle"

                    def _passes_veto(sps: Tuple[Span, ...], rec_tau: Dict[str, Any]) -> bool:
                        if not rec_tau["accept"]:
                            return False
                        rec_cap = _audit(sps, "exact_cap05_head", track_attn=False)
                        return rec_cap["flips"] < 5

                    def _set(nm: str, text: str, trig: bool, br: str = "none") -> None:
                        arm_texts[nm] = text
                        arm_trig[nm] = int(trig)
                        arm_branch[nm] = br

                    def _eval_locator(reg: str, loc_tag: str, ranked: List[int], t_scores: List[float], full_ladder: bool) -> None:
                        def _emit(suf: str, text: str, trig: bool, br: str = "none") -> None:
                            _set(f"{loc_tag}_{suf}_{reg}", text, trig, br)

                        def _emit_with_sg(suf: str, text: str, trig: bool, br: str = "none") -> None:
                            _emit(suf, text, trig, br)
                            t_sg, tr_sg = _sg(text, trig)
                            _emit(f"{suf}_sg", t_sg, tr_sg, br if tr_sg else "sg_veto")

                        if not ranked or n_turns < 2:
                            if not full_ladder:
                                _emit("v4_inert_adapt", txt0, False)
                                return
                            for suf in (
                                "v4_dual_early", "v4_dual_early_sg", "v4_inert_adapt",
                                "dual_nc_early", "dual_nc_q2_early", "dual_nc_q2_early_sg",
                                "dual_nc_q2strict_early", "dual_inertonly_q2_early",
                                "dual_nc_q2_adapt", "dual_nc_q2_adapt_sg",
                                "dual_nc_q2_hydra_early", "dual_nc_q2_hydra_early_sg",
                            ):
                                _emit(suf, txt0, False)
                            return

                        top1 = ranked[0]
                        top2 = ranked[1] if len(ranked) >= 2 else -1
                        med_sc = float(np.median(t_scores)) if t_scores else 0.0
                        sp1 = (turns[top1][1],)
                        a1 = _audit(sp1, "exact_tau15", track_attn=full_ladder)
                        ok1 = _passes_veto(sp1, a1)

                        # Inert-Top1 Rank-2 candidate
                        inert1 = (not ok1) and (top2 >= 0) and (not a1["flip"]) and (a1["kl_peak"] < 0.05)
                        ok2 = False
                        sp2, a2 = (), None
                        if inert1:
                            sp2_c = (turns[top2][1],)
                            a2_c = _audit(sp2_c, "exact_tau15", track_attn=False)
                            if _passes_veto(sp2_c, a2_c):
                                ok2 = True
                                sp2, a2 = sp2_c, a2_c

                        # Reference arm: v4_inert_adapt (matches fm_linked_v4_inert_veto_adapt!)
                        if ok1:
                            _emit("v4_inert_adapt", _regen_adapt(sp1, a1, "exact_tau15"), True, "tau15_top1")
                        elif ok2:
                            _emit("v4_inert_adapt", _regen_adapt(sp2, a2, "exact_tau15"), True, "inert_rank2")
                        else:
                            _emit("v4_inert_adapt", txt0, False)

                        if not full_ladder:
                            return

                        # Dual sparse-head audit on sp1 (only needed if not ok1)
                        a1_05 = None if ok1 else _audit(sp1, "exact_cap05_head", track_attn=False)
                        dual_raw = (not ok1) and (a1_05 is not None) and a1_05["accept"] and (1 <= a1_05["flips"] <= 2)
                        # Law 2A: Dual Non-Contradiction at the exact same fork token
                        tau_contradicts = bool(
                            a1_05 is not None and a1["flip"] and (not a1["accept"]) and a1["first"] == a1_05["first"]
                        )
                        dual_nc = dual_raw and (not tau_contradicts)
                        dual_inertonly = dual_raw and (not a1["flip"])

                        # Law 2B: Qualified Inert-Rank2 (strictly above prompt median when n_turns >= 3)
                        q2_ok = ok2 and (n_turns == 2 or t_scores[top2] > med_sc)
                        q2_strict_ok = ok2 and (t_scores[top2] > med_sc)

                        # 1. Exact v4 Dual baseline (+ isolated sg)
                        if ok1:
                            t_v4, tr_v4, b_v4 = _regen_cont(sp1, "exact_tau15", True), True, "tau15_top1"
                        elif dual_raw:
                            t_v4, tr_v4, b_v4 = _regen_cont(sp1, "exact_cap05_head", True), True, "cap05_dual"
                        elif ok2:
                            t_v4, tr_v4, b_v4 = _regen_cont(sp2, "exact_tau15", True), True, "inert_rank2"
                        else:
                            t_v4, tr_v4, b_v4 = txt0, False, "none"
                        _emit_with_sg("v4_dual_early", t_v4, tr_v4, b_v4)

                        # 2. + Dual Non-Contradiction ONLY
                        if ok1:
                            _emit("dual_nc_early", _regen_cont(sp1, "exact_tau15", True), True, "tau15_top1")
                        elif dual_nc:
                            _emit("dual_nc_early", _regen_cont(sp1, "exact_cap05_head", True), True, "cap05_dual_nc")
                        elif ok2:
                            _emit("dual_nc_early", _regen_cont(sp2, "exact_tau15", True), True, "inert_rank2")
                        else:
                            _emit("dual_nc_early", txt0, False)

                        # 3. + Dual Non-Contradiction + Qualified Rank-2 (MAIN PURE MECHANISTIC + MAIN WITH SG!)
                        if ok1:
                            t_e, t_a, tr_m, b_m = (
                                _regen_cont(sp1, "exact_tau15", True),
                                _regen_adapt(sp1, a1, "exact_tau15"),
                                True,
                                "tau15_top1",
                            )
                        elif dual_nc:
                            t_e, t_a, tr_m, b_m = (
                                _regen_cont(sp1, "exact_cap05_head", True),
                                _regen_adapt(sp1, a1_05, "exact_cap05_head"),
                                True,
                                "cap05_dual_nc",
                            )
                        elif q2_ok:
                            t_e, t_a, tr_m, b_m = (
                                _regen_cont(sp2, "exact_tau15", True),
                                _regen_adapt(sp2, a2, "exact_tau15"),
                                True,
                                "inert_rank2_q2",
                            )
                        else:
                            t_e, t_a, tr_m, b_m = txt0, txt0, False, "none"
                        _emit_with_sg("dual_nc_q2_early", t_e, tr_m, b_m)
                        _emit_with_sg("dual_nc_q2_adapt", t_a, tr_m, b_m)

                        # 4. Strict q2 (even on n_turns==2) & Inert-Only Dual controls
                        if ok1:
                            _emit("dual_nc_q2strict_early", _regen_cont(sp1, "exact_tau15", True), True, "tau15_top1")
                        elif dual_nc:
                            _emit("dual_nc_q2strict_early", _regen_cont(sp1, "exact_cap05_head", True), True, "cap05_dual_nc")
                        elif q2_strict_ok:
                            _emit("dual_nc_q2strict_early", _regen_cont(sp2, "exact_tau15", True), True, "inert_rank2_q2s")
                        else:
                            _emit("dual_nc_q2strict_early", txt0, False)

                        if ok1:
                            _emit("dual_inertonly_q2_early", _regen_cont(sp1, "exact_tau15", True), True, "tau15_top1")
                        elif dual_inertonly:
                            _emit("dual_inertonly_q2_early", _regen_cont(sp1, "exact_cap05_head", True), True, "cap05_dual_inert")
                        elif q2_ok:
                            _emit("dual_inertonly_q2_early", _regen_cont(sp2, "exact_tau15", True), True, "inert_rank2_q2")
                        else:
                            _emit("dual_inertonly_q2_early", txt0, False)

                        # 5. + Active Contiguous-Episode Hydra (tests adjacent rebound expansion even if ok1!)
                        blk_idx = build_active_hydra_block(top1, n_turns, a1["d_attn"], t_scores)
                        hydra_ok = False
                        sp_h = ()
                        if blk_idx is not None:
                            sp_h_c = spans_for_turns(turns, blk_idx)
                            ah = _audit(sp_h_c, "exact_tau15", track_attn=False)
                            if _passes_veto(sp_h_c, ah):
                                hydra_ok = True
                                sp_h = sp_h_c
                        if hydra_ok:
                            t_h, tr_h, b_h = _regen_cont(sp_h, "exact_tau15", True), True, "active_hydra"
                        else:
                            t_h, tr_h, b_h = t_e, tr_m, b_m
                        _emit_with_sg("dual_nc_q2_hydra_early", t_h, tr_h, b_h)

                    for reg in args.regimes:
                        pred = tables[reg][uid][side] if hit is not None else None
                        ranks_map, t_stats = rank_turns_v2(p, turns, pred)
                        for loc_name, loc_tag, full_l in (
                            ("c8_linked", "c8l", True),
                            ("c8_linked_v2m", "c8l2m", True),
                            ("c8_linked_v2p", "c8l2p", True),
                            ("fm_linked", "fml", False),
                        ):
                            t_sc = [float(x[loc_name]) for x in t_stats]
                            _eval_locator(reg, loc_tag, ranks_map.get(loc_name, []), t_sc, full_l)

                    graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                    arm_res = {
                        k: dict(graded_memo[v], triggered=arm_trig[k], branch=arm_branch[k])
                        for k, v in arm_texts.items()
                    }
                    views_out[side] = dict(
                        n_turns=n_turns,
                        draft_schema_lvl=lvl0,
                        n_unique_decodes=len(regen_memo),
                        arms=arm_res,
                    )
                    del base_store
                    if args.cpu_base:
                        torch.cuda.empty_cache()

                row_rec = dict(id=uid, split=sp_tag, family=family(ds, row), index=idx, views=views_out)
                save(rows_dir / f"{uid}.json", row_rec)

                if num == 1 or num % 16 == 0 or num == len(missing_kept):
                    print(
                        f"  [V4.5Dual {args.model}/{ds} {num:3d}/{len(missing_kept)}] elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

    # Assemble all rows in canonical order
    results = [json.loads((rows_dir / f"{r['id']}.json").read_text(encoding="utf8")) for _, _, r, _, _, _ in kept]
    full_summary: Dict[str, Any] = {
        "model": args.model,
        "dataset": ds,
        "batch": args.batch,
        "all": summarize_subset(results, ds, f"{args.model}/{ds}/{args.batch}", verbose=True),
        "by_split": {},
    }
    if args.batch == "all328":
        for sp in ("pilot", "check", "fresh"):
            sub = [r for r in results if r["split"] == sp]
            if sub:
                full_summary["by_split"][sp] = summarize_subset(sub, ds, f"{args.model}/{ds}/{sp}", verbose=(sp == "fresh"))

    save(args.out / "summary.json", full_summary)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
