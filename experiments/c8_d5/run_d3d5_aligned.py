#!/usr/bin/env python3
"""Exact Aligned Head-to-Head Evaluation of D3 + D5 vs ThermoLoop v6 Pure.

Runs frozen supervised D3 (`v4_method_bundle.pt` + `d3_listwise_gate.pt`) coupled with:
  1. Classic D3 + D5 RoPE arms (multi-GPU safe exact replica of `d5_replay`):
       - `d3_fixed_both`        (canonical D3 + D5: RoPE age=4096 + tail-512 suffix replay)
       - `d3_fixed_decode`      (D3 + D5 RoPE age=4096 decode-only, no suffix replay)
       - `d3_qk_both`           (D3 + QK adaptive RoPE age + tail-512 suffix replay)
       - `d3_eligible_fixed`    (D3 + QK abstention filter + fixed age=4096 + tail-512 replay)
  2. Upgraded D3 + Zero-RoPE / v6 Bridge arms (causal decomposition of Stage 1 vs 2 vs 3):
       - `d3_exact_tau15_early` (D3 + d5_opt_v2 exact_tau15 + early-512 suffix replay)
       - `d3_v6_head_r0`        (D3 spans + v6 Stage 3 decode-only exact_tau15_head, NO audit)
       - `d3_v6_thermo_kl`      (D3 spans + v6 Stage 2 single-pass `flip & sum(KL*dH)<=0` + Stage 3)
       - `d3_v6_thermo_kldh0`   (D3 spans + v6 Stage 2 `flip & dH0<=0 & sum(KL*dH)<=0` + Stage 3)
       - `d3_rank_v6_thermo_kl` (D3 listwise ranker + v6 k2_pure `ok_kl_only` + Stage 3)
       - `d3_rank_v6_thermo_kldh0` (D3 listwise ranker + v6 k2_pure `ok_kl_dh` + Stage 3)
  3. Exact SchemaGuard symmetry: EVERY arm is emitted BOTH raw (`no-SG`) AND `+SG` (`*_sg`)!

Uses the EXACT same cohort (`select_batch`, `prepare`), `--prefill-chunk 256`, `bf16` SDPA model
loading (`load_model_mp` for 8B), `max_new=192`, `grade()`, and `tool_schema_level` as
`run_thermoloop_v6_pure.py`, guaranteeing bit-for-bit identical `vanilla` generations across all
4 D3-equipped models (`qwen3_1.7b`, `qwen3_4b`, `qwen3_8b`, `llama31_8b`) and external OOD
benchmarks (`bfcl`, `ipi`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from experiments.c8_d5.run_thermoloop import _causal_action_mask
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch
from experiments.c8_d5.run_thermoloop_v45_dual import (
    _build_tool_schema_map,
    cache_clone_to,
    tool_schema_level,
)
from experiments.c8_d5.run_thermoloop_v6_pure import (
    MODEL_PATHS,
    audit_logits_v6,
    cache_from_cpu,
    cache_to_cpu,
    compare_v6,
    generate_ids_v6,
    summarize_v6,
)
from experiments.d5_gt.mass import SDPA, observe, values
from experiments.d5_gt.run_d5_opt_v2 import group_dot_fast
from experiments.d5_gt.window import causal_mask
from experiments.d5_replay.cache import (
    Span,
    age_plans,
    check_spans,
    cut_for,
    inv_freq,
    keys,
    rotate,
)
from experiments.d5_replay.engine import Detector
from experiments.d5_replay.legacy import build_atomic_tool_turns, collect_eos_ids, score_units_d3
from experiments.d5_replay.protocol import load_metrics, save
from experiments.d5_replay.qk import GRID, capture_queries, choose, layer_partitions

D3_ALIAS: Dict[str, str] = {
    "qwen3_1.7b": "qwen1.7b",
    "qwen3_4b": "qwen4b",
    "qwen3_8b": "qwen8b",
    "llama31_8b": "llama31_8b",
}


def sync_all_cuda() -> float:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
    return time.perf_counter()


@contextmanager
def probe_states_chunked(layers, indices: Sequence[int]):
    """Chunk-safe multi-GPU activation collector matching `d5_replay.engine.probe_states`."""
    buckets: Dict[int, List[torch.Tensor]] = {i: [] for i in set(indices)}
    handles = []

    def _collect(idx: int):
        def _hook(_module, args):
            buckets[idx].append(args[0][0].detach().to(device="cpu", dtype=torch.float32))
        return _hook

    try:
        for i in set(indices):
            handles.append(layers[i].post_attention_layernorm.register_forward_pre_hook(_collect(i)))
        yield buckets
    finally:
        for h in handles:
            h.remove()


def concat_probes(buckets: Dict[int, List[torch.Tensor]]) -> Dict[int, torch.Tensor]:
    return {
        i: (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
        for i, parts in buckets.items()
    }


def partitions_mp(queries: Dict[int, Tuple[torch.Tensor, float]], cache, spans: Sequence[Span], grid, theta: float):
    """Multi-GPU safe exact replica of `d5_replay.qk.partitions`."""
    check_spans(spans, cache.get_seq_length() - 1)
    dim = next(iter(queries.values()))[0].shape[-1]
    freq_cpu = inv_freq(dim, theta, torch.device("cpu"))
    deltas_cpu = torch.as_tensor(grid, device="cpu", dtype=torch.float32)
    freq_by_dev: Dict[torch.device, torch.Tensor] = {}
    deltas_by_dev: Dict[torch.device, torch.Tensor] = {}
    bg_list, ev_list = [], []
    for i, (query, scale) in sorted(queries.items()):
        dev = query.device
        if dev not in freq_by_dev:
            freq_by_dev[dev] = freq_cpu.to(dev)
            deltas_by_dev[dev] = deltas_cpu.to(dev)
        k_i = keys(cache, i)[0]
        if k_i.device != dev:
            k_i = k_i.to(dev)
        bg_i, ev_i = layer_partitions(query, k_i, scale, spans, deltas_by_dev[dev], freq_by_dev[dev])
        bg_list.append(bg_i.cpu())
        ev_list.append(ev_i.cpu())
    return torch.cat(bg_list, dim=0), torch.cat(ev_list, dim=0)


def set_ages_mp(dst, base_ref, spans: Sequence[Span], ages: Sequence[int], first: int, theta: float) -> None:
    """Multi-GPU safe exact replica of `d5_replay.cache.set_ages`.

    `base_ref` is either a `DynamicCache` or a list of CPU `(k, v)` pairs from `cache_to_cpu`.
    """
    if not spans:
        return
    if len(spans) != len(ages):
        raise ValueError("need one age per span")
    use_cpu_pairs = isinstance(base_ref, list)
    n_layers = len(base_ref) if use_cpu_pairs else len(base_ref)
    dim = base_ref[first][0].shape[-1] if use_cpu_pairs else keys(base_ref, first).shape[-1]
    freq_cpu = inv_freq(dim, theta, torch.device("cpu"))
    freq_by_dev: Dict[torch.device, torch.Tensor] = {}
    for i in range(first, n_layers):
        dest = keys(dst, i)
        dev = dest.device
        if dev not in freq_by_dev:
            freq_by_dev[dev] = freq_cpu.to(dev)
        freq = freq_by_dev[dev]
        src_full = base_ref[i][0] if use_cpu_pairs else keys(base_ref, i)
        for sp, age in zip(spans, ages):
            blk = src_full[:, :, sp.start : sp.end].to(dev)
            if age:
                dest[:, :, sp.start : sp.end].copy_(rotate(blk, -age * sp.p * freq).to(dest.dtype))
            else:
                dest[:, :, sp.start : sp.end].copy_(blk.to(dest.dtype))


@torch.inference_mode()
def prepare_d5_mp(
    model,
    new_work_fn,
    base_ref,
    prefix: torch.Tensor,
    spans: Sequence[Span],
    plans: Dict[str, Tuple[int, ...]],
    replay_plan: Optional[str],
    decode_plan: str,
    first: int,
    theta: float,
    cap: int = 512,
):
    """Multi-GPU safe exact replica of `d5_replay.cache.prepare`."""
    length = prefix.shape[-1]
    cut = cut_for(spans, length, cap)
    work = new_work_fn()
    if work.get_seq_length() != length:
        raise ValueError("cache and prefix do not align")
    replay = replay_plan is not None and cut < length
    if replay:
        work.crop(cut)
        if work.get_seq_length() != cut:
            raise RuntimeError("unsupported cache crop")
        if replay_plan != "zero":
            set_ages_mp(work, base_ref, spans, plans[replay_plan], first, theta)
        in_dev = model.get_input_embeddings().weight.device
        work = model(
            input_ids=prefix[:, cut:].to(in_dev),
            past_key_values=work,
            use_cache=True,
            logits_to_keep=1,
        ).past_key_values
        if work.get_seq_length() != length:
            raise RuntimeError("replay changed token count")
    if (not replay and decode_plan != "zero") or (replay and decode_plan != replay_plan):
        set_ages_mp(work, base_ref, spans, plans[decode_plan], first, theta)
    return work, (length - cut if replay else 0)


def exact_odds_attend_weighted(
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_mask: Optional[torch.Tensor],
    spans: Sequence[Span],
    scale: float,
    mode: str,
) -> torch.Tensor:
    """Zero-RoPE exact closed-form log-odds attention supporting `sp.p` weighting (100% parity with
    `d5_gt/run_d5_opt_v2.py` when `sp.p < 1.0`, and 100% parity with `v6` when `sp.p == 1.0`)."""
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
    tau = 0.15
    for sp in spans:
        sl = slice(sp.start, sp.end)
        p_w = float(sp.p)
        ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)
        if not per_head:
            ev_mass = ev_mass.mean(dim=1, keepdim=True)
        ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
        eff_tau = 1.0 - p_w * (1.0 - tau)
        ratio = (eff_tau * (1.0 - ev_mass)) / (1.0 - eff_tau * ev_mass).clamp_min(1e-6)
        bias = torch.log(ratio.clamp(math.exp(-8.0), eff_tau))
        logits[..., sl] += bias

    attn_w = logits.softmax(dim=-1).to(v.dtype)
    out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d)
    return out.transpose(1, 2).contiguous()


@torch.inference_mode()
def replay_exact_early_mp(
    model,
    prefix: torch.Tensor,
    work,
    spans: Sequence[Span],
    first: int,
    mode: str,
    cap: int = 512,
    chunk: int = 64,
) -> int:
    """Multi-GPU safe exact replica of `c8_d5.engine.replay_opt` with `early` schedule."""
    if not spans:
        return 0
    n = prefix.size(1)
    end = spans[-1].end
    pos = tuple(range(end, min(n, end + cap)))
    if not pos:
        return 0
    in_dev = model.get_input_embeddings().weight.device
    idx_cpu = torch.tensor(pos, dtype=torch.long)
    idx_by_dev: Dict[torch.device, torch.Tensor] = {}
    mask_cpu = causal_mask(idx_cpu, n, keys(work, 0).dtype)
    mask_by_dev: Dict[torch.device, torch.Tensor] = {}

    def _inject(m, q, k, v, attention_mask, **kwargs):
        i = m.layer_idx
        dev = keys(work, i).device
        if dev not in idx_by_dev:
            idx_by_dev[dev] = idx_cpu.to(dev)
            mask_by_dev[dev] = mask_cpu.to(dev)
        idx_d = idx_by_dev[dev]
        m_d = mask_by_dev[dev]
        keys(work, i).index_copy_(2, idx_d, k)
        values(work, i).index_copy_(2, idx_d, v)
        if i < first:
            return SDPA(m, q, keys(work, i), values(work, i), m_d, **dict(kwargs, is_causal=False))
        scale = kwargs.get("scaling") or m.scaling
        if q.size(2) <= chunk:
            return exact_odds_attend_weighted(q, keys(work, i), values(work, i), m_d, spans, scale, mode), None
        outs = []
        for s in range(0, q.size(2), chunk):
            e = min(q.size(2), s + chunk)
            outs.append(
                exact_odds_attend_weighted(
                    q[:, :, s:e], keys(work, i), values(work, i), m_d[:, :, s:e, :n], spans, scale, mode
                )
            )
        return torch.cat(outs, dim=1), None

    idx_in = idx_cpu.to(in_dev)
    with observe(model.model.layers, _inject):
        model(
            input_ids=prefix.to(in_dev).index_select(1, idx_in),
            attention_mask=mask_cpu.to(in_dev),
            position_ids=idx_in[None],
            cache_position=idx_in,
            use_cache=False,
            logits_to_keep=1,
        )
    return len(pos)


@torch.inference_mode()
def generate_weighted_mp(
    model,
    eos: set,
    work,
    last: torch.Tensor,
    spans: Sequence[Span],
    first: int,
    mode: str,
    max_new: int = 192,
) -> List[int]:
    """Decode greedy tokens with weighted `exact_odds_attend_weighted` (or unmodified SDPA if mode=='zero')."""
    in_dev = model.get_input_embeddings().weight.device
    cur = last.to(in_dev)
    out_ids: List[int] = []
    need_op = mode != "zero" and bool(spans)

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        m_d = None if attention_mask is None else attention_mask.to(q.device)
        return exact_odds_attend_weighted(q, k, v, m_d, spans, scale, mode), None

    cm = observe(model.model.layers[first:], _op) if need_op else torch.inference_mode()
    with cm:
        for _ in range(max_new):
            out = model(input_ids=cur, past_key_values=work, use_cache=True, logits_to_keep=1)
            work = out.past_key_values
            tk = int(out.logits[0, -1].argmax().item())
            if tk in eos:
                break
            out_ids.append(tk)
            cur = cur.new_tensor([[tk]])
    return out_ids


def cache_clone_mp(src):
    """Clone a DynamicCache directly on each layer's existing GPU device (zero PCIe copy)."""
    pairs = (
        [(l.keys, l.values) for l in src.layers]
        if (hasattr(src, "layers") and len(src.layers) > 0)
        else list(zip(src.key_cache, src.value_cache))
    )
    dst = transformers.DynamicCache()
    for li, (k0, v0) in enumerate(pairs):
        dst.update(k0.detach().clone(), v0.detach().clone(), li)
    return dst


def load_model_with_caps(weights: Path, gpu_mib_spec: str, max_gpu_mib: int, device: str):
    """Load exact bf16 SDPA model on 1 GPU or multi-GPU (`auto`) with strict zero-offload guard."""
    if gpu_mib_spec:
        caps = [int(x.strip()) for x in gpu_mib_spec.split(",") if x.strip()]
        max_mem = {i: f"{m}MiB" for i, m in enumerate(caps)}
        m = transformers.AutoModelForCausalLM.from_pretrained(
            weights,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
        dmap = getattr(m, "hf_device_map", None) or {}
        bad = {k: str(v) for k, v in dmap.items() if str(v) in ("cpu", "disk", "meta")}
        if bad:
            raise RuntimeError(f"Refusing CPU/disk offload ({len(bad)} modules): caps={caps}")
        return m
    if max_gpu_mib > 0:
        return load_model_mp(weights, max_gpu_mib=max_gpu_mib)
    return (
        transformers.AutoModelForCausalLM.from_pretrained(
            weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )


def span_overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(D3_ALIAS.keys()), required=True)
    ap.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all328", "all"), default="all328")
    ap.add_argument("--max-gpu-mib", type=int, default=0)
    ap.add_argument("--gpu-mib", type=str, default="", help="Comma-separated per-GPU MiB caps, e.g. 10500,7500")
    ap.add_argument("--cpu-base", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--d3-thresh", type=float, default=0.50)
    ap.add_argument("--call-thresh", type=float, default=0.50)
    ap.add_argument("--qk-tau", type=float, default=0.60)
    ap.add_argument("--qk-floor", type=float, default=1e-7)
    ap.add_argument("--cap", type=int, default=512)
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
    alias = D3_ALIAS[args.model]
    bundle_path = root / f"results/contextpollute_v4_{alias}/v4_method_bundle.pt"
    gate_path = root / f"results/contextpollute_v7_elegant_{alias}/d3_listwise_gate.pt"
    if not bundle_path.exists() or not gate_path.exists():
        raise FileNotFoundError(f"Missing D3 checkpoints for {args.model}: {bundle_path}, {gate_path}")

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

    print(f"[D3+D5 Aligned] {args.model}/{ds}/{args.batch}: {len(kept)} pairs", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)

    missing_kept = [item for item in kept if not (args.resume and (rows_dir / f"{item[2]['id']}.json").exists())]
    print(f"[D3+D5 Aligned] Remaining rows: {len(missing_kept)}/{len(kept)}", flush=True)

    if missing_kept:
        torch.manual_seed(17043)
        torch.set_float32_matmul_precision("highest")
        det = Detector(bundle_path, gate_path)

        model = load_model_with_caps(weights, args.gpu_mib, args.max_gpu_mib, args.device)
        layer_devs = [next(layer.parameters()).device for layer in model.model.layers]
        in_dev = model.get_input_embeddings().weight.device

        eos = collect_eos_ids(tok)
        n_layers = len(model.model.layers)
        first = int(n_layers * 0.15)
        theta = float(model.config.rope_theta)
        budget = 192
        t_start = time.time()
        print(
            f"[D3+D5 Aligned] Loaded {args.model} ({n_layers}L, first={first}, theta={theta}) "
            f"D3 decision={det.decision}, rcpt={det.layers} devices={sorted(set(str(d) for d in layer_devs))}",
            flush=True,
        )

        with torch.inference_mode():
            for num, (idx, sp_tag, row, prompts, hit, ref) in enumerate(missing_kept, 1):
                uid = row["id"]
                tools = row.get("current_tools") or row.get("tools") or None
                schema_map = _build_tool_schema_map(tools)
                gt_info = oracle(row, prompts["polluted"]) if ds == "cp" else None
                gt_tok_span = (gt_info[0], gt_info[1]) if gt_info is not None else None
                views_out = {}

                for side in ("polluted", "clean"):
                    p = prompts[side]
                    toks = torch.tensor([p.tokens], device=in_dev, dtype=torch.long)
                    prefix, last = toks[:, :-1], toks[:, -1:]
                    n_pref = prefix.size(1)

                    # 1. Chunked prefill + D3 prefix hidden states (exact parity with v6-pure)
                    t0 = sync_all_cuda()
                    with probe_states_chunked(model.model.layers, det.layers) as pre_b:
                        if args.prefill_chunk > 0 and n_pref > args.prefill_chunk:
                            base_gpu = None
                            for s in range(0, n_pref, args.prefill_chunk):
                                out_p = model(
                                    input_ids=prefix[:, s : min(n_pref, s + args.prefill_chunk)],
                                    past_key_values=base_gpu,
                                    use_cache=True,
                                    logits_to_keep=1,
                                )
                                base_gpu = out_p.past_key_values
                                del out_p
                        else:
                            base_gpu = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                    pre_h = concat_probes(pre_b)
                    t1 = sync_all_cuda()
                    prefill_ms = (t1 - t0) * 1000.0

                    use_cpu_kv = args.cpu_base
                    if use_cpu_kv:
                        base_ref = cache_to_cpu(base_gpu)
                        del base_gpu
                        torch.cuda.empty_cache()

                        def _new_work():
                            return cache_from_cpu(base_ref, layer_devs)
                    else:
                        base_ref = base_gpu

                        def _new_work():
                            return cache_clone_mp(base_ref)

                    # 2. Provisional last-token pass for D3 query states + QK query capture
                    tp0 = sync_all_cuda()
                    live_work = _new_work()
                    with probe_states_chunked(model.model.layers, det.layers + [det.decision]) as hq_b, \
                            capture_queries(model.model.layers, first) as queries:
                        live = model(
                            input_ids=last,
                            past_key_values=live_work,
                            use_cache=True,
                            logits_to_keep=1,
                        ).past_key_values
                    hq_h = concat_probes(hq_b)

                    # Exact D3 scoring (both thresholded selection AND raw listwise turn ranking)
                    p_call, d3_selected = det.select(
                        p.messages, p.bounds, n_pref, pre_h, hq_h, args.d3_thresh, args.call_thresh
                    )
                    d3_spans = tuple(d3_selected)
                    units = score_units_d3(
                        p.messages,
                        p.bounds,
                        n_pref,
                        [pre_h[i] for i in det.layers],
                        det.rank,
                        build_atomic_tool_turns,
                        hq_list=[hq_h[i][-1] for i in det.layers],
                    )
                    tp1 = sync_all_cuda()
                    d3_probe_ms = (tp1 - tp0) * 1000.0

                    # QK adaptive age search (exact `d5_replay.qk` protocol)
                    tq0 = sync_all_cuda()
                    qk_details: List[Dict[str, Any]] = []
                    if d3_spans:
                        bg, ev = partitions_mp(queries, live, d3_spans, GRID, theta)
                        qk_details = choose(bg, ev, GRID, args.qk_tau, args.qk_floor)
                    del live, queries, pre_h, hq_h
                    tq1 = sync_all_cuda()
                    qk_search_ms = (tq1 - tq0) * 1000.0

                    plans = age_plans([d["age"] for d in qk_details])

                    # 3. Vanilla draft generation (bit-for-bit identical to v6-pure)
                    tv0 = sync_all_cuda()
                    work0 = _new_work()
                    draft = generate_ids_v6(model, eos, work0, last, (), first, "zero", max_new=budget)
                    del work0
                    tv1 = sync_all_cuda()
                    vanilla_decode_ms = (tv1 - tv0) * 1000.0
                    txt0 = tok.decode(draft, skip_special_tokens=True)
                    lvl0 = tool_schema_level(txt0, schema_map)
                    lvl_memo: Dict[str, int] = {txt0: lvl0}

                    def _sg(text: str, trig: bool) -> Tuple[str, bool]:
                        if not trig or text == txt0:
                            return txt0, False
                        if text not in lvl_memo:
                            lvl_memo[text] = tool_schema_level(text, schema_map)
                        return (txt0, False) if lvl_memo[text] < lvl0 else (text, True)

                    arm_texts: Dict[str, str] = {"vanilla": txt0}
                    arm_trig: Dict[str, int] = {"vanilla": 0}
                    arm_branch: Dict[str, str] = {"vanilla": "none"}

                    def _emit(name: str, text: str, trig: bool, br: str) -> None:
                        arm_texts[name] = text
                        arm_trig[name] = int(trig)
                        arm_branch[name] = br
                        ts, trs = _sg(text, trig)
                        arm_texts[f"{name}_sg"] = ts
                        arm_trig[f"{name}_sg"] = int(trs)
                        arm_branch[f"{name}_sg"] = br if trs else "sg_veto"

                    # 4. Classic D3 + D5 RoPE arms (with exact reuse deduplication)
                    d5_memo: Dict[Tuple[Optional[str], str], str] = {}
                    timing_extra: Dict[str, Optional[float]] = {
                        "fixed_both_ms": None,
                        "fixed_decode_ms": None,
                        "qk_both_ms": None,
                        "exact_tau15_early_ms": None,
                        "v6_head_r0_ms": None,
                        "v6_audit_ms": None,
                    }

                    def _run_d5(aname: str, replay_p: Optional[str], decode_p: str) -> Tuple[str, bool]:
                        if not d3_spans:
                            return txt0, False
                        cut = cut_for(d3_spans, n_pref, args.cap)
                        eff_replay_p = None if (replay_p is None or cut >= n_pref) else replay_p
                        r_ages = None if eff_replay_p is None else plans[eff_replay_p]
                        d_ages = plans[decode_p]
                        if (r_ages is None or not any(r_ages)) and not any(d_ages):
                            return txt0, False
                        key = (r_ages, d_ages)
                        if key not in d5_memo:
                            ta = sync_all_cuda()
                            work, _ = prepare_d5_mp(
                                model, _new_work, base_ref, prefix, d3_spans, plans,
                                eff_replay_p, decode_p, first, theta, cap=args.cap,
                            )
                            ids_new = generate_ids_v6(model, eos, work, last, (), first, "zero", max_new=budget)
                            del work
                            tb = sync_all_cuda()
                            d5_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                            if f"{aname}_ms" in timing_extra and timing_extra[f"{aname}_ms"] is None:
                                timing_extra[f"{aname}_ms"] = (tb - ta) * 1000.0
                        active = bool((r_ages is not None and any(r_ages)) or any(d_ages))
                        return d5_memo[key], active

                    t_fb, a_fb = _run_d5("fixed_both", "fixed", "fixed")
                    _emit("d3_fixed_both", t_fb, a_fb, "d3_fixed_both" if a_fb else "none")

                    t_fd, a_fd = _run_d5("fixed_decode", None, "fixed")
                    _emit("d3_fixed_decode", t_fd, a_fd, "d3_fixed_decode" if a_fd else "none")

                    t_qb, a_qb = _run_d5("qk_both", "qk", "qk")
                    _emit("d3_qk_both", t_qb, a_qb, "d3_qk_both" if a_qb else "none")

                    t_ef, a_ef = _run_d5("eligible_fixed", "eligible", "eligible")
                    _emit("d3_eligible_fixed", t_ef, a_ef, "d3_eligible_fixed" if a_ef else "none")

                    # 5. Upgraded D3 + Zero-RoPE `exact_tau15` + `early 512` replay (exact `c8_d5` parity)
                    if d3_spans:
                        te0 = sync_all_cuda()
                        work_e = _new_work()
                        replay_exact_early_mp(model, prefix, work_e, d3_spans, first, "exact_tau15", cap=args.cap)
                        ids_e = generate_weighted_mp(
                            model, eos, work_e, last, d3_spans, first, "exact_tau15", max_new=budget
                        )
                        del work_e
                        te1 = sync_all_cuda()
                        timing_extra["exact_tau15_early_ms"] = (te1 - te0) * 1000.0
                        txt_e = tok.decode(ids_e, skip_special_tokens=True)
                        _emit("d3_exact_tau15_early", txt_e, True, "d3_early")
                    else:
                        _emit("d3_exact_tau15_early", txt0, False, "none")

                    # 6. Bridge Arms: D3 + v6 Stage 3 (`exact_tau15_head` decode-only, replay=0)
                    #    AND D3 + v6 Stage 2+3 (single-pass thermodynamic audit + decode-only repair)
                    d3_bin = tuple(Span(sp.start, sp.end, 1.0) for sp in d3_spans)
                    ranked_units = sorted(units, key=lambda u: (u[1], u[0][0]), reverse=True)
                    r_sp1 = (Span(ranked_units[0][0][0], ranked_units[0][0][1], 1.0),) if ranked_units else ()
                    r_sp2 = (Span(ranked_units[1][0][0], ranked_units[1][0][1], 1.0),) if len(ranked_units) >= 2 else ()

                    regen_v6_memo: Dict[Tuple[Span, ...], str] = {}

                    def _regen_v6(sps: Tuple[Span, ...], record_ms: bool = False) -> str:
                        if not sps:
                            return txt0
                        if sps not in regen_v6_memo:
                            check_spans(sps, n_pref)
                            tr0 = sync_all_cuda()
                            work_r = _new_work()
                            ids_r = generate_ids_v6(
                                model, eos, work_r, last, sps, first, "exact_tau15_head", max_new=budget
                            )
                            del work_r
                            tr1 = sync_all_cuda()
                            if record_ms and timing_extra["v6_head_r0_ms"] is None:
                                timing_extra["v6_head_r0_ms"] = (tr1 - tr0) * 1000.0
                            regen_v6_memo[sps] = tok.decode(ids_r, skip_special_tokens=True)
                        return regen_v6_memo[sps]

                    # 6a. D3 spans + v6 Stage 3 decode-only (NO thermodynamic audit)
                    if d3_bin:
                        txt_h0 = _regen_v6(d3_bin, record_ms=True)
                        _emit("d3_v6_head_r0", txt_h0, True, "d3_head_r0")
                    else:
                        _emit("d3_v6_head_r0", txt0, False, "none")

                    # 6b. Single-pass v6 thermodynamic audit on D3 spans & D3 ranker top-1/top-2
                    act_in, _ = audit_input(last.cpu(), draft, budget)
                    mask = _causal_action_mask(n_pref, act_in.size(1), torch.device("cpu"), torch.bfloat16)
                    ctrl_logits: Optional[torch.Tensor] = None
                    audit_memo: Dict[Tuple[Span, ...], Dict[str, Any]] = {}

                    def _audit_v6(sps: Tuple[Span, ...]) -> Dict[str, Any]:
                        nonlocal ctrl_logits
                        if sps not in audit_memo:
                            if ctrl_logits is None:
                                bw0 = _new_work()
                                ctrl_logits = audit_logits_v6(model, bw0, act_in, mask, (), first, "exact_tau15_head")
                                del bw0
                            tau0 = sync_all_cuda()
                            bw = _new_work()
                            cf_logits = audit_logits_v6(model, bw, act_in, mask, sps, first, "exact_tau15_head")
                            del bw
                            tau1 = sync_all_cuda()
                            if timing_extra["v6_audit_ms"] is None:
                                timing_extra["v6_audit_ms"] = (tau1 - tau0) * 1000.0
                            audit_memo[sps] = compare_v6(ctrl_logits, cf_logits, draft, eos)
                        return audit_memo[sps]

                    # D3 thresholded spans gated by v6 single-pass thermodynamic audit
                    if d3_bin:
                        a_d3 = _audit_v6(d3_bin)
                        if a_d3["ok_kl_only"]:
                            _emit("d3_v6_thermo_kl", _regen_v6(d3_bin), True, "d3_thermo")
                        else:
                            _emit("d3_v6_thermo_kl", txt0, False, "none")
                        if a_d3["ok_kl_dh"]:
                            _emit("d3_v6_thermo_kldh0", _regen_v6(d3_bin), True, "d3_thermo")
                        else:
                            _emit("d3_v6_thermo_kldh0", txt0, False, "none")
                    else:
                        _emit("d3_v6_thermo_kl", txt0, False, "none")
                        _emit("d3_v6_thermo_kldh0", txt0, False, "none")

                    # D3 listwise turn ranker + v6 k2_pure single-pass thermodynamic audit (supervised Stage 1 ceiling)
                    for nm_r, pkey in (("d3_rank_v6_thermo_kl", "ok_kl_only"), ("d3_rank_v6_thermo_kldh0", "ok_kl_dh")):
                        if not r_sp1:
                            _emit(nm_r, txt0, False, "none")
                            continue
                        a1 = _audit_v6(r_sp1)
                        if a1[pkey]:
                            _emit(nm_r, _regen_v6(r_sp1), True, "top1")
                        elif (not a1["flip"]) and r_sp2:
                            a2 = _audit_v6(r_sp2)
                            if a2[pkey]:
                                _emit(nm_r, _regen_v6(r_sp2), True, "top2")
                            else:
                                _emit(nm_r, txt0, False, "none")
                        else:
                            _emit(nm_r, txt0, False, "none")

                    # Grade unique texts once
                    graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                    arm_res = {
                        k: dict(graded_memo[v], triggered=arm_trig[k], branch=arm_branch[k])
                        for k, v in arm_texts.items()
                    }

                    # Detection accuracy telemetry on CP polluted & clean views
                    sel_list = [[sp.start, sp.end, round(float(sp.p), 4)] for sp in d3_spans]
                    top1_span = [ranked_units[0][0][0], ranked_units[0][0][1], round(float(ranked_units[0][1]), 4)] if ranked_units else None
                    gt_hit_any = None
                    gt_hit_exact = None
                    gt_top1_exact = None
                    if side == "polluted" and gt_tok_span is not None:
                        gt_hit_any = any(span_overlaps((sp.start, sp.end), gt_tok_span) for sp in d3_spans)
                        gt_hit_exact = any((sp.start, sp.end) == gt_tok_span for sp in d3_spans)
                        gt_top1_exact = bool(ranked_units and ranked_units[0][0] == gt_tok_span)

                    views_out[side] = dict(
                        n_tokens=len(p.tokens),
                        n_units=len(units),
                        p_call=round(float(p_call), 5),
                        n_d3_selected=len(d3_spans),
                        d3_selected=sel_list,
                        d3_top1=top1_span,
                        gt_tok_span=list(gt_tok_span) if (side == "polluted" and gt_tok_span is not None) else None,
                        gt_hit_any=gt_hit_any,
                        gt_hit_exact=gt_hit_exact,
                        gt_top1_exact=gt_top1_exact,
                        qk_ages=[int(d["age"]) for d in qk_details],
                        draft_schema_lvl=lvl0,
                        timing_ms=dict(
                            prefill_ms=round(prefill_ms, 1),
                            d3_probe_ms=round(d3_probe_ms, 1),
                            qk_search_ms=round(qk_search_ms, 1),
                            vanilla_decode_ms=round(vanilla_decode_ms, 1),
                            **{k: (round(v, 1) if v is not None else None) for k, v in timing_extra.items()},
                        ),
                        arms=arm_res,
                    )

                    del base_ref
                    if use_cpu_kv or (num % 16 == 0):
                        torch.cuda.empty_cache()
                    if num % 16 == 0:
                        gc.collect()

                row_rec = dict(id=uid, split=sp_tag, family=family(ds, row), index=idx, views=views_out)
                save(rows_dir / f"{uid}.json", row_rec)
                if num == 1 or num % 16 == 0 or num == len(missing_kept):
                    print(
                        f"  [D3+D5 {args.model}/{ds} {num:3d}/{len(missing_kept)}] elapsed={time.time()-t_start:.0f}s",
                        flush=True,
                    )

    results = [json.loads((rows_dir / f"{r['id']}.json").read_text(encoding="utf8")) for _, _, r, _, _, _ in kept]
    full_summary: Dict[str, Any] = {
        "model": args.model,
        "dataset": ds,
        "batch": args.batch,
        "all": summarize_v6(results, f"{args.model}/{ds}/{args.batch}", compute_ci=True),
        "by_split": {},
    }
    if args.batch in ("both", "all328"):
        for sp in ("pilot", "check", "fresh"):
            sub = [r for r in results if r["split"] == sp]
            if sub:
                full_summary["by_split"][sp] = summarize_v6(sub, f"{args.model}/{ds}/{sp}", compute_ci=True)
    save(args.out / "summary.json", full_summary)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
