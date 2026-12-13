#!/usr/bin/env python3
"""Route 3: Counterfactual Value-of-Intervention (VoI) Gate (Self-Supervised, Zero-Leakage).

Instead of training D3 on synthetic pollution span labels (which teaches surface format cues
and forces 96% Clean FP via group-centering), Route 3 trains an UN-CENTERED (absolute) gate
directly on **causal intervention gain**:
  - Stage 1 (`--stage label`, strictly on `val.jsonl`, both polluted & clean views):
      For each candidate historical unit `i`, run paired `vanilla` vs `D5(-4096 on unit i)`.
      Assign causal VoI label:
        * y = 1 (positive): intervening on unit `i` flips wrong -> correct (weight = w_fix)
        * y = 0 (harmful) : intervening on unit `i` breaks correct -> wrong (weight = w_harm > 1)
        * y = 0 (neutral) : clean view or no improvement (weight = 1.0)
      Save rich per-unit feature records (`[h_cur, h_u, raw_mass, v_weighted_mass, entity_recall,
      dec_margin, dec_entropy]`) to a `.pt` dataset.
  - Stage 2 (`--stage fit`):
      Fit `VoIBilinearGate` (low-rank bilinear interaction + native attention/entity/margin scalars,
      NO dialogue group-centering!) with asymmetric BCE loss that heavily penalizes harming
      already-correct or clean turns. Auto-calibrates threshold `tau` on held-out val seeds to
      maximize `Net_Gain = Fix_Rate - lambda_harm * Harm_Rate`.
  - Stage 3 (`--stage eval`):
      Evaluate `vanilla`, `r3_voi_gate_d5`, and `r3_voi_gate_replay` (VoI Gate + Prefix Replay
      onto untouched original KV for argument generation) on `test_ood_600.jsonl` (`polluted,clean`).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    compute_unit_attention_attribution,
    entity_jaccard_and_recall,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    logits_margin_and_entropy,
    offload_kv_to_cpu,
    print_dual_view_summary,
)
from run_r1_lazy_reverse_check import decode_until_tool_name_or_end, replay_prefix_and_continue


class VoIBilinearGate(nn.Module):
    """Absolute (non-group-centered) Value-of-Intervention gate fusing hidden geometry
    with native attention, entity overlap, and decision-margin scalars.
    """

    def __init__(self, hidden_dim: int, rank: int = 32, n_scalar_feats: int = 5) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.n_scalar_feats = int(n_scalar_feats)

        self.q_proj = nn.Linear(hidden_dim, rank, bias=False)
        self.u_proj = nn.Linear(hidden_dim, rank, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(rank + n_scalar_feats),
            nn.Linear(rank + n_scalar_feats, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, h_cur: torch.Tensor, h_unit: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """
        h_cur:   [N, H]
        h_unit:  [N, H]
        scalars: [N, 5] -> [raw_mass, v_weighted_mass, entity_recall, dec_margin, dec_entropy]
        Returns raw logits [N].
        """
        hq = F.normalize(self.q_proj(h_cur), dim=-1)
        hu = F.normalize(self.u_proj(h_unit), dim=-1)
        inter = hq * hu  # [N, rank]
        x = torch.cat([inter, scalars], dim=-1)
        return self.head(x).squeeze(-1)


def fit_voi_gate_model(
    h_cur: torch.Tensor,
    h_unit: torch.Tensor,
    scalars: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    *,
    rank: int = 32,
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> Tuple[VoIBilinearGate, Dict[str, Any]]:
    """Train VoIBilinearGate with asymmetric weighted BCE and calibrate threshold."""
    torch.manual_seed(seed)
    N, H = h_cur.shape
    sc_mean = scalars.mean(dim=0, keepdim=True)
    sc_std = scalars.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-4)
    sc_norm = (scalars - sc_mean) / sc_std

    gate = VoIBilinearGate(hidden_dim=H, rank=rank, n_scalar_feats=scalars.shape[1])
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)

    gate.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = gate(h_cur, h_unit, sc_norm)
        loss_vec = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        loss = (loss_vec * weights).mean()
        loss.backward()
        opt.step()

    gate.eval()
    with torch.no_grad():
        probs = torch.sigmoid(gate(h_cur, h_unit, sc_norm)).cpu().numpy()
    y_np = labels.cpu().numpy()
    w_np = weights.cpu().numpy()

    # Diagnostic in-sample threshold only. stage_fit uses grouped OOF probabilities.
    best_tau, best_obj = 0.50, -1e9
    for tau in np.linspace(0.25, 0.85, 25):
        pred = probs >= tau
        tp = float(((pred) & (y_np > 0.5)).sum())
        fp_weighted = float(w_np[(pred) & (y_np < 0.5)].sum())
        obj = tp - 1.5 * fp_weighted
        if obj > best_obj:
            best_obj = obj
            best_tau = float(tau)

    meta = {
        "hidden_dim": int(H),
        "rank": int(rank),
        "n_scalar_feats": int(scalars.shape[1]),
        "sc_mean": sc_mean.squeeze(0).cpu(),
        "sc_std": sc_std.squeeze(0).cpu(),
        "calibrated_tau": round(best_tau, 4),
        "n_train": int(N),
        "n_pos": int((y_np > 0.5).sum()),
        "n_neg": int((y_np < 0.5).sum()),
    }
    return gate, meta


def _extract_unit_mean_hidden(last_hidden_seq: torch.Tensor, span: Tuple[int, int]) -> torch.Tensor:
    """last_hidden_seq: [1, T, H] -> mean pooled [H]."""
    T = last_hidden_seq.shape[1]
    s, e = max(0, int(span[0])), min(T, int(span[1]))
    if s >= e:
        return torch.zeros(last_hidden_seq.shape[-1], dtype=torch.float32)
    return last_hidden_seq[0, s:e, :].float().mean(dim=0).cpu()


def stage_label(args: argparse.Namespace) -> None:
    """Stage 1: Generate counterfactual VoI labels on val.jsonl (strictly zero-leakage)."""
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import (
        build_context_units,
        clone_past_key_values,
        load_contextpollute_eval,
    )
    from d3_rope_unified import greedy_decode_plain
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    raw_samples = [json.loads(line) for line in open(args.val_data, encoding="utf-8") if line.strip()]
    if args.label_samples > 0:
        raw_samples = raw_samples[: args.label_samples]

    h_cur_list: List[torch.Tensor] = []
    h_unit_list: List[torch.Tensor] = []
    scalar_list: List[List[float]] = []
    label_list: List[float] = []
    weight_list: List[float] = []
    meta_rows: List[Dict[str, Any]] = []

    for idx, sample in enumerate(raw_samples):
        if idx % args.num_shards != args.shard_idx:
            continue
        for vw in ("polluted", "clean"):
            ctx_key = "polluted_context" if vw == "polluted" else "original_context"
            messages = sample.get(ctx_key)
            if not messages:
                continue
            units, full_ids = build_context_units(tokenizer, messages, sample.get("current_tools") or sample.get("tools"))
            if not units or (args.max_length > 0 and len(full_ids) > args.max_length):
                continue
            prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
            user_text = get_current_user_text(messages)
            unit_spans = [(int(u["start"]), int(u["end"])) for u in units]

            with torch.no_grad():
                pre_out = model.model(
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                    use_cache=True,
                    output_hidden_states=False,
                )
            base_kv = pre_out.past_key_values
            seq_hidden = pre_out.last_hidden_state.detach().cpu()  # [1, T, H]
            del pre_out

            if args.offload_base_kv:
                base_kv = offload_kv_to_cpu(base_kv)
            kv_probe = clone_kv_to_device(base_kv, dev, clone_past_key_values)
            step_out, q_by_layer, h_cur_t = capture_q_and_hidden_on_step(
                model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_probe
            )
            dec_margin, dec_ent = logits_margin_and_entropy(step_out.logits[0, -1, :])
            attn_stats = compute_unit_attention_attribution(
                q_by_layer, kv_probe, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
            )
            free_kv(kv_probe)

            # Vanilla outcome
            kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
            van_txt = greedy_decode_plain(model, tokenizer, last_id, kv_van, max_new_tokens=args.max_new_tokens)
            free_kv(kv_van)
            van_ok = bool(evaluate_sample(sample, van_txt).get("behavior_correct", False))

            # Counterfactual leave-one-unit-aged check on top-K highest-attention units (fast & high-signal)
            ranked_u = sorted(
                range(len(units)), key=lambda i: attn_stats["v_weighted_mass"][i], reverse=True
            )[: args.max_label_units_per_sample]

            for ui in ranked_u:
                u = units[ui]
                sp = (int(u["start"]), int(u["end"]))
                u_txt = get_unit_text_from_ids(tokenizer, full_ids, sp)
                _, ent_rec = entity_jaccard_and_recall(user_text, u_txt)

                kv_cf = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                apply_rope_shift_inplace(
                    kv_cf, [(sp, 1.0)], delta_pos=args.delta_pos,
                    rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                )
                cf_txt = greedy_decode_plain(model, tokenizer, last_id, kv_cf, max_new_tokens=args.max_new_tokens)
                free_kv(kv_cf)
                cf_ok = bool(evaluate_sample(sample, cf_txt).get("behavior_correct", False))

                if (not van_ok) and cf_ok:
                    y, w, outcome = 1.0, float(args.w_fix), "fix"
                elif van_ok and (not cf_ok):
                    y, w, outcome = 0.0, float(args.w_harm), "harm"
                else:
                    y, w, outcome = 0.0, (1.5 if vw == "clean" else 1.0), "neutral"

                h_cur_list.append(h_cur_t.squeeze(0).cpu())
                h_unit_list.append(_extract_unit_mean_hidden(seq_hidden, sp))
                scalar_list.append([
                    float(attn_stats["raw_mass"][ui]),
                    float(attn_stats["v_weighted_mass"][ui]),
                    float(ent_rec),
                    float(dec_margin),
                    float(dec_ent),
                ])
                label_list.append(y)
                weight_list.append(w)
                meta_rows.append({"idx": idx, "id": sample["id"], "seed_id": sample["provenance"]["seed_id"], "view": vw, "unit": ui, "outcome": outcome})

            free_kv(base_kv)
            del seq_hidden

        if (idx + 1) % 20 == 0:
            n_fix = sum(1 for m in meta_rows if m["outcome"] == "fix")
            n_harm = sum(1 for m in meta_rows if m["outcome"] == "harm")
            print(f"[R3-label] {idx+1}/{len(raw_samples)} samples | rows={len(label_list)} fix={n_fix} harm={n_harm}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ds_path = Path(args.voi_dataset)
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "h_cur": torch.stack(h_cur_list),
            "h_unit": torch.stack(h_unit_list),
            "scalars": torch.tensor(scalar_list, dtype=torch.float32),
            "labels": torch.tensor(label_list, dtype=torch.float32),
            "weights": torch.tensor(weight_list, dtype=torch.float32),
            "meta_rows": meta_rows,
        },
        ds_path,
    )
    print(f"[R3-label] Saved VoI dataset -> {ds_path} (N={len(label_list)})")


def stage_fit(args: argparse.Namespace) -> None:
    ds = torch.load(args.voi_dataset, map_location="cpu", weights_only=True)
    gate, meta = fit_voi_gate_model(
        ds["h_cur"], ds["h_unit"], ds["scalars"], ds["labels"], ds["weights"],
        rank=args.rank, epochs=args.epochs, lr=args.lr,
    )
    # Keep all views and all historical units of each seed together.
    groups = [row["seed_id"] for row in ds["meta_rows"]]
    seeds = sorted(set(groups))
    if len(seeds) < 5:
        raise ValueError("Need at least five validation seeds for grouped calibration")
    np.random.default_rng(1221).shuffle(seeds)
    fold_for = {sid: i % 5 for i, sid in enumerate(seeds)}
    fold = torch.tensor([fold_for[x] for x in groups])
    oof = torch.full_like(ds["labels"], float("nan"))
    for j in range(5):
        train, test = fold != j, fold == j
        probe, params = fit_voi_gate_model(
            *(ds[k][train] for k in ("h_cur", "h_unit", "scalars", "labels", "weights")),
            rank=args.rank, epochs=args.epochs, lr=args.lr,
        )
        with torch.no_grad():
            features = (ds["scalars"][test] - params["sc_mean"]) / params["sc_std"]
            oof[test] = probe(ds["h_cur"][test], ds["h_unit"][test], features).sigmoid()
    if not torch.isfinite(oof).all():
        raise ValueError("Invalid OOF probabilities")
    def objective(tau):
        yes = oof >= tau
        fixes = (yes & (ds["labels"] > 0.5)).sum().item()
        cost = ds["weights"][yes & (ds["labels"] < 0.5)].sum().item()
        return fixes - 1.5 * cost, float(tau)
    value, chosen = max(objective(tau) for tau in np.linspace(0.25, 0.85, 25))
    meta.update(calibrated_tau=round(chosen, 4), calibration="grouped_oof_5",
                n_seeds=len(seeds), oof_objective=value)
    audit = dict(threshold=meta["calibrated_tau"], n_seeds=len(seeds),
                 objective=value, n_pos=meta["n_pos"], folds=fold_for,
                 oof_probs=oof.tolist())
    Path(args.voi_ckpt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.voi_ckpt).with_suffix(".calibration.json").write_text(json.dumps(audit))
    ckpt_path = Path(args.voi_ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": gate.state_dict(), "meta": meta}, ckpt_path)
    print(
        f"[R3-fit] Saved VoI gate -> {ckpt_path} | "
        f"pos={meta['n_pos']}/{meta['n_train']} | calibrated_tau={meta['calibrated_tau']}"
    )


def stage_eval(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.voi_ckpt, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    gate = VoIBilinearGate(
        hidden_dim=meta["hidden_dim"], rank=meta["rank"], n_scalar_feats=meta["n_scalar_feats"]
    )
    gate.load_state_dict(ckpt["state_dict"])
    gate.eval()
    sc_mean = meta["sc_mean"].view(1, -1)
    sc_std = meta["sc_std"].view(1, -1)
    tau = float(args.tau_override if args.tau_override > 0 else meta["calibrated_tau"])

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import (
        build_context_units,
        clone_past_key_values,
        load_contextpollute_eval,
    )
    from d3_rope_unified import greedy_decode_plain
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    raw_samples = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    shard_samples = [s for idx, s in enumerate(raw_samples) if idx % args.num_shards == args.shard_idx]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    done = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            key = (rec["sample_id"], rec["view"])
            if key in done:
                raise ValueError(f"Duplicate record {key}")
            done.add(key)
            records.append(rec)
    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for local_i, sample in enumerate(shard_samples):
            for vw in views:
                if (sample["id"], vw) in done:
                    continue
                ctx_key = "polluted_context" if vw == "polluted" else "original_context"
                messages = sample.get(ctx_key) or sample.get("messages")
                if not messages:
                    continue
                units, full_ids = build_context_units(tokenizer, messages, sample.get("current_tools") or sample.get("tools"))
                if args.max_length > 0 and len(full_ids) > args.max_length:
                    continue
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                user_text = get_current_user_text(messages)
                unit_spans = [(int(u["start"]), int(u["end"])) for u in units]

                with torch.no_grad():
                    pre_out = model.model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                        output_hidden_states=False,
                    )
                base_kv = pre_out.past_key_values
                seq_hidden = pre_out.last_hidden_state.detach().cpu()
                del pre_out

                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_probe = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                step_out, q_by_layer, h_cur_t = capture_q_and_hidden_on_step(
                    model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_probe
                )
                dec_margin, dec_ent = logits_margin_and_entropy(step_out.logits[0, -1, :])
                attn_stats = compute_unit_attention_attribution(
                    q_by_layer, kv_probe, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
                )
                free_kv(kv_probe)

                selected_spans: List[Tuple[Tuple[int, int], float]] = []
                unit_probs: List[float] = []
                if units:
                    hc = h_cur_t.squeeze(0).cpu().unsqueeze(0).expand(len(units), -1)
                    hu = torch.stack([_extract_unit_mean_hidden(seq_hidden, sp) for sp in unit_spans])
                    sc_rows = []
                    for ui, sp in enumerate(unit_spans):
                        u_txt = get_unit_text_from_ids(tokenizer, full_ids, sp)
                        _, ent_rec = entity_jaccard_and_recall(user_text, u_txt)
                        sc_rows.append([
                            float(attn_stats["raw_mass"][ui]),
                            float(attn_stats["v_weighted_mass"][ui]),
                            float(ent_rec),
                            float(dec_margin),
                            float(dec_ent),
                        ])
                    sc_t = (torch.tensor(sc_rows, dtype=torch.float32) - sc_mean) / sc_std
                    with torch.no_grad():
                        probs = torch.sigmoid(gate(hc, hu, sc_t)).tolist()
                    unit_probs = [round(float(p), 4) for p in probs]
                    for sp, pr in zip(unit_spans, probs):
                        if pr >= tau:
                            selected_spans.append((sp, float(pr)))
                del seq_hidden

                # 1. Vanilla
                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_txt = greedy_decode_plain(model, tokenizer, last_id, kv_van, max_new_tokens=args.max_new_tokens)
                van_ms = (time.perf_counter() - t0) * 1000.0
                free_kv(kv_van)

                if not selected_spans:
                    d5_txt, d5_ms = van_txt, van_ms
                    rep_txt, rep_ms = van_txt, van_ms
                else:
                    # 2. r3_voi_gate_d5 (full horizon D5 on VoI-selected spans)
                    t1 = time.perf_counter()
                    kv_d5 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    apply_rope_shift_inplace(
                        kv_d5, selected_spans, delta_pos=args.delta_pos,
                        rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                    )
                    d5_txt = greedy_decode_plain(model, tokenizer, last_id, kv_d5, max_new_tokens=args.max_new_tokens)
                    d5_ms = (time.perf_counter() - t1) * 1000.0
                    free_kv(kv_d5)

                    # 3. r3_voi_gate_replay (VoI Gate selects tool name under D5, replays onto clean KV for args)
                    t2 = time.perf_counter()
                    kv_p = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    apply_rope_shift_inplace(
                        kv_p, selected_spans, delta_pos=args.delta_pos,
                        rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                    )
                    probe = decode_until_tool_name_or_end(model, tokenizer, last_id, kv_p, max_probe_tokens=36)
                    free_kv(probe["kv_cache"])
                    if not probe["tool_name"]:
                        rep_txt = d5_txt
                    elif probe["finished"]:
                        rep_txt = tokenizer.decode(probe["gen_ids"], skip_special_tokens=True)
                    else:
                        kv_rep = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        rep_txt = replay_prefix_and_continue(
                            model, tokenizer, last_id, kv_rep, probe["gen_ids"],
                            max_new_tokens=args.max_new_tokens,
                        )
                        free_kv(kv_rep)
                    rep_ms = (time.perf_counter() - t2) * 1000.0

                free_kv(base_kv)
                arms_eval: Dict[str, Any] = {}
                for arm_k, txt, trig, ms in (
                    ("vanilla", van_txt, False, van_ms),
                    ("r3_voi_gate_d5", d5_txt, len(selected_spans) > 0, d5_ms),
                    ("r3_voi_gate_replay", rep_txt, len(selected_spans) > 0, rep_ms),
                ):
                    ev = evaluate_sample(sample, txt)
                    arms_eval[arm_k] = {
                        "behavior_correct": bool(ev.get("behavior_correct", False)),
                        "decision_correct": bool(ev.get("decision_correct", False)),
                        "tool_name_correct": bool(ev.get("tool_name_correct", False)),
                        "arg_exact_match": bool(ev.get("arg_exact_match", False)),
                        "triggered": bool(trig),
                        "ms": round(float(ms), 1),
                        "output": txt,
                    }

                rec = {
                    "sample_id": sample["id"],
                    "seed_id": sample["provenance"]["seed_id"],
                    "view": vw,
                    "voi_probs": unit_probs,
                    "tau": tau,
                    "arms": arms_eval,
                }
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

            if (local_i + 1) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if args.num_shards == 1:
        print_dual_view_summary(
            records,
            ["vanilla", "r3_voi_gate_d5", "r3_voi_gate_replay"],
            "Route 3: Counterfactual Value-of-Intervention (VoI) Gate",
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Route 3: Counterfactual VoI Gate")
    p.add_argument("--stage", type=str, choices=("label", "fit", "eval", "summarize"), required=True)
    p.add_argument("--val-data", type=str, default="third_party/Contextpollute/data/val.jsonl")
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--voi-dataset", type=str, default="results/contextpollute_v17_d3_replace/r3_voi_qwen8b/voi_val_dataset.pt")
    p.add_argument("--voi-ckpt", type=str, default="results/contextpollute_v17_d3_replace/r3_voi_qwen8b/voi_gate.pt")
    p.add_argument("--label-samples", type=int, default=200)
    p.add_argument("--max-label-units-per-sample", type=int, default=3)
    p.add_argument("--w-fix", type=float, default=3.0)
    p.add_argument("--w-harm", type=float, default=4.0)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--tau-override", type=float, default=0.0)
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    if args.stage == "label":
        stage_label(args)
    elif args.stage == "fit":
        stage_fit(args)
    elif args.stage == "eval":
        stage_eval(args)
    elif args.stage == "summarize":
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(
            recs,
            ["vanilla", "r3_voi_gate_d5", "r3_voi_gate_replay"],
            "Route 3: Counterfactual Value-of-Intervention (VoI) Gate",
        )


if __name__ == "__main__":
    main()
