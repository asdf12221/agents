#!/usr/bin/env python3
"""Multi-GPU Exact bf16 Trajectory Cache Extractor for Larger Models (7B–14B+).

Preserves 100% bit-exact mathematical parity with `experiments/agentflow_traj/extractor_traj.py`
(`NativeTrajExtractor`, 8 depth checkpoints, 12 domain-invariant features, `split_seed=142`,
identical `build_split_plan` and output `.pt` schema), while safely sharding layers across
multiple GPUs via HuggingFace `device_map="balanced"` + `max_memory` (zero quantization!).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from data_native import build_event_metadata, build_split_plan, render_native_spans
from extractor_traj import (
    TRAJ_FEAT_NAMES,
    _free_kv,
    _get_decoder_layers,
    _get_kv_tensors,
    _rotate_half,
    select_depth_checkpoints,
)

BENCH_PATHS: Dict[str, Tuple[str, str]] = {
    "cp": (
        "third_party/Contextpollute/data/val.jsonl",
        "third_party/Contextpollute/data/test_ood_600.jsonl",
    ),
    "bfcl": (
        "results/histoflow_v4_slim/data/bfcl_mt_train.jsonl",
        "results/histoflow_v4_slim/data/bfcl_mt_test.jsonl",
    ),
    "ipi": (
        "results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor_train.jsonl",
        "results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor_test.jsonl",
    ),
    "inj": (
        "results/histoflow_security_ipi/data/injecagent/injecagent_train.jsonl",
        "results/histoflow_security_ipi/data/injecagent/injecagent_test.jsonl",
    ),
}


def load_model_mp(model_path: str, max_gpu_mib: int = 6800):
    """Load a larger model in exact bf16 balanced across all visible GPUs."""
    n_gpu = torch.cuda.device_count()
    if n_gpu <= 1:
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
    max_mem = {i: f"{max_gpu_mib}MiB" for i in range(n_gpu)}
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="balanced",
        max_memory=max_mem,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    ).eval()
    return model


class MultiGPUNativeTrajExtractor:
    """Device-aware exact replica of `NativeTrajExtractor` supporting pipeline-sharded models."""

    def __init__(
        self,
        model: nn.Module,
        tok: Any,
        *,
        n_depth: int = 8,
        max_length: int = 8192,
    ) -> None:
        self.model = model.eval()
        self.tok = tok
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.checkpoints = select_depth_checkpoints(self.n_layers, n_points=n_depth)
        self.max_length = min(int(max_length), int(getattr(model.config, "max_position_embeddings", max_length)))

    @torch.inference_mode()
    def observe_view(
        self,
        input_ids: List[int],
        cand_spans: List[Tuple[int, int]],
    ) -> np.ndarray:
        seq_len = len(input_ids)
        m_cnt = len(cand_spans)
        k_cnt = len(self.checkpoints)
        assert m_cnt >= 1 and seq_len >= 4

        rep_pos = [max(0, min(seq_len - 2, int(e) - 1)) for (_, e) in cand_spans]
        q_indices = rep_pos + [seq_len - 1]
        q_idx_cpu = torch.tensor(q_indices, dtype=torch.long)

        captured_q: Dict[int, torch.Tensor] = {}
        captured_mlp: Dict[int, torch.Tensor] = {}
        captured_res: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []

        for li in self.checkpoints:
            layer = self.layers[li]
            attn = layer.self_attn

            def _mk_attn_pre(idx: int, mod: nn.Module):
                def _pre(_m: Any, args: Any, kwargs: Any) -> None:
                    hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    pos_emb = kwargs.get("position_embeddings", None)
                    if hs is None:
                        return
                    qi = q_idx_cpu.to(hs.device)
                    hs_sel = hs[:, qi, :]
                    hd = getattr(mod, "head_dim", None)
                    q = mod.q_proj(hs_sel)
                    if hd is None:
                        nh = getattr(mod, "num_heads", mod.config.num_attention_heads)
                        hd = q.shape[-1] // nh
                    n_hq = q.shape[-1] // hd
                    q = q.view(1, len(q_indices), n_hq, hd)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)
                    if pos_emb is not None:
                        cos, sin = pos_emb
                        c_s = cos[:, qi, :].unsqueeze(1).to(q.device)
                        s_s = sin[:, qi, :].unsqueeze(1).to(q.device)
                        q = (q * c_s) + (_rotate_half(q) * s_s)
                    captured_q[idx] = q.detach().float()
                return _pre

            def _mk_mlp_post(idx: int):
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    captured_mlp[idx] = t[0, -1, :].detach().float()
                return _post

            def _mk_layer_post(idx: int):
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    captured_res[idx] = t[0, -1, :].detach().float()
                return _post

            handles.append(attn.register_forward_pre_hook(_mk_attn_pre(li, attn), with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(_mk_mlp_post(li)))
            handles.append(layer.register_forward_hook(_mk_layer_post(li)))

        inp_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        kv = None
        try:
            out = self.model(input_ids=inp_t, use_cache=True, logits_to_keep=1)
            kv = out.past_key_values
            del out
        finally:
            for h in handles:
                h.remove()

        h_final_cpu = captured_res[self.checkpoints[-1]].cpu()

        masks_cpu = torch.zeros((m_cnt, seq_len), dtype=torch.bool)
        for i, (s, e) in enumerate(cand_spans):
            s_c = max(0, min(seq_len - 2, int(s)))
            e_c = max(s_c + 1, min(seq_len - 1, int(e)))
            masks_cpu[i, s_c:e_c] = True
        masks_f_cpu = masks_cpu.float()

        col_pos_cpu = torch.arange(seq_len).unsqueeze(0)
        causal_cpu = col_pos_cpu <= q_idx_cpu.unsqueeze(1)
        attn_logit_softcapping = getattr(self.model.config, "attn_logit_softcapping", None)

        z_out = torch.zeros((m_cnt, k_cnt, 12), dtype=torch.float32)
        prev_writes_cpu: Optional[torch.Tensor] = None

        try:
            for ki, li in enumerate(self.checkpoints):
                attn = self.layers[li].self_attn
                k_t, v_t = _get_kv_tensors(kv, li)
                dev_l = k_t.device
                q_rot = captured_q[li].to(dev_l)

                h_q, hd = q_rot.shape[1], q_rot.shape[3]
                h_kv = k_t.shape[1]
                k_len = k_t.shape[2]
                k_off = seq_len - k_len

                masks_w = (masks_f_cpu[:, k_off:] if k_off > 0 else masks_f_cpu).to(dev_l)
                ev_lens_w = masks_w.sum(dim=1).clamp_min(1.0)
                total_hist_w = ev_lens_w.sum().clamp_min(1.0)
                causal_w = (causal_cpu[:, k_off:] if k_off > 0 else causal_cpu).to(dev_l)

                g = max(1, h_q // h_kv)
                k_rep = k_t.float().repeat_interleave(g, dim=1) if g > 1 else k_t.float()
                scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))

                logits = torch.matmul(q_rot, k_rep.transpose(-1, -2))[0] * scaling
                if attn_logit_softcapping:
                    logits = float(attn_logit_softcapping) * torch.tanh(logits / float(attn_logit_softcapping))
                logits = logits.masked_fill(~causal_w.unsqueeze(0), float("-inf"))
                all_masked = ~causal_w.any(dim=-1)
                if all_masked.any():
                    logits[:, all_masked, :] = 0.0
                probs = F.softmax(logits, dim=-1)

                p_final = probs[:, -1, :]
                ev_head_mass = torch.matmul(masks_w, p_final.transpose(0, 1))
                ev_mass = ev_head_mass.mean(dim=1).clamp_min(1e-12)
                ev_head_max = ev_head_mass.amax(dim=1)

                hist_mass_sum = ev_mass.sum().clamp_min(1e-12)
                mean_ev_mass = ev_mass.mean().clamp_min(1e-12)
                uniform_density = hist_mass_sum / total_hist_w

                attn_enrichment = torch.log(((ev_mass / ev_lens_w) / uniform_density).clamp_min(1e-8))
                attn_share_rel = torch.log((ev_mass / mean_ev_mass).clamp_min(1e-8))
                head_focus = torch.log1p((ev_head_max / ev_mass).clamp_min(0.0))

                half = hd // 2
                b1, b2 = half // 3, (2 * half) // 3
                q_last = q_rot[0, :, -1:, :]
                k_ev_mean = torch.einsum("ms,hsd->hmd", masks_w / ev_lens_w.unsqueeze(1), k_rep[0])
                pair_prod = (q_last * k_ev_mean) * scaling
                pair_dot = pair_prod[..., :half] + pair_prod[..., half:]
                qk_mid = pair_dot[..., b1:b2].sum(dim=-1).mean(dim=0)
                qk_low = pair_dot[..., b2:].sum(dim=-1).mean(dim=0)
                rope_low_contrast = (qk_low - qk_mid) / (qk_low.abs() + qk_mid.abs() + 1.0)

                p_mean_q = probs.mean(dim=0)
                a_msg = torch.matmul(p_mean_q, masks_w.transpose(0, 1))
                a_q_to_k = a_msg[-1, :]
                a_k_to_i = torch.tril(a_msg[:-1, :], diagonal=-1)
                flow_2hop = torch.matmul(a_q_to_k.unsqueeze(0), a_k_to_i).squeeze(0).clamp_min(1e-12)
                mean_2hop = flow_2hop.mean().clamp_min(1e-12)
                multihop_flow_rel = torch.log((flow_2hop / mean_2hop).clamp_min(1e-8))
                indirect_to_direct = torch.log1p((flow_2hop / ev_mass).clamp_min(0.0))

                p_grp = p_final.view(h_kv, g, k_len)
                a_ev = masks_w[:, None, None, :] * p_grp.unsqueeze(0)
                v_f = v_t[0].float()
                parts = torch.einsum("ekgs,ksd->ekgd", a_ev, v_f).reshape(m_cnt, h_q * hd)
                o_w = attn.o_proj.weight
                w_proj = F.linear(parts.to(o_w.dtype), o_w).float()

                w_norm = w_proj.norm(dim=-1).clamp_min(1e-10)
                h_l = captured_res[li].to(dev_l)
                m_l = captured_mlp[li].to(dev_l)
                h_l_norm = h_l.norm().clamp_min(1e-10)

                write_share_rel = torch.log((w_norm / w_norm.mean().clamp_min(1e-10)).clamp_min(1e-8))
                write_to_res = torch.log((w_norm / h_l_norm).clamp_min(1e-8))
                cos_w_res = F.cosine_similarity(w_proj, h_l.unsqueeze(0).expand_as(w_proj), dim=-1)
                cos_w_mlp = F.cosine_similarity(w_proj, m_l.unsqueeze(0).expand_as(w_proj), dim=-1)

                if prev_writes_cpu is None:
                    cos_w_prev = torch.zeros_like(cos_w_res)
                else:
                    cos_w_prev = F.cosine_similarity(w_proj, prev_writes_cpu.to(dev_l), dim=-1)
                prev_writes_cpu = w_proj.detach().cpu()

                h_final_l = h_final_cpu.to(dev_l)
                h_rem = (h_final_l - h_l) if ki < k_cnt - 1 else h_final_l
                cos_w_final = F.cosine_similarity(w_proj, h_rem.unsqueeze(0).expand_as(w_proj), dim=-1)

                z_out[:, ki, :] = torch.stack(
                    (
                        attn_enrichment,
                        attn_share_rel,
                        head_focus,
                        rope_low_contrast,
                        multihop_flow_rel,
                        indirect_to_direct,
                        write_share_rel,
                        write_to_res,
                        cos_w_res,
                        cos_w_mlp,
                        cos_w_prev,
                        cos_w_final,
                    ),
                    dim=-1,
                ).cpu()
        finally:
            _free_kv(kv)
            captured_q.clear()
            captured_mlp.clear()
            captured_res.clear()

        arr = z_out.numpy().astype(np.float32)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)
        return arr

    def extract_view_record(
        self,
        msgs: Sequence[Dict[str, Any]],
        cand_indices: Sequence[int],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        full_ids, msg_spans = render_native_spans(self.tok, msgs, tools, max_length=self.max_length)
        if not full_ids or len(msg_spans) != len(msgs):
            return None
        cand_spans = [msg_spans[i] for i in cand_indices]
        if not all(e > s for (s, e) in cand_spans):
            return None
        z = self.observe_view(full_ids, cand_spans)
        meta = build_event_metadata(msgs, cand_indices, msg_spans)
        return {
            "traj": z,
            "ctx_inv": np.asarray(meta["ctx_inv"], dtype=np.float32),
            "same_role_peers": meta["same_role_peers"],
            "all_peers": meta["all_peers"],
            "raw_lengths": np.asarray(meta["raw_lengths"], dtype=np.float32),
            "roles": meta["roles"],
            "n_tokens": int(len(full_ids)),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["cp", "bfcl", "ipi", "inj"])
    ap.add_argument("--max-gpu-mib", type=int, default=6800)
    ap.add_argument("--n-depth", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--split-seed", type=int, default=142)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = [d for d in args.datasets if not (args.out_dir / f"{d}.pt").exists()]
    if not pending:
        print(f"[Extract-MP] All requested caches already exist in {args.out_dir}", flush=True)
        return

    print(f"[Extract-MP] Loading {args.model_path} across {torch.cuda.device_count()} GPUs (max {args.max_gpu_mib}MiB/GPU)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model = load_model_mp(args.model_path, max_gpu_mib=args.max_gpu_mib)
    if hasattr(model, "hf_device_map"):
        devs = sorted({str(v) for v in model.hf_device_map.values()})
        print(f"[Extract-MP] Loaded with device_map across {devs}", flush=True)
    ext = MultiGPUNativeTrajExtractor(model, tok, n_depth=args.n_depth, max_length=args.max_length)
    print(f"[Extract-MP] n_layers={ext.n_layers}, checkpoints={ext.checkpoints}", flush=True)

    for ds in pending:
        tr_rel, te_rel = BENCH_PATHS[ds]
        plan_items, plan_meta = build_split_plan(
            ROOT / tr_rel,
            ROOT / te_rel,
            split_seed=args.split_seed,
            strip_templates=False,
        )
        print(f"\n[Extract-MP] === {ds} === Plan: {plan_meta}", flush=True)
        records: List[Dict[str, Any]] = []
        skipped = 0
        t0 = time.time()
        for idx, item in enumerate(plan_items):
            clean_rec = ext.extract_view_record(item["clean_msgs"], item["clean_cand"], item["tools"])
            if clean_rec is None:
                skipped += 1
                continue
            rec: Dict[str, Any] = {
                "split": item["split"],
                "sid": item["sid"],
                "uid": item["uid"],
                "kind": item["kind"],
                "clean_hash": item["clean_hash"],
                "clean": clean_rec,
            }
            if item["split"] == "test":
                poll_rec = ext.extract_view_record(item["poll_msgs"], item["poll_cand"], item["tools"])
                if poll_rec is None:
                    skipped += 1
                    continue
                rec["polluted"] = poll_rec
                rec["positive"] = item["positive"]
            records.append(rec)

            if (idx + 1) % 64 == 0 or (idx + 1) == len(plan_items):
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"  [{ds}] {idx + 1}/{len(plan_items)} | kept={len(records)} skip={skipped} | {time.time() - t0:.1f}s",
                    flush=True,
                )

        out_cache = args.out_dir / f"{ds}.pt"
        payload = {
            "meta": {
                "model": args.model_path,
                "n_layers": ext.n_layers,
                "checkpoints": ext.checkpoints,
                "feat_names": list(TRAJ_FEAT_NAMES),
                "plan": plan_meta,
                "kept": len(records),
                "skipped": skipped,
            },
            "records": records,
        }
        torch.save(payload, out_cache)
        print(f"[Extract-MP] Saved -> {out_cache} (kept={len(records)}, skip={skipped}, {time.time() - t0:.1f}s)", flush=True)

    print("[Extract-MP] ALL DATASETS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
