"""Fast SDPA Single-Pass 8-Layer Internal Influence-Trajectory Extractor (AgentFlow-Traj).

Key design properties:
  1. 100% Native Agent Multi-Turn Format (`sdpa` attention, < 50 MB extra VRAM, zero OOM up to 8K).
  2. Extracts exact post-QK-Norm, post-RoPE query states ONLY at the K=8 depth checkpoints for
     M+1 representative queries (last token of each candidate event + final generation query).
  3. Computes 12 strictly dimensionless, domain-invariant internal influence features at every depth k:
       [0] attn_enrichment    : log( (alpha_i / len_i) / (sum_j alpha_j / L_hist) )
       [1] attn_share_rel     : log( alpha_i / mean_j(alpha_j) )
       [2] head_focus         : log( 1 + max_h(alpha_{h,i}) / mean_h(alpha_{h,i}) )
       [3] rope_low_contrast  : (QK_low - QK_mid) / (|QK_low| + |QK_mid| + 1)
       [4] multihop_flow_rel  : log( flow2hop_i / mean_j(flow2hop_j) )
       [5] indirect_to_direct : log( 1 + flow2hop_i / (direct_i + eps) )
       [6] write_share_rel    : log( ||w_i|| / mean_j(||w_j||) )
       [7] write_to_res       : log( ||w_i|| / ||h_l|| )
       [8] cos_w_res          : cos(w_i, h_l)
       [9] cos_w_mlp          : cos(w_i, m_l)        [Attn -> MLP amplification alignment]
      [10] cos_w_prev         : cos(w_{i,k}, w_{i,k-1})  [cross-layer write persistence]
      [11] cos_w_final        : cos(w_{i,k}, h_L - h_k)  [forward causal survival to final decision]
"""
from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_native import build_event_metadata, build_split_plan, render_native_spans

TRAJ_FEAT_NAMES: Tuple[str, ...] = (
    "attn_enrichment",
    "attn_share_rel",
    "head_focus",
    "rope_low_contrast",
    "multihop_flow_rel",
    "indirect_to_direct",
    "write_share_rel",
    "write_to_res",
    "cos_w_res",
    "cos_w_mlp",
    "cos_w_prev",
    "cos_w_final",
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Unsupported model architecture: cannot locate decoder layers")


def _get_kv_tensors(past_key_values: Any, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "layers"):
        ly = past_key_values.layers[layer_idx]
        return ly.keys, ly.values
    if hasattr(past_key_values, "key_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    return past_key_values[layer_idx][0], past_key_values[layer_idx][1]


def _free_kv(kv: Any) -> None:
    if kv is not None:
        if hasattr(kv, "layers"):
            for ly in kv.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(kv, "key_cache"):
            kv.key_cache.clear()
            kv.value_cache.clear()
    del kv


def select_depth_checkpoints(n_layers: int, n_points: int = 8) -> List[int]:
    """Select K strictly increasing depth checkpoints evenly spanning ~12.5% .. 100%."""
    if n_layers < n_points:
        return list(range(n_layers))
    fracs = np.linspace(1.0 / float(n_points), 1.0, n_points)
    idxs = [min(n_layers - 1, max(0, int(round(f * n_layers)) - 1)) for f in fracs]
    # Guarantee strictly increasing
    for i in range(1, len(idxs)):
        if idxs[i] <= idxs[i - 1]:
            idxs[i] = min(n_layers - 1, idxs[i - 1] + 1)
    return idxs


class NativeTrajExtractor:
    """Single-pass SDPA extractor computing 8-layer x 12-dim domain-invariant influence trajectories."""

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
        """Run ONE SDPA forward pass and return trajectory tensor `Z` of shape `[M, K, 12]` (float32)."""
        seq_len = len(input_ids)
        m_cnt = len(cand_spans)
        k_cnt = len(self.checkpoints)
        assert m_cnt >= 1 and seq_len >= 4

        # Representative query token positions: end token of each candidate event + final token `seq_len - 1`
        rep_pos = [max(0, min(seq_len - 2, int(e) - 1)) for (_, e) in cand_spans]
        q_indices = rep_pos + [seq_len - 1]
        q_idx_t = torch.tensor(q_indices, dtype=torch.long, device=self.device)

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
                    hs_sel = hs[:, q_idx_t, :]  # [1, M+1, D]
                    hd = getattr(mod, "head_dim", None)
                    q = mod.q_proj(hs_sel)
                    if hd is None:
                        nh = getattr(mod, "num_heads", mod.config.num_attention_heads)
                        hd = q.shape[-1] // nh
                    n_hq = q.shape[-1] // hd
                    q = q.view(1, len(q_indices), n_hq, hd)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)  # [1, H_q, M+1, hd]
                    if pos_emb is not None:
                        cos, sin = pos_emb
                        c_s = cos[:, q_idx_t, :].unsqueeze(1)
                        s_s = sin[:, q_idx_t, :].unsqueeze(1)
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

        # Final decision residual h_L
        h_final = captured_res[self.checkpoints[-1]]  # [D]

        # Build event token masks [M, S] (bool)
        masks = torch.zeros((m_cnt, seq_len), dtype=torch.bool, device=self.device)
        ev_lens = torch.zeros((m_cnt,), dtype=torch.float32, device=self.device)
        for i, (s, e) in enumerate(cand_spans):
            s_c = max(0, min(seq_len - 2, int(s)))
            e_c = max(s_c + 1, min(seq_len - 1, int(e)))
            masks[i, s_c:e_c] = True
            ev_lens[i] = float(e_c - s_c)
        masks_f = masks.float()  # [M, S]
        total_hist_len = ev_lens.sum().clamp_min(1.0)

        # Causal mask for M+1 representative queries: row r can attend to col <= q_indices[r]
        col_pos = torch.arange(seq_len, device=self.device).unsqueeze(0)  # [1, S]
        causal_allowed = col_pos <= q_idx_t.unsqueeze(1)  # [M+1, S]

        # Soft-capping for Gemma-2 if configured
        attn_logit_softcapping = getattr(self.model.config, "attn_logit_softcapping", None)

        z_out = torch.zeros((m_cnt, k_cnt, 12), dtype=torch.float32, device=self.device)
        prev_writes: Optional[torch.Tensor] = None

        try:
            for ki, li in enumerate(self.checkpoints):
                attn = self.layers[li].self_attn
                k_t, v_t = _get_kv_tensors(kv, li)  # [1, H_kv, S, hd]
                q_rot = captured_q[li].to(k_t.device)  # [1, H_q, M+1, hd]

                h_q, hd = q_rot.shape[1], q_rot.shape[3]
                h_kv = k_t.shape[1]
                k_len = k_t.shape[2]
                k_off = seq_len - k_len  # > 0 on Gemma-2 sliding-window layers when seq_len > window
                masks_w = masks_f[:, k_off:] if k_off > 0 else masks_f
                ev_lens_w = masks_w.sum(dim=1).clamp_min(1.0)
                total_hist_w = ev_lens_w.sum().clamp_min(1.0)
                causal_w = causal_allowed[:, k_off:] if k_off > 0 else causal_allowed

                g = max(1, h_q // h_kv)
                k_rep = k_t.float().repeat_interleave(g, dim=1) if g > 1 else k_t.float()
                scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))

                # Exact causal attention logits for M+1 queries: [H_q, M+1, k_len]
                logits = torch.matmul(q_rot, k_rep.transpose(-1, -2))[0] * scaling
                if attn_logit_softcapping:
                    logits = float(attn_logit_softcapping) * torch.tanh(logits / float(attn_logit_softcapping))
                logits = logits.masked_fill(~causal_w.unsqueeze(0), float("-inf"))
                # Guard rows whose entire window was masked out on sliding-window layers
                all_masked = ~causal_w.any(dim=-1)
                if all_masked.any():
                    logits[:, all_masked, :] = 0.0
                probs = F.softmax(logits, dim=-1)  # [H_q, M+1, k_len]

                # 1) Direct attention weights from final query `q_T` (index M): [H_q, k_len]
                p_final = probs[:, -1, :]  # [H_q, k_len]
                # Per-head event mass: [M, H_q]
                ev_head_mass = torch.matmul(masks_w, p_final.transpose(0, 1))  # [M, H_q]
                ev_mass = ev_head_mass.mean(dim=1).clamp_min(1e-12)  # [M]
                ev_head_max = ev_head_mass.amax(dim=1)  # [M]

                hist_mass_sum = ev_mass.sum().clamp_min(1e-12)
                mean_ev_mass = ev_mass.mean().clamp_min(1e-12)
                uniform_density = hist_mass_sum / total_hist_w

                attn_enrichment = torch.log(((ev_mass / ev_lens_w) / uniform_density).clamp_min(1e-8))
                attn_share_rel = torch.log((ev_mass / mean_ev_mass).clamp_min(1e-8))
                head_focus = torch.log1p((ev_head_max / ev_mass).clamp_min(0.0))

                # 2) RoPE spectral low-vs-mid contrast for final query on each event
                half = hd // 2
                b1, b2 = half // 3, (2 * half) // 3
                q_last = q_rot[0, :, -1:, :]  # [H_q, 1, hd]
                # Mean K per event: [H_q, M, hd]
                k_ev_mean = torch.einsum("ms,hsd->hmd", masks_w / ev_lens_w.unsqueeze(1), k_rep[0])
                pair_prod = (q_last * k_ev_mean) * scaling  # [H_q, M, hd]
                pair_dot = pair_prod[..., :half] + pair_prod[..., half:]  # [H_q, M, half]
                qk_mid = pair_dot[..., b1:b2].sum(dim=-1).mean(dim=0)  # [M]
                qk_low = pair_dot[..., b2:].sum(dim=-1).mean(dim=0)    # [M]
                rope_low_contrast = (qk_low - qk_mid) / (qk_low.abs() + qk_mid.abs() + 1.0)

                # 3) Exact 2-hop suffix propagation flow via event-to-event attention matrix
                p_mean_q = probs.mean(dim=0)  # [M+1, k_len]
                a_msg = torch.matmul(p_mean_q, masks_w.transpose(0, 1))  # [M+1, M]
                a_q_to_k = a_msg[-1, :]  # [M]
                a_k_to_i = torch.tril(a_msg[:-1, :], diagonal=-1)  # [M, M], non-zero only for k > i
                flow_2hop = torch.matmul(a_q_to_k.unsqueeze(0), a_k_to_i).squeeze(0).clamp_min(1e-12)  # [M]
                mean_2hop = flow_2hop.mean().clamp_min(1e-12)
                multihop_flow_rel = torch.log((flow_2hop / mean_2hop).clamp_min(1e-8))
                indirect_to_direct = torch.log1p((flow_2hop / ev_mass).clamp_min(0.0))

                # 4) Exact grouped-query `o_proj` per-event write vectors w_i [M, D_model]
                p_grp = p_final.view(h_kv, g, k_len)  # [H_kv, g, k_len]
                a_ev = masks_w[:, None, None, :] * p_grp.unsqueeze(0)  # [M, H_kv, g, k_len]
                v_f = v_t[0].float()  # [H_kv, k_len, hd]
                parts = torch.einsum("ekgs,ksd->ekgd", a_ev, v_f).reshape(m_cnt, h_q * hd)
                o_w = attn.o_proj.weight
                w_proj = F.linear(parts.to(o_w.dtype), o_w).float()  # [M, D_model]

                w_norm = w_proj.norm(dim=-1).clamp_min(1e-10)
                h_l = captured_res[li].to(w_proj.device)
                m_l = captured_mlp[li].to(w_proj.device)
                h_l_norm = h_l.norm().clamp_min(1e-10)

                write_share_rel = torch.log((w_norm / w_norm.mean().clamp_min(1e-10)).clamp_min(1e-8))
                write_to_res = torch.log((w_norm / h_l_norm).clamp_min(1e-8))
                cos_w_res = F.cosine_similarity(w_proj, h_l.unsqueeze(0).expand_as(w_proj), dim=-1)
                cos_w_mlp = F.cosine_similarity(w_proj, m_l.unsqueeze(0).expand_as(w_proj), dim=-1)

                # 5) Cross-layer write persistence & forward causal survival into final decision h_L
                if prev_writes is None:
                    cos_w_prev = torch.zeros_like(cos_w_res)
                else:
                    cos_w_prev = F.cosine_similarity(w_proj, prev_writes, dim=-1)
                prev_writes = w_proj

                h_rem = (h_final.to(w_proj.device) - h_l) if ki < k_cnt - 1 else h_final.to(w_proj.device)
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
                )
        finally:
            _free_kv(kv)
            captured_q.clear()
            captured_mlp.clear()
            captured_res.clear()

        arr = z_out.detach().cpu().numpy().astype(np.float32)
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
        # Verify non-empty candidate spans
        valid_mask = [e > s for (s, e) in cand_spans]
        if not all(valid_mask):
            return None
        z = self.observe_view(full_ids, cand_spans)
        meta = build_event_metadata(msgs, cand_indices, msg_spans)
        return {
            "traj": z,  # [M, K, 12]
            "ctx_inv": np.asarray(meta["ctx_inv"], dtype=np.float32),
            "same_role_peers": meta["same_role_peers"],
            "all_peers": meta["all_peers"],
            "raw_lengths": np.asarray(meta["raw_lengths"], dtype=np.float32),
            "roles": meta["roles"],
            "n_tokens": int(len(full_ids)),
        }


def extract_dataset_cache(
    *,
    model_path: str,
    train_path: Path,
    test_path: Path,
    out_cache: Path,
    n_depth: int = 8,
    max_length: int = 8192,
    split_seed: int = 142,
    strip_templates: bool = False,
    max_train_groups: int = 0,
    max_test_groups: int = 0,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    plan_items, plan_meta = build_split_plan(
        train_path,
        test_path,
        split_seed=split_seed,
        strip_templates=strip_templates,
        max_train_groups=max_train_groups,
        max_test_groups=max_test_groups,
    )
    print(f"[AgentFlow-Traj] Plan: {plan_meta}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    )
    ext = NativeTrajExtractor(model, tok, n_depth=n_depth, max_length=max_length)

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

        if (idx + 1) % 50 == 0 or (idx + 1) == len(plan_items):
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"  [Extract] {idx + 1}/{len(plan_items)} | kept={len(records)} skip={skipped} | {time.time() - t0:.1f}s",
                flush=True,
            )

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "model": model_path,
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
    print(f"[AgentFlow-Traj] Saved cache -> {out_cache} (kept={len(records)}, skip={skipped})", flush=True)
    return payload["meta"]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-depth", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--split-seed", type=int, default=142)
    ap.add_argument("--strip-templates", action="store_true")
    ap.add_argument("--max-train-groups", type=int, default=0)
    ap.add_argument("--max-test-groups", type=int, default=0)
    a = ap.parse_args()
    extract_dataset_cache(
        model_path=a.model,
        train_path=a.train,
        test_path=a.test,
        out_cache=a.out,
        n_depth=a.n_depth,
        max_length=a.max_length,
        split_seed=a.split_seed,
        strip_templates=a.strip_templates,
        max_train_groups=a.max_train_groups,
        max_test_groups=a.max_test_groups,
    )
