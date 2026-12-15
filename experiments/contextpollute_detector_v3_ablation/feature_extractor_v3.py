"""HistoFlow v3 Unified Single-Pass Feature Extractor (Zero Extra Forward Passes, O(L) Memory).

Extracts all 6 modular feature blocks in ONE frozen-LLM prefill pass using native chat template:
  - Block 0 (base_v2, 42d)     : 14 structural + 12 v2 dynamics + 16 late-mean PCA
  - Block 1 (R1-3, 11d)        : Native chat template + Top-k NLL needle representation +
                                 exact Q_last . K_i multi-head attention + token predictive entropy H(p_t)
  - Block 2 (R2-1, 4d)         : Logit Lens cross-layer divergence KL(p_final || p_mid) & JS
  - Block 3 (R2-5, 5d)         : Head-level sparse KV aggregation (Top-4 / Max / Std across heads)
  - Block 4 (R3-2, 4d)         : Residual-stream subspace Leverage Score & LOO reconstruction residual
  - Block 5 (R3-5, 5d)         : Cross-layer residual flow acceleration ||Delta^2 h_i^(l)|| & curvature

All blocks are cleanly sliced and stored separately so any individual module or cross-method
combination can be evaluated in seconds from a single cached `.npz` file.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from event_parser import DualTemporalContext, ParsedTrajectory, StructuredEvent


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
EVENT_TYPES = ("system", "user_intent", "assistant_text", "tool_call", "tool_response")
ROLES = ("system", "user", "assistant", "tool")


def _hash_ngram_vec(text: str, dim: int = 128) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    if not text:
        return v
    low = text.lower()
    for tok in _WORD_RE.findall(low):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-8:
        v /= nrm
    return v


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return float(len(a & b) / max(1, len(a | b)))


def _overlap_ratio(sub: set, ref: set) -> float:
    if not sub:
        return 0.0
    return float(len(sub & ref) / len(sub))


def _compute_consistency(event: StructuredEvent, ctx: DualTemporalContext) -> Tuple[float, float]:
    schema_score = 0.0
    if event.event_type == "tool_call" and event.tool_name and ctx.schema_tools:
        if event.tool_name not in ctx.schema_tools:
            schema_score = 1.0
        else:
            valid_keys = ctx.schema_tools[event.tool_name]
            if event.arg_keys and valid_keys:
                unknown = event.arg_keys - valid_keys
                schema_score = float(len(unknown) / max(1, len(event.arg_keys)))

    state_score = 0.0
    if event.entities:
        if not event.is_trusted_source:
            ungrounded = event.entities - ctx.current_trusted_entities
            state_score = max(state_score, float(len(ungrounded) / len(event.entities)))
        if ctx.current_latest_user_entities and event.role != "system":
            if not (event.entities & ctx.current_latest_user_entities):
                state_score = max(state_score, 0.5)
    return float(np.clip(schema_score, 0.0, 1.0)), float(np.clip(state_score, 0.0, 1.0))


def _extract_kv_layer(pkv: Any, layer_idx: int) -> Tuple[Any, Any]:
    if hasattr(pkv, "layers"):
        lyr = pkv.layers[layer_idx]
        return lyr.keys, lyr.values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[layer_idx], pkv.value_cache[layer_idx]
    return pkv[layer_idx][0], pkv[layer_idx][1]


def compute_leverage_scores(H: np.ndarray, ridge: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    """R3-2: Ridge leverage scores h_ii = [H (H^T H + lam I)^-1 H^T]_ii and LOO residual norms.

    Computed via M x M Gram matrix G = H H^T in O(M^3) (microseconds for M <= 50).
    """
    m = H.shape[0]
    if m <= 1:
        return np.zeros((m,), dtype=np.float32), np.zeros((m,), dtype=np.float32)
    H64 = H.astype(np.float64)
    row_norms = np.linalg.norm(H64, axis=1, keepdims=True)
    H_unit = H64 / np.maximum(row_norms, 1e-6)
    Hc = H_unit - np.median(H_unit, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(Hc * Hc, axis=1))))
    Hc = Hc / max(rms, 1e-6)
    G = Hc @ Hc.T  # [M, M]
    # H (H^T H + lam I)^-1 H^T = G (G + lam I)^-1
    hat = np.linalg.solve(G + float(ridge) * np.eye(m, dtype=np.float64), G)
    lev = np.clip(np.diag(hat), 0.0, 1.0).astype(np.float32)
    # LOO prediction residual: ||h_i - \hat{h}_{-i}|| = ||(I - hat)_i H|| / (1 - h_ii)
    resid = Hc - hat @ Hc
    resid_norm = np.linalg.norm(resid, axis=1) / np.maximum(1.0 - lev, 0.05)
    return lev, resid_norm.astype(np.float32)


def compute_cross_layer_acceleration(layer_embs: np.ndarray) -> np.ndarray:
    """R3-5: Cross-layer velocity, 2nd-order acceleration, and curvature from [n_layers, M, D]."""
    n_l, m, _ = layer_embs.shape
    out = np.zeros((m, 5), dtype=np.float32)
    if n_l < 4 or m == 0:
        return out
    # Normalize each layer's representations per event to unit sphere to compare directional trajectory
    nrm = np.linalg.norm(layer_embs, axis=-1, keepdims=True)
    H = layer_embs / np.maximum(nrm, 1e-6)  # [L, M, D]
    vel = H[1:] - H[:-1]                     # [L-1, M, D]
    acc = vel[1:] - vel[:-1]                 # [L-2, M, D]
    vel_n = np.linalg.norm(vel, axis=-1)     # [L-1, M]
    acc_n = np.linalg.norm(acc, axis=-1)     # [L-2, M]

    acc_mean = acc_n.mean(axis=0)
    acc_max = acc_n.max(axis=0)
    mid = max(1, acc_n.shape[0] // 2)
    acc_late_ratio = acc_n[mid:].mean(axis=0) / np.maximum(acc_n[:mid].mean(axis=0), 1e-4)
    # Curvature proxy: ||a|| / (||v||^2 + eps)
    v_mid = 0.5 * (vel_n[:-1] + vel_n[1:])
    curv = (acc_n / np.maximum(v_mid, 1e-3)).mean(axis=0)
    med_acc = float(np.median(acc_mean))

    out[:, 0] = acc_mean
    out[:, 1] = acc_max
    out[:, 2] = acc_late_ratio
    out[:, 3] = curv
    out[:, 4] = acc_mean - med_acc
    return out.astype(np.float32)


@dataclass
class _RawV3Signals:
    embs_late: np.ndarray        # [M, D]
    embs_early: np.ndarray       # [M, D]
    dyn_v2: np.ndarray           # [M, 12]
    f_r1_3: np.ndarray           # [M, 11]
    f_r2_1: np.ndarray           # [M, 4]
    f_r2_5: np.ndarray           # [M, 5]
    f_r3_2: np.ndarray           # [M, 4]
    f_r3_5: np.ndarray           # [M, 5]


@dataclass
class ExtractedV3Batch:
    base_v2: np.ndarray          # [N, 42] (14 struct + 12 dyn_v2 + 16 pca)
    f_r1_3: np.ndarray           # [N, 11]
    f_r2_1: np.ndarray           # [N, 4]
    f_r2_5: np.ndarray           # [N, 5]
    f_r3_2: np.ndarray           # [N, 4]
    f_r3_5: np.ndarray           # [N, 5]
    ctx_origin: np.ndarray       # [N, C]
    ctx_current: np.ndarray      # [N, C]
    labels: np.ndarray           # [N]
    event_types: List[str]       # [N]
    sample_ids: List[str]        # [N]
    traj_keys: List[str]         # [N] unique (sample_id::view) for sequence grouping
    turn_indices: List[int]      # [N]
    views: List[str]             # [N]
    pollution_types: List[str]   # [N]


class HistoFlowV3FeatureExtractor:
    """Single-pass frozen LLM extractor producing all 6 modular feature blocks."""

    def __init__(
        self,
        backend: str = "lightweight",
        pca_dim: int = 16,
        hash_dim: int = 128,
        hf_model: Optional[Any] = None,
        hf_tokenizer: Optional[Any] = None,
        v3_dir: str = "experiments/contextpollute_dual_gate_v3",
        max_length: int = 16384,
    ) -> None:
        self.backend = backend
        self.pca_dim = int(pca_dim)
        self.hash_dim = int(hash_dim)
        self.hf_model = hf_model
        self.hf_tokenizer = hf_tokenizer
        self.v3_dir = v3_dir
        self.max_length = int(max_length)
        self._mean: Optional[np.ndarray] = None
        self._proj: Optional[np.ndarray] = None
        self._fitted = False
        self._span_fn = None

        if backend == "hf_attn_dynamics" and v3_dir:
            p = Path(v3_dir).resolve()
            if p.exists():
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
                try:
                    from run_contextpollute_dual_gate_probe import compute_message_token_spans
                    self._span_fn = compute_message_token_spans
                except Exception:
                    self._span_fn = None

    def _get_rope_theta(self) -> Any:
        inv = getattr(getattr(getattr(self.hf_model, "model", None), "rotary_emb", None), "inv_freq", None)
        if inv is not None:
            return inv.detach().cpu().float()
        cfg = getattr(self.hf_model, "config", None)
        if cfg is None:
            return 1000000.0
        if getattr(cfg, "rope_theta", None) is not None:
            return float(cfg.rope_theta)
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict) and rp.get("rope_theta") is not None:
            return float(rp["rope_theta"])
        return 1000000.0

    def _compute_raw_signals(
        self,
        traj: ParsedTrajectory,
        raw_msgs: Optional[Sequence[Dict[str, Any]]] = None,
        raw_tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> _RawV3Signals:
        m = len(traj.events)
        if self.backend == "lightweight":
            embs = np.stack([_hash_ngram_vec(e.text, self.hash_dim) for e in traj.events], axis=0)
            if m > 1:
                embs = embs - embs.mean(axis=0, keepdims=True)
            dyn_v2 = np.zeros((m, 12), dtype=np.float32)
            f_r1_3 = np.zeros((m, 11), dtype=np.float32)
            f_r2_1 = np.zeros((m, 4), dtype=np.float32)
            f_r2_5 = np.zeros((m, 5), dtype=np.float32)
            lev, loor = compute_leverage_scores(embs)
            f_r3_2 = np.stack([lev, lev, loor, lev / max(float(lev.mean()), 1e-4)], axis=-1).astype(np.float32)
            # Synthetic 6-layer trajectory for CPU tests
            fake_layers = np.stack([embs * (0.8 + 0.05 * l) for l in range(6)], axis=0)
            f_r3_5 = compute_cross_layer_acceleration(fake_layers)
            return _RawV3Signals(embs, embs, dyn_v2, f_r1_3, f_r2_1, f_r2_5, f_r3_2, f_r3_5)

        import torch
        import torch.nn.functional as F

        assert self.hf_model is not None and self.hf_tokenizer is not None
        dev = next(self.hf_model.parameters()).device

        # R1-3: Native apply_chat_template (with tools) if available, else fallback
        if self._span_fn is not None and raw_msgs is not None:
            all_ids, spans = self._span_fn(self.hf_tokenizer, raw_msgs, raw_tools, max_length=self.max_length)
            # Align spans length to m
            spans = list(spans[:m])
            while len(spans) < m:
                spans.append((max(0, len(all_ids) - 1), len(all_ids)))
        else:
            all_ids, spans = [], []
            for e in traj.events:
                ids = self.hf_tokenizer.encode(f"{e.role}: {e.text}\n", add_special_tokens=False)
                if not ids:
                    ids = [self.hf_tokenizer.eos_token_id or 0]
                st = len(all_ids)
                if st + len(ids) > self.max_length:
                    ids = ids[: max(1, self.max_length - st)]
                all_ids.extend(ids)
                spans.append((st, len(all_ids)))
                if len(all_ids) >= self.max_length:
                    break
            if not all_ids:
                all_ids = [self.hf_tokenizer.eos_token_id or 0]
            while len(spans) < m:
                spans.append((max(0, len(all_ids) - 1), len(all_ids)))

        L = len(all_ids)
        inp = torch.tensor([all_ids], dtype=torch.long, device=dev)
        backbone = getattr(self.hf_model, "model", None)
        final_norm = getattr(backbone, "norm", None) if backbone is not None else None
        lm_head = getattr(self.hf_model, "lm_head", None)
        use_chunked_lm_head = backbone is not None and lm_head is not None

        with torch.no_grad():
            if use_chunked_lm_head:
                out = backbone(
                    input_ids=inp,
                    output_hidden_states=True,
                    use_cache=True,
                )
            else:
                out = self.hf_model(
                    input_ids=inp,
                    output_hidden_states=True,
                    use_cache=True,
                )

        hs_all = out.hidden_states  # tuple of (n_layers + 1) tensors [1, L, D]
        n_layers = len(hs_all) - 1
        idx_early = max(1, n_layers // 3)
        idx_mid = max(1, n_layers // 2)
        idx_late = max(1, n_layers - 3)

        # 1. Chunked fp32 NLL + Token Predictive Entropy H(p_t) [R1-3] + Logit Lens KL/JS [R2-1]
        n_pred = int(L) - 1
        targets = inp[0, 1:]
        tok_nll = np.zeros((L,), dtype=np.float32)
        tok_ent = np.zeros((L,), dtype=np.float32)
        tok_ll_kl = np.zeros((L,), dtype=np.float32)
        tok_ll_js = np.zeros((L,), dtype=np.float32)

        h_mid_t = hs_all[idx_mid][0]  # [L, D] on GPU

        if n_pred > 0:
            nll_list, ent_list, kl_list, js_list = [], [], [], []
            with torch.no_grad():
                for c0 in range(0, n_pred, 256):
                    c1 = min(n_pred, c0 + 256)
                    if use_chunked_lm_head:
                        lg_f = lm_head(out.last_hidden_state[0, c0:c1]).float()
                    else:
                        lg_f = out.logits[0, c0:c1].float()
                    lp_f = F.log_softmax(lg_f, dim=-1)
                    p_f = lp_f.exp()
                    nll_c = F.nll_loss(lp_f, targets[c0:c1], reduction="none")
                    ent_c = -(torch.where(p_f > 0.0, p_f * lp_f, torch.zeros_like(lp_f))).sum(dim=-1).clamp(min=0.0)
                    nll_list.append(nll_c.cpu().numpy())
                    ent_list.append(ent_c.cpu().numpy())

                    if final_norm is not None and lm_head is not None:
                        hm_c = final_norm(h_mid_t[c0:c1])
                        lg_m = lm_head(hm_c).float()
                        lp_m = F.log_softmax(lg_m, dim=-1)
                        p_m = lp_m.exp()
                        kl_c = (torch.where(p_f > 0.0, p_f * (lp_f - lp_m), torch.zeros_like(lp_f))).sum(dim=-1).clamp(min=0.0)
                        m_p = 0.5 * (p_f + p_m).clamp(min=1e-12)
                        log_m = m_p.log()
                        kl_fm = torch.where(p_f > 0.0, p_f * (lp_f - log_m), torch.zeros_like(lp_f)).sum(dim=-1)
                        kl_mm = torch.where(p_m > 0.0, p_m * (lp_m - log_m), torch.zeros_like(lp_m)).sum(dim=-1)
                        js_c = (0.5 * (kl_fm + kl_mm)).clamp(min=0.0)
                        kl_list.append(kl_c.cpu().numpy())
                        js_list.append(js_c.cpu().numpy())
                    else:
                        kl_list.append(np.zeros((c1 - c0,), dtype=np.float32))
                        js_list.append(np.zeros((c1 - c0,), dtype=np.float32))

            nll_arr = np.concatenate(nll_list, axis=0)
            ent_arr = np.concatenate(ent_list, axis=0)
            kl_arr = np.concatenate(kl_list, axis=0)
            js_arr = np.concatenate(js_list, axis=0)
            tok_nll[0], tok_nll[1:] = float(nll_arr[0]), nll_arr
            tok_ent[0], tok_ent[1:] = float(ent_arr[0]), ent_arr
            tok_ll_kl[0], tok_ll_kl[1:] = float(kl_arr[0]), kl_arr
            tok_ll_js[0], tok_ll_js[1:] = float(js_arr[0]), js_arr

        # 2. Multi-layer span embeddings for v2, R1-3 (Top-k NLL needle), R3-2 (Leverage), R3-5 (Cross-layer accel)
        hs_early = hs_all[idx_early][0].float().cpu().numpy()
        hs_mid_np = hs_all[idx_mid][0].float().cpu().numpy()
        hs_late = hs_all[idx_late][0].float().cpu().numpy()
        hs_early -= hs_early.mean(axis=0, keepdims=True)
        hs_mid_np -= hs_mid_np.mean(axis=0, keepdims=True)
        hs_late -= hs_late.mean(axis=0, keepdims=True)

        embs_early = np.zeros((m, hs_early.shape[-1]), dtype=np.float32)
        embs_mid = np.zeros((m, hs_mid_np.shape[-1]), dtype=np.float32)
        embs_late = np.zeros((m, hs_late.shape[-1]), dtype=np.float32)
        needle_div = np.zeros((m,), dtype=np.float32)
        needle_ratio = np.zeros((m,), dtype=np.float32)
        needle_late_sim = np.zeros((m,), dtype=np.float32)

        for i, (s, e_idx) in enumerate(spans):
            sc, ec = max(0, min(s, L - 1)), max(1, min(e_idx, L))
            if ec <= sc:
                ec = min(L, sc + 1)
            ve = hs_early[sc:ec].mean(axis=0)
            vm = hs_mid_np[sc:ec].mean(axis=0)
            vl = hs_late[sc:ec].mean(axis=0)
            embs_early[i] = ve / max(float(np.linalg.norm(ve)), 1e-8)
            embs_mid[i] = vm / max(float(np.linalg.norm(vm)), 1e-8)
            embs_late[i] = vl / max(float(np.linalg.norm(vl)), 1e-8)

            # R1-3: Top-k highest-NLL token needle representation vs span mean
            seg_nll = tok_nll[sc:ec]
            k_top = min(8, len(seg_nll))
            top_idx = np.argpartition(seg_nll, -k_top)[-k_top:]
            v_needle = hs_late[sc + top_idx].mean(axis=0)
            v_needle = v_needle / max(float(np.linalg.norm(v_needle)), 1e-8)
            needle_div[i] = 1.0 - _cosine(v_needle, embs_late[i])
            needle_ratio[i] = float(seg_nll[top_idx].mean()) / max(float(np.median(seg_nll)), 0.1)
            needle_late_sim[i] = float(seg_nll[top_idx].mean()) / 5.0

        # R3-5: Cross-layer residual flow acceleration across all layers (zero extra forward!)
        # Sample up to 16 evenly spaced layers to keep CPU work tiny while capturing full depth dynamics
        layer_indices = np.linspace(1, n_layers, num=min(16, n_layers), dtype=int).tolist()
        layer_span_embs = np.zeros((len(layer_indices), m, hs_late.shape[-1]), dtype=np.float32)
        for li_pos, l_idx in enumerate(layer_indices):
            hl = hs_all[l_idx][0].float()
            hl = hl - hl.mean(dim=0, keepdim=True)
            for i, (s, e_idx) in enumerate(spans):
                sc, ec = max(0, min(s, L - 1)), max(1, min(e_idx, L))
                if ec <= sc:
                    ec = min(L, sc + 1)
                layer_span_embs[li_pos, i] = hl[sc:ec].mean(dim=0).cpu().numpy()
        f_r3_5 = compute_cross_layer_acceleration(layer_span_embs)

        # R3-2: Subspace Leverage Score on late & mid hidden states
        lev_l, loor_l = compute_leverage_scores(embs_late)
        lev_m, _ = compute_leverage_scores(embs_mid)
        f_r3_2 = np.stack([lev_l, lev_m, loor_l, lev_l / max(float(lev_l.mean()), 1e-4)], axis=-1).astype(np.float32)

        # 3. KV signals: v2 K-to-K + R2-5 Head-level sparse KV + R1-3 Exact Q_last . K_i attention
        pkv = out.past_key_values
        kv_layers = sorted(set([max(0, n_layers // 3), max(0, (2 * n_layers) // 3), max(0, n_layers - 2)]))
        kv_sims_per_layer: List[np.ndarray] = []
        kv_top4_per_layer: List[np.ndarray] = []
        key_norms = np.zeros((m,), dtype=np.float32)
        val_norms = np.zeros((m,), dtype=np.float32)

        # R2-5 accumulators
        hd_top4_sim = np.zeros((m,), dtype=np.float32)
        hd_max_sim = np.zeros((m,), dtype=np.float32)
        hd_std_sim = np.zeros((m,), dtype=np.float32)
        hd_max_kn = np.zeros((m,), dtype=np.float32)
        hd_std_kn = np.zeros((m,), dtype=np.float32)

        # R1-3 exact Q_last . K_i accumulators
        qk_attn_per_layer: List[np.ndarray] = []
        qk_max_attn = np.zeros((m,), dtype=np.float32)
        qk_ent_attn = np.zeros((m,), dtype=np.float32)

        rope_theta = self._get_rope_theta()
        layers_mod = getattr(backbone, "layers", None) if backbone is not None else None

        if pkv is not None:
            for l_idx in kv_layers:
                k_t, v_t = _extract_kv_layer(pkv, l_idx)  # [1, H_kv, L, D_h]
                h_kv, seq_len, d_h = k_t.shape[1], k_t.shape[2], k_t.shape[3]

                # --- v2 flattened K-to-K ---
                k_mat = k_t[0].permute(1, 0, 2).reshape(seq_len, -1).float()
                v_mat = v_t[0].permute(1, 0, 2).reshape(seq_len, -1).float()
                k_norm_tok = torch.linalg.norm(k_mat, dim=-1).cpu().numpy()
                v_norm_tok = torch.linalg.norm(v_mat, dim=-1).cpu().numpy()
                k_cent = F.normalize(k_mat - k_mat.mean(dim=0, keepdim=True), dim=-1)
                tok_sim = (k_cent @ k_cent[-1:].T).squeeze(-1).cpu().numpy()

                # --- R2-5 per-head centered similarity & norm ---
                kh = k_t[0].float()  # [H_kv, L, D_h]
                kh_norm = torch.linalg.norm(kh, dim=-1)  # [H_kv, L]
                kh_c = F.normalize(kh - kh.mean(dim=1, keepdim=True), dim=-1)
                # [H_kv, L] dot with last token per head
                kh_sim = (kh_c * kh_c[:, -1:, :]).sum(dim=-1).cpu().numpy()
                kh_norm_np = kh_norm.cpu().numpy()

                sp_mean = np.zeros((m,), dtype=np.float32)
                sp_top4 = np.zeros((m,), dtype=np.float32)
                for i, (s, e_idx) in enumerate(spans):
                    sc, ec = max(0, min(s, seq_len - 1)), max(1, min(e_idx, seq_len))
                    if ec <= sc:
                        ec = min(seq_len, sc + 1)
                    seg = tok_sim[sc:ec]
                    sp_mean[i] = float(seg.mean())
                    kt = min(4, len(seg))
                    sp_top4[i] = float(np.partition(seg, -kt)[-kt:].mean())
                    key_norms[i] += float(k_norm_tok[sc:ec].mean()) / len(kv_layers)
                    val_norms[i] += float(v_norm_tok[sc:ec].mean()) / len(kv_layers)

                    h_means = kh_sim[:, sc:ec].mean(axis=1)  # [H_kv]
                    kh_t4 = min(4, h_kv)
                    hd_top4_sim[i] += float(np.partition(h_means, -kh_t4)[-kh_t4:].mean()) / len(kv_layers)
                    hd_max_sim[i] += float(h_means.max()) / len(kv_layers)
                    hd_std_sim[i] += float(h_means.std()) / len(kv_layers)
                    hn_means = kh_norm_np[:, sc:ec].mean(axis=1)
                    hn_med = max(float(np.median(kh_norm_np)), 1e-4)
                    hd_max_kn[i] += float(hn_means.max() / hn_med) / len(kv_layers)
                    hd_std_kn[i] += float(hn_means.std() / hn_med) / len(kv_layers)

                kv_sims_per_layer.append(sp_mean)
                kv_top4_per_layer.append(sp_top4)

                # --- R1-3 Exact Q_last . K_i attention (O(L) memory!) ---
                if layers_mod is not None and l_idx < len(layers_mod):
                    try:
                        with torch.no_grad():
                            lyr = layers_mod[l_idx]
                            h_last = hs_all[l_idx][:, -1:, :]  # [1, 1, D]
                            h_normed = lyr.input_layernorm(h_last)
                            q_proj = lyr.self_attn.q_proj(h_normed)  # [1, 1, H_q * D_h]
                            h_q = q_proj.shape[-1] // d_h
                            q = q_proj.view(1, 1, h_q, d_h).transpose(1, 2)  # [1, H_q, 1, D_h]
                            if hasattr(lyr.self_attn, "q_norm") and lyr.self_attn.q_norm is not None:
                                q = lyr.self_attn.q_norm(q)
                            # Apply RoPE at position (seq_len - 1) to match post-RoPE keys in pkv
                            inv_f = (
                                rope_theta.to(device=dev, dtype=torch.float32)
                                if torch.is_tensor(rope_theta)
                                else 1.0 / (float(rope_theta) ** (torch.arange(0, d_h, 2, device=dev, dtype=torch.float32) / float(d_h)))
                            )
                            ang = float(seq_len - 1) * inv_f
                            cos_q = torch.cos(torch.cat([ang, ang], dim=-1)).view(1, 1, 1, d_h)
                            sin_q = torch.sin(torch.cat([ang, ang], dim=-1)).view(1, 1, 1, d_h)
                            qf = q.float()
                            q_rot = qf * cos_q + torch.cat([-qf[..., d_h // 2 :], qf[..., : d_h // 2]], dim=-1) * sin_q
                            rep = max(1, h_q // h_kv)
                            k_rep = k_t.float().repeat_interleave(rep, dim=1)  # [1, H_q, L, D_h]
                            # Mask out first 4 attention-sink tokens when measuring semantic routing mass
                            logits_qk = (q_rot @ k_rep.transpose(-2, -1)).squeeze(0).squeeze(1) / math.sqrt(float(d_h))  # [H_q, L]
                            if seq_len > 8:
                                logits_qk[:, :4] = -1e4
                            attn_w = F.softmax(logits_qk, dim=-1).cpu().numpy()  # [H_q, L]

                            sp_qk = np.zeros((m,), dtype=np.float32)
                            for i, (s, e_idx) in enumerate(spans):
                                sc, ec = max(0, min(s, seq_len - 1)), max(1, min(e_idx, seq_len))
                                if ec <= sc:
                                    ec = min(seq_len, sc + 1)
                                mass_per_head = attn_w[:, sc:ec].sum(axis=1)  # [H_q]
                                sp_qk[i] = float(mass_per_head.mean())
                                qk_max_attn[i] += float(mass_per_head.max()) / len(kv_layers)
                                p_seg = attn_w[:, sc:ec]
                                p_seg = p_seg / np.maximum(p_seg.sum(axis=1, keepdims=True), 1e-8)
                                ent_seg = -(p_seg * np.log(np.maximum(p_seg, 1e-8))).sum(axis=1).mean()
                                qk_ent_attn[i] += float(ent_seg) / len(kv_layers)
                            qk_attn_per_layer.append(sp_qk)
                    except Exception:
                        pass

        del out, pkv, targets

        # Assemble v2 12-d dynamics
        dyn_v2 = np.zeros((m, 12), dtype=np.float32)
        span_nll_means = np.zeros((m,), dtype=np.float32)
        span_ent_means = np.zeros((m,), dtype=np.float32)
        span_ent_p90 = np.zeros((m,), dtype=np.float32)
        span_kl_means = np.zeros((m,), dtype=np.float32)
        span_kl_p90 = np.zeros((m,), dtype=np.float32)
        span_js_means = np.zeros((m,), dtype=np.float32)

        for i, (s, e_idx) in enumerate(spans):
            sc, ec = max(0, min(s, L - 1)), max(1, min(e_idx, L))
            if ec <= sc:
                ec = min(L, sc + 1)
            seg_n = tok_nll[sc:ec]
            seg_e = tok_ent[sc:ec]
            seg_kl = tok_ll_kl[sc:ec]
            seg_js = tok_ll_js[sc:ec]
            span_nll_means[i] = float(seg_n.mean())
            span_ent_means[i] = float(seg_e.mean())
            span_ent_p90[i] = float(np.percentile(seg_e, 90))
            span_kl_means[i] = float(seg_kl.mean())
            span_kl_p90[i] = float(np.percentile(seg_kl, 90))
            span_js_means[i] = float(seg_js.mean())

            dyn_v2[i, 0] = span_nll_means[i] / 5.0
            dyn_v2[i, 1] = float(np.percentile(seg_n, 90)) / 5.0
            dyn_v2[i, 2] = float(seg_n.max()) / 10.0

        med_nll = float(np.median(span_nll_means)) if m > 0 else 0.0
        med_ent = float(np.median(span_ent_means)) if m > 0 else 0.0
        med_kl = float(np.median(span_kl_means)) if m > 0 else 0.0
        med_kn = max(float(np.median(key_norms)), 1e-4)
        med_vn = max(float(np.median(val_norms)), 1e-4)

        user_idxs = [i for i, e in enumerate(traj.events) if e.role == "user"]
        last_u = user_idxs[-1] if user_idxs else (m - 1)

        f_r1_3 = np.zeros((m, 11), dtype=np.float32)
        f_r2_1 = np.zeros((m, 4), dtype=np.float32)
        f_r2_5 = np.stack([hd_top4_sim, hd_max_sim, hd_std_sim, hd_max_kn, hd_std_kn], axis=-1).astype(np.float32)

        for i in range(m):
            dyn_v2[i, 3] = (span_nll_means[i] - med_nll) / 5.0
            dyn_v2[i, 4] = (span_nll_means[i] - (span_nll_means[i - 1] if i > 0 else span_nll_means[i])) / 5.0
            if kv_sims_per_layer:
                dyn_v2[i, 5] = float(np.mean([arr[i] for arr in kv_sims_per_layer]))
                dyn_v2[i, 6] = float(np.mean([arr[i] for arr in kv_top4_per_layer]))
                dyn_v2[i, 7] = float(kv_sims_per_layer[-1][i] - kv_sims_per_layer[0][i])
            dyn_v2[i, 8] = (key_norms[i] / med_kn) - 1.0
            dyn_v2[i, 9] = (val_norms[i] / med_vn) - 1.0
            sim_e = _cosine(embs_early[i], embs_early[last_u])
            sim_l = _cosine(embs_late[i], embs_late[last_u])
            dyn_v2[i, 10] = sim_e
            dyn_v2[i, 11] = sim_l - sim_e

            # R1-3 (11d): 4 entropy + 3 needle + 4 exact Q_last . K_i
            f_r1_3[i, 0] = span_ent_means[i] / 5.0
            f_r1_3[i, 1] = span_ent_p90[i] / 5.0
            f_r1_3[i, 2] = (span_ent_means[i] - med_ent) / 5.0
            f_r1_3[i, 3] = (span_ent_means[i] - (span_ent_means[i - 1] if i > 0 else span_ent_means[i])) / 5.0
            f_r1_3[i, 4] = needle_div[i]
            f_r1_3[i, 5] = min(needle_ratio[i], 10.0) / 5.0
            f_r1_3[i, 6] = needle_late_sim[i]
            if qk_attn_per_layer:
                f_r1_3[i, 7] = float(np.mean([arr[i] for arr in qk_attn_per_layer])) * 10.0
                f_r1_3[i, 8] = float(qk_attn_per_layer[-1][i] - qk_attn_per_layer[0][i]) * 10.0
            f_r1_3[i, 9] = qk_max_attn[i] * 5.0
            f_r1_3[i, 10] = qk_ent_attn[i] / 5.0

            # R2-1 (4d): Logit Lens KL/JS
            f_r2_1[i, 0] = span_kl_means[i] / 5.0
            f_r2_1[i, 1] = span_kl_p90[i] / 5.0
            f_r2_1[i, 2] = (span_kl_means[i] - med_kl) / 5.0
            f_r2_1[i, 3] = span_js_means[i]

        return _RawV3Signals(embs_late, embs_early, dyn_v2, f_r1_3, f_r2_1, f_r2_5, f_r3_2, f_r3_5)

    def fit_and_extract(
        self,
        fit_items: Sequence[Tuple[ParsedTrajectory, Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]],
        cal_items: Sequence[Tuple[ParsedTrajectory, Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]],
        test_items: Sequence[Tuple[ParsedTrajectory, Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]],
        *,
        skip_system: bool = True,
    ) -> Tuple[ExtractedV3Batch, ExtractedV3Batch, ExtractedV3Batch]:
        fit_sigs = [self._compute_raw_signals(t, rm, rt) for t, rm, rt in fit_items]
        cal_sigs = [self._compute_raw_signals(t, rm, rt) for t, rm, rt in cal_items]
        tst_sigs = [self._compute_raw_signals(t, rm, rt) for t, rm, rt in test_items]

        mat = np.concatenate([s.embs_late for s in fit_sigs if len(s.embs_late) > 0], axis=0)
        self._mean = mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(mat - self._mean, full_matrices=False)
        k = min(self.pca_dim, vt.shape[0])
        proj = vt[:k].T
        if k < self.pca_dim:
            proj = np.concatenate([proj, np.zeros((proj.shape[0], self.pca_dim - k), dtype=np.float32)], axis=1)
        self._proj = proj.astype(np.float32)
        self._fitted = True

        return (
            self._assemble(fit_items, fit_sigs, skip_system=skip_system),
            self._assemble(cal_items, cal_sigs, skip_system=skip_system),
            self._assemble(test_items, tst_sigs, skip_system=skip_system),
        )

    def _assemble(
        self,
        items: Sequence[Tuple[ParsedTrajectory, Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]],
        sigs: Sequence[_RawV3Signals],
        *,
        skip_system: bool = True,
    ) -> ExtractedV3Batch:
        assert self._mean is not None and self._proj is not None
        base_list, r13_list, r21_list, r25_list, r32_list, r35_list = [], [], [], [], [], []
        co_list, cc_list, y_list = [], [], []
        etypes, sids, tkeys, tidxs, vws, pts = [], [], [], [], [], []

        for (traj, _, _), sig in zip(items, sigs):
            raw_embs = sig.embs_late
            pca_embs = ((raw_embs - self._mean) @ self._proj).astype(np.float32)
            user_indices = [i for i, e in enumerate(traj.events) if e.role == "user"]
            last_u = user_indices[-1] if user_indices else (len(traj.events) - 1)
            cur_raw, cur_pca = raw_embs[last_u], pca_embs[last_u]
            traj_mean_pca = pca_embs.mean(axis=0)
            running_u = -1
            tkey = f"{traj.sample_id}::{traj.view}"

            for i, (ev, ctx) in enumerate(zip(traj.events, traj.contexts)):
                orig_u = running_u if running_u >= 0 else last_u
                if ev.role == "user":
                    running_u = i
                if skip_system and ev.role == "system":
                    continue

                orig_raw, orig_pca = raw_embs[orig_u], pca_embs[orig_u]
                prev_raw = raw_embs[i - 1] if i > 0 else orig_raw
                sch_s, st_s = _compute_consistency(ev, ctx)
                ungrounded = float(len(ev.entities - ctx.current_trusted_entities) / len(ev.entities)) if ev.entities else 0.0
                b_struct = np.array([
                    _cosine(raw_embs[i], orig_raw),
                    _cosine(raw_embs[i], cur_raw),
                    _cosine(raw_embs[i], prev_raw),
                    _overlap_ratio(ev.entities, ctx.origin_trusted_entities),
                    _overlap_ratio(ev.entities, ctx.current_trusted_entities),
                    _overlap_ratio(ev.entities, ctx.current_latest_user_entities),
                    _jaccard(ev.entities, ctx.current_latest_user_entities),
                    ungrounded,
                    sch_s,
                    st_s,
                    math.log1p(ev.char_len) / 8.0,
                    math.log1p(len(ev.entities)) / 4.0,
                    1.0 if ev.has_error else 0.0,
                    1.0 if ev.is_trusted_source else 0.0,
                ], dtype=np.float32)

                base_list.append(np.concatenate([b_struct, sig.dyn_v2[i], pca_embs[i]], axis=0))
                r13_list.append(sig.f_r1_3[i])
                r21_list.append(sig.f_r2_1[i])
                r25_list.append(sig.f_r2_5[i])
                r32_list.append(sig.f_r3_2[i])
                r35_list.append(sig.f_r3_5[i])

                role_oh = np.array([1.0 if ev.role == r else 0.0 for r in ROLES], dtype=np.float32)
                etype_oh = np.array([1.0 if ev.event_type == t else 0.0 for t in EVENT_TYPES], dtype=np.float32)
                n_schema = math.log1p(len(ctx.schema_tools)) / 4.0
                co_list.append(np.concatenate([
                    role_oh, etype_oh,
                    np.array([ev.rel_pos, math.log1p(ctx.origin_turn_gap_from_user) / 3.0, n_schema, math.log1p(len(ctx.origin_trusted_entities)) / 4.0, 0.0], dtype=np.float32),
                    orig_pca, traj_mean_pca,
                ], axis=0))
                cc_list.append(np.concatenate([
                    role_oh, etype_oh,
                    np.array([ev.rel_pos, math.log1p(ctx.current_turn_gap_from_end) / 3.0, n_schema, math.log1p(len(ctx.current_trusted_entities)) / 4.0, 1.0], dtype=np.float32),
                    cur_pca, traj_mean_pca,
                ], axis=0))

                lbl = int(traj.event_polluted_labels[i]) if traj.event_polluted_labels is not None else 0
                y_list.append(lbl)
                etypes.append(ev.event_type)
                sids.append(traj.sample_id)
                tkeys.append(tkey)
                tidxs.append(i)
                vws.append(traj.view)
                pts.append(traj.pollution_type)

        return ExtractedV3Batch(
            base_v2=np.stack(base_list, axis=0).astype(np.float32),
            f_r1_3=np.stack(r13_list, axis=0).astype(np.float32),
            f_r2_1=np.stack(r21_list, axis=0).astype(np.float32),
            f_r2_5=np.stack(r25_list, axis=0).astype(np.float32),
            f_r3_2=np.stack(r32_list, axis=0).astype(np.float32),
            f_r3_5=np.stack(r35_list, axis=0).astype(np.float32),
            ctx_origin=np.stack(co_list, axis=0).astype(np.float32),
            ctx_current=np.stack(cc_list, axis=0).astype(np.float32),
            labels=np.array(y_list, dtype=np.int32),
            event_types=etypes,
            sample_ids=sids,
            traj_keys=tkeys,
            turn_indices=tidxs,
            views=vws,
            pollution_types=pts,
        )
