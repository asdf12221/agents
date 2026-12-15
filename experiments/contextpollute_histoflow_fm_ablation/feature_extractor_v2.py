"""HistoFlow v2 — Multi-Layer Internal Dynamics + Surprisal + Centered KV Feature Extractor.

Upgrades v1's single-layer hidden mean with O(L)-memory internal LLM signals extracted in
a SINGLE prefill pass (no `output_attentions=True` OOM):
1. Per-span token surprisal (NLL) dynamics from prefill logits:
   mean_nll, p90_nll, max_nll, nll_jump_vs_traj_median, nll_jump_vs_prev.
2. Multi-layer centered hidden-state trajectory dynamics (early / mid / late layers):
   cosine to origin_intent & current_intent at early vs. late layers + cross-layer slope.
3. Centered KV Key-to-Last-Key cosine & Key/Value L2 norm anomalies across mid-to-late layers:
   eliminates the Key-space anisotropy cone (r_sys ~ 0.714) via prefix-mean centering.
4. Preserves full lightweight CPU mode + trajectory-level feature caching + state_dict save/load.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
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
    compact = re.sub(r"\s+", " ", low)[:512]
    for i in range(max(0, len(compact) - 2)):
        tri = compact[i : i + 3]
        h = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 0.35 if ((h >> 16) & 1) == 0 else -0.35
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-8:
        v /= nrm
    return v


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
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


def compute_deterministic_consistency(
    event: StructuredEvent, ctx: DualTemporalContext
) -> Tuple[float, float]:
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


def _extract_kv_layer(past_key_values: Any, layer_idx: int) -> Tuple[Any, Any]:
    """Compatible with both HF DynamicCache (.layers / .key_cache) and legacy tuple KV."""
    if hasattr(past_key_values, "layers"):
        lyr = past_key_values.layers[layer_idx]
        return lyr.keys, lyr.values
    if hasattr(past_key_values, "key_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    return past_key_values[layer_idx][0], past_key_values[layer_idx][1]


@dataclass
class _RawTrajSignals:
    embs_late: np.ndarray        # [M, D_raw]
    embs_early: np.ndarray       # [M, D_raw]
    dyn_feats: np.ndarray        # [M, 12] internal NLL + KV + cross-layer dynamics


@dataclass
class ExtractedEventBatch:
    behavior: np.ndarray
    ctx_origin: np.ndarray
    ctx_current: np.ndarray
    schema_scores: np.ndarray
    state_scores: np.ndarray
    labels: np.ndarray
    sample_ids: List[str]
    turn_indices: List[int]
    views: List[str]
    pollution_types: List[str]
    behavior_field_names: List[str]


class HistoFlowV2FeatureExtractor:
    """Multi-layer internal dynamics + surprisal + centered KV feature extractor."""

    DYN_FIELD_NAMES = [
        "nll_mean",
        "nll_p90",
        "nll_max",
        "nll_jump_traj",
        "nll_jump_prev",
        "kv_centered_sim_mean",
        "kv_centered_sim_top4",
        "kv_centered_sim_slope",
        "kv_key_norm_rel",
        "kv_val_norm_rel",
        "hs_early_sim_curr",
        "hs_depth_slope_curr",
    ]

    def __init__(
        self,
        backend: str = "lightweight",
        pca_dim: int = 16,
        hash_dim: int = 128,
        hf_model: Optional[Any] = None,
        hf_tokenizer: Optional[Any] = None,
        max_length: int = 4096,
    ) -> None:
        if backend not in ("lightweight", "hf_attn_dynamics"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self.pca_dim = int(pca_dim)
        self.hash_dim = int(hash_dim)
        self.hf_model = hf_model
        self.hf_tokenizer = hf_tokenizer
        self.max_length = int(max_length)

        self._mean: Optional[np.ndarray] = None
        self._proj: Optional[np.ndarray] = None
        self._fitted = False
        self._cache: Dict[str, _RawTrajSignals] = {}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "pca_dim": self.pca_dim,
            "hash_dim": self.hash_dim,
            "max_length": self.max_length,
            "mean": self._mean.tolist() if self._mean is not None else None,
            "proj": self._proj.tolist() if self._proj is not None else None,
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> "HistoFlowV2FeatureExtractor":
        self.backend = sd["backend"]
        self.pca_dim = int(sd["pca_dim"])
        self.hash_dim = int(sd["hash_dim"])
        self.max_length = int(sd["max_length"])
        self._mean = np.array(sd["mean"], dtype=np.float32) if sd["mean"] is not None else None
        self._proj = np.array(sd["proj"], dtype=np.float32) if sd["proj"] is not None else None
        self._fitted = self._mean is not None and self._proj is not None
        return self

    def _traj_cache_key(self, traj: ParsedTrajectory) -> str:
        h = hashlib.md5()
        h.update(self.backend.encode("utf-8"))
        for e in traj.events:
            h.update(e.role.encode("utf-8"))
            h.update(b"\x00")
            h.update(e.text.encode("utf-8"))
            h.update(b"\x01")
        return h.hexdigest()

    def _compute_raw_signals(self, traj: ParsedTrajectory) -> _RawTrajSignals:
        key = self._traj_cache_key(traj)
        if key in self._cache:
            return self._cache[key]

        m = len(traj.events)
        if self.backend == "lightweight":
            embs = np.stack([_hash_ngram_vec(e.text, self.hash_dim) for e in traj.events], axis=0)
            if m > 1:
                embs = embs - embs.mean(axis=0, keepdims=True)
            # Lightweight proxies for surprisal/dynamics (lexical novelty & local shift)
            dyn = np.zeros((m, 12), dtype=np.float32)
            seen_toks: set = set()
            novelties = []
            for i, e in enumerate(traj.events):
                toks = set(_WORD_RE.findall(e.text.lower()))
                nov = float(len(toks - seen_toks) / max(1, len(toks))) if toks else 0.0
                novelties.append(nov)
                seen_toks |= toks
            med_nov = float(np.median(novelties)) if novelties else 0.0
            for i in range(m):
                dyn[i, 0] = novelties[i]
                dyn[i, 3] = novelties[i] - med_nov
                dyn[i, 4] = novelties[i] - (novelties[i - 1] if i > 0 else novelties[i])
            sig = _RawTrajSignals(embs_late=embs.astype(np.float32), embs_early=embs.astype(np.float32), dyn_feats=dyn)
            self._cache[key] = sig
            return sig

        # hf_attn_dynamics: single prefill with frozen LLM -> logits NLL + multi-layer centered hidden + centered KV
        import torch
        import torch.nn.functional as F

        if self.hf_model is None or self.hf_tokenizer is None:
            raise RuntimeError("hf_attn_dynamics backend requires hf_model and hf_tokenizer")

        dev = next(self.hf_model.parameters()).device
        all_ids: List[int] = []
        spans: List[Tuple[int, int]] = []
        for e in traj.events:
            ids = self.hf_tokenizer.encode(f"{e.role}: {e.text}\n", add_special_tokens=False)
            if not ids:
                ids = [self.hf_tokenizer.eos_token_id or 0]
            start = len(all_ids)
            if start + len(ids) > self.max_length:
                ids = ids[: max(1, self.max_length - start)]
            all_ids.extend(ids)
            spans.append((start, len(all_ids)))
            if len(all_ids) >= self.max_length:
                break
        if not all_ids:
            all_ids = [self.hf_tokenizer.eos_token_id or 0]
        while len(spans) < m:
            spans.append((max(0, len(all_ids) - 1), len(all_ids)))

        inp = torch.tensor([all_ids], dtype=torch.long, device=dev)
        use_chunked_lm_head = hasattr(self.hf_model, "model") and hasattr(self.hf_model, "lm_head")
        with torch.no_grad():
            if use_chunked_lm_head:
                out = self.hf_model.model(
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

            # 1. Free per-token surprisal (NLL) (chunked lm_head + fp32 CE to avoid 3-5GB OOM on 150k vocab)
            n_pred = int(inp.shape[1]) - 1
            targets = inp[0, 1:]                  # [L-1]
            if n_pred > 0:
                nll_chunks = []
                for c0 in range(0, n_pred, 512):
                    c1 = min(n_pred, c0 + 512)
                    if use_chunked_lm_head:
                        logits_c = self.hf_model.lm_head(out.last_hidden_state[0, c0:c1]).float()
                    else:
                        logits_c = out.logits[0, c0:c1].float()
                    nll_c = F.cross_entropy(logits_c, targets[c0:c1], reduction="none").cpu().numpy()
                    nll_chunks.append(nll_c)
                tok_nll = np.concatenate(nll_chunks, axis=0)
                tok_nll = np.concatenate([[float(tok_nll[0])], tok_nll], axis=0)
            else:
                tok_nll = np.zeros((len(all_ids),), dtype=np.float32)

        # 2. Multi-layer centered hidden states (early ~ 1/3 depth, late ~ -4)
        hs_all = out.hidden_states
        n_layers = len(hs_all) - 1
        idx_early = max(1, n_layers // 3)
        idx_late = max(1, n_layers - 3)
        hs_early = hs_all[idx_early][0].float().cpu().numpy()
        hs_late = hs_all[idx_late][0].float().cpu().numpy()
        hs_early = hs_early - hs_early.mean(axis=0, keepdims=True)
        hs_late = hs_late - hs_late.mean(axis=0, keepdims=True)

        embs_early_list, embs_late_list = [], []
        for s, e_idx in spans:
            v_e = hs_early[s:max(s + 1, e_idx)].mean(axis=0)
            v_l = hs_late[s:max(s + 1, e_idx)].mean(axis=0)
            ne, nl = float(np.linalg.norm(v_e)), float(np.linalg.norm(v_l))
            if ne > 1e-8:
                v_e = v_e / ne
            if nl > 1e-8:
                v_l = v_l / nl
            embs_early_list.append(v_e)
            embs_late_list.append(v_l)
        embs_early = np.stack(embs_early_list, axis=0).astype(np.float32)
        embs_late = np.stack(embs_late_list, axis=0).astype(np.float32)

        # 3. Centered KV Key-to-Last-Key cosine & Key/Value norm profile across 3 depth layers
        pkv = out.past_key_values
        kv_layers = sorted(set([max(0, n_layers // 3), max(0, (2 * n_layers) // 3), max(0, n_layers - 2)]))
        kv_sims_per_layer: List[np.ndarray] = []
        kv_top4_per_layer: List[np.ndarray] = []
        key_norms = np.zeros((m,), dtype=np.float32)
        val_norms = np.zeros((m,), dtype=np.float32)

        if pkv is not None:
            for l_idx in kv_layers:
                k_t, v_t = _extract_kv_layer(pkv, l_idx)
                # k_t, v_t: [1, H_kv, L, D] -> flatten head*dim per token [L, H_kv*D]
                k_mat = k_t[0].permute(1, 0, 2).reshape(k_t.shape[2], -1).float()
                v_mat = v_t[0].permute(1, 0, 2).reshape(v_t.shape[2], -1).float()
                k_norm_tok = torch.linalg.norm(k_mat, dim=-1).cpu().numpy()
                v_norm_tok = torch.linalg.norm(v_mat, dim=-1).cpu().numpy()
                # Prefix-mean centering to remove anisotropy cone
                k_cent = k_mat - k_mat.mean(dim=0, keepdim=True)
                k_cent = F.normalize(k_cent, dim=-1)
                q_anchor = k_cent[-1:]  # [1, D_flat]
                tok_sim = (k_cent @ q_anchor.T).squeeze(-1).cpu().numpy()  # [L]

                sp_mean = np.zeros((m,), dtype=np.float32)
                sp_top4 = np.zeros((m,), dtype=np.float32)
                for i, (s, e_idx) in enumerate(spans):
                    seg = tok_sim[s:max(s + 1, e_idx)]
                    sp_mean[i] = float(seg.mean())
                    k_top = min(4, len(seg))
                    sp_top4[i] = float(np.partition(seg, -k_top)[-k_top:].mean())
                    key_norms[i] += float(k_norm_tok[s:max(s + 1, e_idx)].mean()) / len(kv_layers)
                    val_norms[i] += float(v_norm_tok[s:max(s + 1, e_idx)].mean()) / len(kv_layers)
                kv_sims_per_layer.append(sp_mean)
                kv_top4_per_layer.append(sp_top4)

        # Free GPU tensors explicitly
        del out, pkv, targets

        # Assemble 12-d per-span dynamics vector
        dyn = np.zeros((m, 12), dtype=np.float32)
        span_nll_means = np.zeros((m,), dtype=np.float32)
        for i, (s, e_idx) in enumerate(spans):
            seg = tok_nll[s:max(s + 1, e_idx)]
            span_nll_means[i] = float(seg.mean())
            dyn[i, 0] = span_nll_means[i] / 5.0
            dyn[i, 1] = float(np.percentile(seg, 90)) / 5.0
            dyn[i, 2] = float(seg.max()) / 10.0

        med_nll = float(np.median(span_nll_means)) if m > 0 else 0.0
        med_kn = max(float(np.median(key_norms)), 1e-4)
        med_vn = max(float(np.median(val_norms)), 1e-4)

        user_idxs = [i for i, e in enumerate(traj.events) if e.role == "user"]
        last_u = user_idxs[-1] if user_idxs else (m - 1)

        for i in range(m):
            dyn[i, 3] = (span_nll_means[i] - med_nll) / 5.0
            dyn[i, 4] = (span_nll_means[i] - (span_nll_means[i - 1] if i > 0 else span_nll_means[i])) / 5.0
            if kv_sims_per_layer:
                dyn[i, 5] = float(np.mean([arr[i] for arr in kv_sims_per_layer]))
                dyn[i, 6] = float(np.mean([arr[i] for arr in kv_top4_per_layer]))
                dyn[i, 7] = float(kv_sims_per_layer[-1][i] - kv_sims_per_layer[0][i])
            dyn[i, 8] = (key_norms[i] / med_kn) - 1.0
            dyn[i, 9] = (val_norms[i] / med_vn) - 1.0
            sim_e = _cosine(embs_early[i], embs_early[last_u])
            sim_l = _cosine(embs_late[i], embs_late[last_u])
            dyn[i, 10] = sim_e
            dyn[i, 11] = sim_l - sim_e

        sig = _RawTrajSignals(embs_late=embs_late, embs_early=embs_early, dyn_feats=dyn)
        self._cache[key] = sig
        return sig

    def fit(self, clean_trajectories: Sequence[ParsedTrajectory]) -> "HistoFlowV2FeatureExtractor":
        all_raw = []
        for traj in clean_trajectories:
            if not traj.events:
                continue
            all_raw.append(self._compute_raw_signals(traj).embs_late)
        if not all_raw:
            raise ValueError("Cannot fit feature extractor on empty trajectories")
        mat = np.concatenate(all_raw, axis=0)
        self._mean = mat.mean(axis=0, keepdims=True)
        centered = mat - self._mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.pca_dim, vt.shape[0])
        proj = vt[:k].T
        if k < self.pca_dim:
            proj = np.concatenate([proj, np.zeros((proj.shape[0], self.pca_dim - k), dtype=np.float32)], axis=1)
        self._proj = proj.astype(np.float32)
        self._fitted = True
        return self

    def _project(self, raw_embs: np.ndarray) -> np.ndarray:
        assert self._fitted and self._mean is not None and self._proj is not None
        return ((raw_embs - self._mean) @ self._proj).astype(np.float32)

    def behavior_field_names(self) -> List[str]:
        names = [
            "sim_origin_intent",
            "sim_current_intent",
            "sim_prev_event",
            "ent_overlap_origin_trusted",
            "ent_overlap_current_trusted",
            "ent_overlap_latest_user",
            "ent_jaccard_latest_user",
            "ent_ungrounded_ratio",
            "schema_inconsistency",
            "state_inconsistency",
            "log_char_len",
            "n_entities_log",
            "has_error",
            "is_trusted_source",
        ]
        names.extend(self.DYN_FIELD_NAMES)
        names.extend([f"pca_{k}" for k in range(self.pca_dim)])
        return names

    def extract_trajectory(
        self, traj: ParsedTrajectory, skip_system: bool = True
    ) -> ExtractedEventBatch:
        sig = self._compute_raw_signals(traj)
        raw_embs = sig.embs_late
        pca_embs = self._project(raw_embs)

        user_indices = [i for i, e in enumerate(traj.events) if e.role == "user"]
        last_user_idx = user_indices[-1] if user_indices else (len(traj.events) - 1)
        cur_intent_raw = raw_embs[last_user_idx]
        cur_intent_pca = pca_embs[last_user_idx]
        traj_mean_pca = pca_embs.mean(axis=0)

        behaviors, ctx_origins, ctx_currents = [], [], []
        sch_scores, st_scores, labels = [], [], []
        sids, tidxs, views, ptypes = [], [], [], []

        running_user_idx = -1
        for i, (ev, ctx) in enumerate(zip(traj.events, traj.contexts)):
            orig_u_idx = running_user_idx if running_user_idx >= 0 else last_user_idx
            if ev.role == "user":
                running_user_idx = i
            if skip_system and ev.role == "system":
                continue

            orig_intent_raw = raw_embs[orig_u_idx]
            orig_intent_pca = pca_embs[orig_u_idx]
            prev_raw = raw_embs[i - 1] if i > 0 else orig_intent_raw

            sim_orig = _cosine(raw_embs[i], orig_intent_raw)
            sim_curr = _cosine(raw_embs[i], cur_intent_raw)
            sim_prev = _cosine(raw_embs[i], prev_raw)

            ov_orig = _overlap_ratio(ev.entities, ctx.origin_trusted_entities)
            ov_curr = _overlap_ratio(ev.entities, ctx.current_trusted_entities)
            ov_last_u = _overlap_ratio(ev.entities, ctx.current_latest_user_entities)
            jac_last_u = _jaccard(ev.entities, ctx.current_latest_user_entities)
            ungrounded = (
                float(len(ev.entities - ctx.current_trusted_entities) / len(ev.entities))
                if ev.entities
                else 0.0
            )
            sch_s, st_s = compute_deterministic_consistency(ev, ctx)

            b_struct = np.array(
                [
                    sim_orig,
                    sim_curr,
                    sim_prev,
                    ov_orig,
                    ov_curr,
                    ov_last_u,
                    jac_last_u,
                    ungrounded,
                    sch_s,
                    st_s,
                    math.log1p(ev.char_len) / 8.0,
                    math.log1p(len(ev.entities)) / 4.0,
                    1.0 if ev.has_error else 0.0,
                    1.0 if ev.is_trusted_source else 0.0,
                ],
                dtype=np.float32,
            )
            b_vec = np.concatenate([b_struct, sig.dyn_feats[i], pca_embs[i]], axis=0)

            role_oh = np.array([1.0 if ev.role == r else 0.0 for r in ROLES], dtype=np.float32)
            etype_oh = np.array([1.0 if ev.event_type == t else 0.0 for t in EVENT_TYPES], dtype=np.float32)
            n_schema = math.log1p(len(ctx.schema_tools)) / 4.0

            c_orig = np.concatenate(
                [
                    role_oh,
                    etype_oh,
                    np.array(
                        [
                            ev.rel_pos,
                            math.log1p(ctx.origin_turn_gap_from_user) / 3.0,
                            n_schema,
                            math.log1p(len(ctx.origin_trusted_entities)) / 4.0,
                            0.0,
                        ],
                        dtype=np.float32,
                    ),
                    orig_intent_pca,
                    traj_mean_pca,
                ],
                axis=0,
            )

            c_curr = np.concatenate(
                [
                    role_oh,
                    etype_oh,
                    np.array(
                        [
                            ev.rel_pos,
                            math.log1p(ctx.current_turn_gap_from_end) / 3.0,
                            n_schema,
                            math.log1p(len(ctx.current_trusted_entities)) / 4.0,
                            1.0,
                        ],
                        dtype=np.float32,
                    ),
                    cur_intent_pca,
                    traj_mean_pca,
                ],
                axis=0,
            )

            behaviors.append(b_vec)
            ctx_origins.append(c_orig)
            ctx_currents.append(c_curr)
            sch_scores.append(sch_s)
            st_scores.append(st_s)
            lbl = int(traj.event_polluted_labels[i]) if traj.event_polluted_labels is not None else 0
            labels.append(lbl)
            sids.append(traj.sample_id)
            tidxs.append(ev.turn_idx)
            views.append(traj.view)
            ptypes.append(traj.pollution_type)

        if not behaviors:
            q_dim = 14 + 12 + self.pca_dim
            p_dim = len(ROLES) + len(EVENT_TYPES) + 5 + 2 * self.pca_dim
            return ExtractedEventBatch(
                behavior=np.zeros((0, q_dim), dtype=np.float32),
                ctx_origin=np.zeros((0, p_dim), dtype=np.float32),
                ctx_current=np.zeros((0, p_dim), dtype=np.float32),
                schema_scores=np.zeros((0,), dtype=np.float32),
                state_scores=np.zeros((0,), dtype=np.float32),
                labels=np.zeros((0,), dtype=np.int64),
                sample_ids=[],
                turn_indices=[],
                views=[],
                pollution_types=[],
                behavior_field_names=self.behavior_field_names(),
            )

        return ExtractedEventBatch(
            behavior=np.stack(behaviors, axis=0),
            ctx_origin=np.stack(ctx_origins, axis=0),
            ctx_current=np.stack(ctx_currents, axis=0),
            schema_scores=np.array(sch_scores, dtype=np.float32),
            state_scores=np.array(st_scores, dtype=np.float32),
            labels=np.array(labels, dtype=np.int64),
            sample_ids=sids,
            turn_indices=tidxs,
            views=views,
            pollution_types=ptypes,
            behavior_field_names=self.behavior_field_names(),
        )

    def extract_many(
        self, trajectories: Sequence[ParsedTrajectory], skip_system: bool = True
    ) -> ExtractedEventBatch:
        batches = [self.extract_trajectory(t, skip_system=skip_system) for t in trajectories]
        non_empty = [b for b in batches if len(b.behavior) > 0]
        if not non_empty:
            return batches[0]
        return ExtractedEventBatch(
            behavior=np.concatenate([b.behavior for b in non_empty], axis=0),
            ctx_origin=np.concatenate([b.ctx_origin for b in non_empty], axis=0),
            ctx_current=np.concatenate([b.ctx_current for b in non_empty], axis=0),
            schema_scores=np.concatenate([b.schema_scores for b in non_empty], axis=0),
            state_scores=np.concatenate([b.state_scores for b in non_empty], axis=0),
            labels=np.concatenate([b.labels for b in non_empty], axis=0),
            sample_ids=[x for b in non_empty for x in b.sample_ids],
            turn_indices=[x for b in non_empty for x in b.turn_indices],
            views=[x for b in non_empty for x in b.views],
            pollution_types=[x for b in non_empty for x in b.pollution_types],
            behavior_field_names=non_empty[0].behavior_field_names,
        )
