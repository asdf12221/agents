"""HistoFlow v1 — Dual-Backend Feature Extractor (Lightweight CPU + Centered HF Hidden).

Produces fixed-dimension behavioral vectors b_i and dual-temporal context vectors
(c_origin_i, c_current_i) for Flow-CAD / TCCM / Mahalanobis detectors, plus deterministic
auxiliary consistency scores (schema_score, state_score) and human-readable field names
for Flow-CAD additive feature attribution.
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
    """Fast, zero-dependency deterministic hashed BoW + char 3-gram embedding."""
    v = np.zeros(dim, dtype=np.float32)
    if not text:
        return v
    low = text.lower()
    tokens = _WORD_RE.findall(low)
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        v[idx] += sign
    # Lightweight char 3-grams for format/schema sensitivity
    compact = re.sub(r"\s+", " ", low)[:512]
    for i in range(max(0, len(compact) - 2)):
        tri = compact[i : i + 3]
        h = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        v[idx] += 0.35 * sign
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        v /= norm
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
    inter = len(a & b)
    union = len(a | b)
    return float(inter / max(1, union))


def _overlap_ratio(sub: set, ref: set) -> float:
    if not sub:
        return 0.0
    return float(len(sub & ref) / len(sub))


def compute_deterministic_consistency(
    event: StructuredEvent, ctx: DualTemporalContext
) -> Tuple[float, float]:
    """Return (schema_inconsistency, state_inconsistency) in [0, 1]."""
    schema_score = 0.0
    if event.event_type == "tool_call" and event.tool_name:
        if ctx.schema_tools:
            if event.tool_name not in ctx.schema_tools:
                schema_score = 1.0
            else:
                valid_keys = ctx.schema_tools[event.tool_name]
                if event.arg_keys and valid_keys:
                    unknown = event.arg_keys - valid_keys
                    schema_score = float(len(unknown) / max(1, len(event.arg_keys)))

    state_score = 0.0
    if event.entities:
        # Unverified assistant claim introducing entities absent from all trusted sources
        if not event.is_trusted_source:
            ungrounded = event.entities - ctx.current_trusted_entities
            state_score = max(state_score, float(len(ungrounded) / len(event.entities)))
        # Entity mismatch against latest user intent when latest user introduced explicit entities
        if ctx.current_latest_user_entities and event.role != "system":
            if not (event.entities & ctx.current_latest_user_entities):
                # Mild signal: stale entity relative to current user turn
                state_score = max(state_score, 0.5)

    return float(np.clip(schema_score, 0.0, 1.0)), float(np.clip(state_score, 0.0, 1.0))


@dataclass
class ExtractedEventBatch:
    behavior: np.ndarray        # [N, Q]
    ctx_origin: np.ndarray      # [N, P]
    ctx_current: np.ndarray     # [N, P]
    schema_scores: np.ndarray   # [N]
    state_scores: np.ndarray    # [N]
    labels: np.ndarray          # [N] eval-only (0=clean, 1=polluted)
    sample_ids: List[str]
    turn_indices: List[int]
    views: List[str]
    pollution_types: List[str]
    behavior_field_names: List[str]


class HistoFlowFeatureExtractor:
    """Fits PCA + centering strictly on fit_clean trajectories, then extracts (c_origin, c_current, b)."""

    def __init__(
        self,
        backend: str = "lightweight",
        pca_dim: int = 16,
        hash_dim: int = 128,
        hf_model: Optional[Any] = None,
        hf_tokenizer: Optional[Any] = None,
        hf_layer_idx: int = -4,
        max_length: int = 4096,
    ) -> None:
        if backend not in ("lightweight", "hf_hidden"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self.pca_dim = int(pca_dim)
        self.hash_dim = int(hash_dim)
        self.hf_model = hf_model
        self.hf_tokenizer = hf_tokenizer
        self.hf_layer_idx = int(hf_layer_idx)
        self.max_length = int(max_length)

        self._mean: Optional[np.ndarray] = None
        self._proj: Optional[np.ndarray] = None  # [D_raw, pca_dim]
        self._fitted = False
        self._emb_cache: Dict[str, np.ndarray] = {}

    def _traj_cache_key(self, traj: ParsedTrajectory) -> str:
        h = hashlib.md5()
        for e in traj.events:
            h.update(e.role.encode("utf-8"))
            h.update(b"\x00")
            h.update(e.text.encode("utf-8"))
            h.update(b"\x01")
        return h.hexdigest()

    def _raw_event_embeddings(self, traj: ParsedTrajectory) -> np.ndarray:
        """Return [M, D_raw] centered embeddings for all events in one trajectory."""
        ckey = self._traj_cache_key(traj)
        cached = self._emb_cache.get(ckey)
        if cached is not None:
            return cached

        if self.backend == "lightweight":
            embs = np.stack([_hash_ngram_vec(e.text, self.hash_dim) for e in traj.events], axis=0)
            # Center within trajectory to remove prompt-specific anisotropy
            if len(embs) > 1:
                embs = embs - embs.mean(axis=0, keepdims=True)
            res = embs.astype(np.float32)
            self._emb_cache[ckey] = res
            return res

        # hf_hidden backend: single prefill with frozen LLM + prefix-mean centering
        import torch

        if self.hf_model is None or self.hf_tokenizer is None:
            raise RuntimeError("hf_hidden backend requires hf_model and hf_tokenizer")

        dev = next(self.hf_model.parameters()).device
        texts = [f"{e.role}: {e.text}" for e in traj.events]
        # Tokenize per event and concatenate to get exact event spans
        all_ids: List[int] = []
        spans: List[Tuple[int, int]] = []
        for t in texts:
            ids = self.hf_tokenizer.encode(t + "\n", add_special_tokens=False)
            if not ids:
                ids = [self.hf_tokenizer.eos_token_id or 0]
            start = len(all_ids)
            if start + len(ids) > self.max_length:
                rem = max(1, self.max_length - start)
                ids = ids[:rem]
            all_ids.extend(ids)
            spans.append((start, len(all_ids)))
            if len(all_ids) >= self.max_length:
                break
        if not all_ids:
            all_ids = [self.hf_tokenizer.eos_token_id or 0]
        while len(spans) < len(traj.events):
            spans.append((max(0, len(all_ids) - 1), len(all_ids)))

        inp = torch.tensor([all_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            if hasattr(self.hf_model, "model"):
                out = self.hf_model.model(input_ids=inp, output_hidden_states=True, use_cache=False)
            else:
                out = self.hf_model(input_ids=inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[self.hf_layer_idx][0].float().cpu().numpy()  # [L, H]
            del out
        # Prefix-mean centering to eliminate LLM anisotropy cone (r_sys ~ 0.714)
        hs_centered = hs - hs.mean(axis=0, keepdims=True)

        embs = []
        for s, e_idx in spans:
            seg = hs_centered[s:max(s + 1, e_idx)]
            v = seg.mean(axis=0)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                v = v / nrm
            embs.append(v)
        res = np.stack(embs, axis=0).astype(np.float32)
        self._emb_cache[ckey] = res
        return res

    def fit(self, clean_trajectories: Sequence[ParsedTrajectory]) -> "HistoFlowFeatureExtractor":
        """Fit PCA projection strictly on fit_clean trajectories."""
        all_raw = []
        for traj in clean_trajectories:
            if not traj.events:
                continue
            all_raw.append(self._raw_event_embeddings(traj))
        if not all_raw:
            raise ValueError("Cannot fit feature extractor on empty trajectories")
        mat = np.concatenate(all_raw, axis=0)  # [N_tot, D_raw]
        self._mean = mat.mean(axis=0, keepdims=True)
        centered = mat - self._mean
        # Economy SVD for stable PCA
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.pca_dim, vt.shape[0])
        proj = vt[:k].T  # [D_raw, k]
        if k < self.pca_dim:
            pad = np.zeros((proj.shape[0], self.pca_dim - k), dtype=np.float32)
            proj = np.concatenate([proj, pad], axis=1)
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
        names.extend([f"pca_{k}" for k in range(self.pca_dim)])
        return names

    def extract_trajectory(
        self, traj: ParsedTrajectory, skip_system: bool = True
    ) -> ExtractedEventBatch:
        """Extract per-event (behavior, ctx_origin, ctx_current) arrays for a trajectory."""
        raw_embs = self._raw_event_embeddings(traj)
        pca_embs = self._project(raw_embs)

        # Precompute intent embeddings for origin/current context
        user_indices = [i for i, e in enumerate(traj.events) if e.role == "user"]
        last_user_idx = user_indices[-1] if user_indices else (len(traj.events) - 1)
        cur_intent_raw = raw_embs[last_user_idx]
        cur_intent_pca = pca_embs[last_user_idx]

        traj_mean_pca = pca_embs.mean(axis=0)

        behaviors: List[np.ndarray] = []
        ctx_origins: List[np.ndarray] = []
        ctx_currents: List[np.ndarray] = []
        sch_scores: List[float] = []
        st_scores: List[float] = []
        labels: List[int] = []
        sids: List[str] = []
        tidxs: List[int] = []
        views: List[str] = []
        ptypes: List[str] = []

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
            b_vec = np.concatenate([b_struct, pca_embs[i]], axis=0)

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
                            0.0,  # temporal flag: 0 = origin view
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
                            1.0,  # temporal flag: 1 = current view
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
            q_dim = 14 + self.pca_dim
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
