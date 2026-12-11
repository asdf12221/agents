#!/usr/bin/env python3
"""
Production-Ready Streaming D3 + D5 Multi-Turn KV Routing Engine.

Solves 4 core engineering gaps between research prototypes and real Agent serving:
  1. 8 KB Per-Turn Incremental Hidden-State Cache:
     Stores ONLY a single mean-pooled hidden vector per historical turn/chunk (~8 KB)
     when that turn is first prefilled — zero re-prefill of historical hidden states on
     subsequent turns.
  2. Differential Reversible RoPE State Machine:
     Tracks `current_delta[span_id]` for every span in the KV cache. On each new turn t+1,
     computes `target_delta` and applies ONLY `delta_diff = target_delta - current_delta`:
       - Isolate conflicting span:  0 -> -4096  (applies R(-4096))
       - Restore on historical Q: -4096 -> 0    (applies R(+4096), 0ms exact restoration)
       - Already isolated:        -4096 -> -4096 (no-op, 0.00ms)
  3. Fine-Grained Sub-Chunking for Long Tool Returns / RAG Documents:
     Automatically partitions long spans (> chunk_tokens) into sub-chunks so D3+D5 ages
     only the polluted/outdated sub-chunk without collateral damage to benign facts.
  4. Multi-Tenant Shared-Prefix Safety Guard (CoW / Auto-D2 Fallback):
     If a span overlaps a read-only shared prefix (`span_start < readonly_prefix_len`),
     automatically routes that span to read-only Log-Prior bias (D2) instead of mutating
     shared KV blocks in-place.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class SpanRecord:
    span_id: str
    token_start: int
    token_end: int
    role: str
    pooled_hidden: Optional[torch.Tensor] = None
    current_delta: float = 0.0
    last_prob: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return max(0, self.token_end - self.token_start)

    @property
    def vector_bytes(self) -> int:
        if self.pooled_hidden is None:
            return 0
        return int(self.pooled_hidden.numel() * self.pooled_hidden.element_size())


def split_span_into_chunks(
    token_start: int,
    token_end: int,
    chunk_tokens: int = 128,
    min_tail_tokens: int = 32,
) -> List[Tuple[int, int]]:
    """Splits a long token span into fine-grained sub-chunks to prevent collateral aging."""
    length = token_end - token_start
    if length <= 0:
        return []
    if chunk_tokens <= 0 or length <= chunk_tokens:
        return [(token_start, token_end)]
    chunks: List[Tuple[int, int]] = []
    cur = token_start
    while cur < token_end:
        nxt = min(token_end, cur + chunk_tokens)
        if token_end - nxt < min_tail_tokens and nxt < token_end:
            nxt = token_end
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


class StreamingD3D5Session:
    """
    Stateful multi-turn KV session manager implementing:
      - Incremental ~8 KB span vector caching
      - Differential reversible RoPE state machine (delta_diff = target - current)
      - Multi-tenant shared-prefix read-only guard (auto-routes shared spans to D2 bias)
    """

    def __init__(
        self,
        *,
        delta_age: float = -4096.0,
        rope_theta: float = 1000000.0,
        start_layer_frac: float = 0.15,
        readonly_prefix_len: int = 0,
        chunk_tokens: int = 128,
        d2_eps: float = 0.05,
    ) -> None:
        self.delta_age = float(delta_age)
        self.rope_theta = float(rope_theta)
        self.start_layer_frac = float(start_layer_frac)
        self.readonly_prefix_len = int(readonly_prefix_len)
        self.chunk_tokens = int(chunk_tokens)
        self.d2_eps = float(d2_eps)
        self.spans: Dict[str, SpanRecord] = {}
        self.history_ops: List[Dict[str, Any]] = []

    def register_turn_spans(
        self,
        base_id: str,
        token_start: int,
        token_end: int,
        role: str = "tool",
        hidden_seq: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SpanRecord]:
        chunks = split_span_into_chunks(token_start, token_end, chunk_tokens=self.chunk_tokens)
        created: List[SpanRecord] = []
        for idx, (s, e) in enumerate(chunks):
            sid = f"{base_id}_c{idx}" if len(chunks) > 1 else base_id
            vec: Optional[torch.Tensor] = None
            if hidden_seq is not None:
                if hidden_seq.shape[0] >= e:
                    seg = hidden_seq[s:e]
                else:
                    rel_s = max(0, s - token_start)
                    rel_e = min(hidden_seq.shape[0], e - token_start)
                    seg = hidden_seq[rel_s:rel_e]
                if seg.numel() > 0:
                    vec = seg.float().mean(dim=0).to(torch.float16).cpu()
            rec = SpanRecord(
                span_id=sid,
                token_start=s,
                token_end=e,
                role=role,
                pooled_hidden=vec,
                current_delta=0.0,
                metadata=dict(metadata or {}),
            )
            self.spans[sid] = rec
            created.append(rec)
        return created

    def total_cached_vector_bytes(self) -> int:
        return sum(r.vector_bytes for r in self.spans.values())

    def sync_kv_to_targets(
        self,
        past_key_values: Any,
        target_probs: Dict[str, float],
        *,
        apply_d5_fn: Any,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        n_aged = 0
        n_restored = 0
        n_noop = 0
        readonly_d2_spans: List[Tuple[Tuple[int, int], float]] = []

        for sid, rec in self.spans.items():
            prob = float(target_probs.get(sid, 0.0))
            rec.last_prob = prob
            active = prob >= threshold
            target_delta = (self.delta_age * prob) if active else 0.0

            if rec.token_start < self.readonly_prefix_len:
                if active:
                    readonly_d2_spans.append(((rec.token_start, rec.token_end), prob))
                continue

            delta_diff = target_delta - rec.current_delta
            if abs(delta_diff) < 1e-3:
                n_noop += 1
                continue

            apply_d5_fn(
                past_key_values,
                [((rec.token_start, rec.token_end), 1.0)],
                delta_pos=delta_diff,
                rope_theta=self.rope_theta,
                start_layer_frac=self.start_layer_frac,
            )
            if delta_diff < 0:
                n_aged += 1
            else:
                n_restored += 1
            rec.current_delta = target_delta

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "op_ms": round(elapsed_ms, 3),
            "n_aged": n_aged,
            "n_restored": n_restored,
            "n_noop": n_noop,
            "readonly_d2_spans": readonly_d2_spans,
            "cached_vec_kb": round(self.total_cached_vector_bytes() / 1024.0, 2),
        }
        self.history_ops.append(stats)
        return stats

    def restore_all_spans(self, past_key_values: Any, *, apply_d5_fn: Any) -> Dict[str, Any]:
        return self.sync_kv_to_targets(past_key_values, {}, apply_d5_fn=apply_d5_fn)
