#!/usr/bin/env python3
"""Shared Zero-Shot Dual-Gate + Length-Diluted KV Engine for Cross-Dataset Transfer.

Loads a FROZEN `v4_method_bundle.pt` fitted ONLY on ContextPollute-Bench and applies
Two-Layer Fusion ([mean+last]) Dual-Gate + #14 Length-Diluted KV to arbitrary
multi-turn tool-use conversations (BFCL V4, AgentDojo, etc.) with ZERO retraining.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def get_k_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].keys
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx]
    return past_key_values[l_idx][0]


def get_v_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].values
    if mode == "dynamic":
        return past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][1]


def apply_length_diluted_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.55,
    gamma_v: float = 0.90,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        if head_weights is None:
            hw = torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
        else:
            hw = head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25).to(kt.dtype)
                v_scales = (1.0 - gamma_v * float(prob) * len_factor * hw).clamp(min=0.05).to(vt.dtype)
                kt[:, :, s:e, :].mul_(k_scales)
                vt[:, :, s:e, :].mul_(v_scales)


def build_two_layer_fusion_features(
    hq_list: Sequence[torch.Tensor],
    hm_mean_list: Sequence[torch.Tensor],
    hm_last_list: Sequence[torch.Tensor],
    hc_list: Sequence[torch.Tensor],
    rel_pos: float,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for li in range(len(hq_list)):
        hq = F.normalize(hq_list[li].float(), p=2, dim=-1)
        hm = F.normalize(hm_mean_list[li].float(), p=2, dim=-1)
        hl = F.normalize(hm_last_list[li].float(), p=2, dim=-1)
        hc = F.normalize(hc_list[li].float(), p=2, dim=-1)
        cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        cos_ql = (hq * hl).sum(dim=-1, keepdim=True)
        cos_lc = (hl * hc).sum(dim=-1, keepdim=True)
        rp = torch.tensor([float(rel_pos)], dtype=torch.float32)
        chunks.extend([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp, hq - hl, hq * hl, cos_ql, cos_lc])
    return torch.cat(chunks, dim=-1)


def build_atomic_tool_turns_generic(messages: Sequence[Dict[str, Any]]) -> List[List[int]]:
    """Group consecutive (assistant_with_tool_call, tool_response*) into atomic turn units."""
    units: List[List[int]] = []
    i = 0
    n = len(messages)
    while i < n:
        role = str(messages[i].get("role", "")).lower()
        if role == "assistant":
            unit = [i]
            j = i + 1
            while j < n and str(messages[j].get("role", "")).lower() == "tool":
                unit.append(j)
                j += 1
            if len(unit) > 1 or messages[i].get("tool_calls"):
                units.append(unit)
            else:
                units.append([i])
            i = j
        elif role == "tool":
            units.append([i])
            i += 1
        else:
            i += 1
    return units


def select_polluted_units_generic(
    scored_units: Sequence[Tuple[Tuple[int, int], float]],
    *,
    threshold: float = 0.55,
    margin_over_median: float = 0.08,
    max_masked_units: int = 0,
) -> List[Tuple[Tuple[int, int], float]]:
    if not scored_units:
        return []
    probs = sorted(p for _, p in scored_units)
    n_p = len(probs)
    med = probs[n_p // 2] if (n_p % 2 == 1) else 0.5 * (probs[n_p // 2 - 1] + probs[n_p // 2])
    eff_thr = max(threshold, med + margin_over_median) if len(scored_units) >= 2 else threshold
    chosen = [(sp, p) for sp, p in scored_units if p >= eff_thr]
    if max_masked_units > 0 and len(chosen) > max_masked_units:
        chosen = sorted(chosen, key=lambda x: x[1], reverse=True)[:max_masked_units]
    return chosen


class DualGateKVEngine:
    """Zero-shot wrapper for running frozen ContextPollute Dual-Gate + Length-Diluted KV."""

    def __init__(
        self,
        model_path: str,
        bundle_path: Path,
        v3_dir: Optional[Path] = None,
        *,
        call_threshold: float = 0.50,
        receipt_threshold: float = 0.55,
        margin_over_median: float = 0.08,
        max_masked_units: int = 0,
        max_length: int = 16384,
        max_new_tokens: int = 256,
    ) -> None:
        if v3_dir is not None:
            sys.path.insert(0, str(v3_dir))
        from run_contextpollute_dual_gate_probe import (
            compute_message_token_spans,
            get_decoder_layers,
            get_pre_mlp_module,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._compute_spans = compute_message_token_spans
        self.call_threshold = call_threshold
        self.receipt_threshold = receipt_threshold
        self.margin_over_median = margin_over_median
        self.max_masked_units = max_masked_units
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens

        self.bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.dec_layer = int(self.bundle["decision_layer"])
        self.rcpt_layers = [int(x) for x in self.bundle["receipt_layers"]]
        self.watch_layers = sorted(set(self.rcpt_layers + [self.dec_layer]))

        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()

        self.eos_ids = set(
            self.tok.eos_token_id if isinstance(self.tok.eos_token_id, list) else [self.tok.eos_token_id]
        )
        for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
            tid = self.tok.convert_tokens_to_ids(extra_tok)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)

        self._buf: Dict[int, torch.Tensor] = {}
        self._capture = False
        self._handles = []
        dec_layers = get_decoder_layers(self.model)
        for li in self.watch_layers:
            mod = get_pre_mlp_module(dec_layers[li])

            def _make_h(layer_id: int):
                def _h(_m, inp):
                    if self._capture and inp:
                        self._buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
                return _h

            self._handles.append(mod.register_forward_pre_hook(_make_h(li)))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _greedy_decode(self, last_token_id: int, cache: Any) -> str:
        cur = torch.tensor([[last_token_id]], dtype=torch.long, device=self.model.device)
        gen_ids: List[int] = []
        with torch.inference_mode():
            for _ in range(self.max_new_tokens):
                out = self.model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
                if nxt in self.eos_ids:
                    break
                gen_ids.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=self.model.device)
        return self.tok.decode(gen_ids, skip_special_tokens=True)

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        *,
        mode: str = "length_diluted_kv",
    ) -> Dict[str, Any]:
        """Run one turn with mode in {'vanilla', 'length_diluted_kv', 'length_diluted_kv_uniform'}."""
        full_ids, msg_spans = self._compute_spans(self.tok, list(messages), tools, max_length=self.max_length)
        if len(full_ids) < 2:
            return {"text": "", "p_call": 0.0, "call_gate_open": False, "pred_poll_spans": []}

        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)

        self._buf.clear()
        self._capture = (mode != "vanilla")
        with torch.inference_mode():
            pre_out = self.model(
                input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=self.model.device),
                use_cache=True,
                logits_to_keep=1,
            )
        prefix_cache = pre_out.past_key_values
        rcpt_prefix_h = [self._buf[li].clone() for li in self.rcpt_layers] if self._capture else []

        p_call = 0.0
        call_open = False
        active_poll: List[Tuple[Tuple[int, int], float]] = []

        if mode != "vanilla":
            c_q = copy.deepcopy(prefix_cache)
            self._buf.clear()
            with torch.inference_mode():
                self.model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=self.model.device),
                    past_key_values=c_q,
                    use_cache=False,
                    logits_to_keep=1,
                )
            del c_q
            self._capture = False
            hq_dec = F.normalize(self._buf[self.dec_layer][-1], p=2, dim=-1)
            hq_rcpt = [self._buf[li][-1].clone() for li in self.rcpt_layers]
            self._buf.clear()

            p_call = float(
                torch.sigmoid(hq_dec @ self.bundle["decision_weight"].float() + float(self.bundle["decision_bias"])).item()
            )
            call_open = p_call >= self.call_threshold

            if call_open:
                units = build_atomic_tool_turns_generic(messages)
                cand_mean: Dict[int, List[torch.Tensor]] = {}
                cand_last: Dict[int, List[torch.Tensor]] = {}
                cand_order: List[int] = []
                for m_idx, msg in enumerate(messages):
                    if str(msg.get("role", "")).lower() not in ("assistant", "tool") or m_idx >= len(msg_spans):
                        continue
                    ts, te = msg_spans[m_idx]
                    te = min(te, prefix_len)
                    if te <= ts:
                        continue
                    cand_mean[m_idx] = [rcpt_prefix_h[i][ts:te].mean(dim=0) for i in range(len(self.rcpt_layers))]
                    cand_last[m_idx] = [rcpt_prefix_h[i][te - 1] for i in range(len(self.rcpt_layers))]
                    cand_order.append(m_idx)

                if cand_order:
                    hc_list = [
                        torch.stack([cand_mean[m][i] for m in cand_order], dim=0).mean(dim=0)
                        for i in range(len(self.rcpt_layers))
                    ]
                    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}
                    msg_probs: Dict[int, float] = {}
                    for m_idx in cand_order:
                        feat = build_two_layer_fusion_features(
                            hq_rcpt, cand_mean[m_idx], cand_last[m_idx], hc_list, rank_of[m_idx]
                        )
                        msg_probs[m_idx] = float(
                            torch.sigmoid(
                                feat @ self.bundle["receipt_weight"].float() + float(self.bundle["receipt_bias"])
                            ).item()
                        )
                    scored_units: List[Tuple[Tuple[int, int], float]] = []
                    for u_msgs in units:
                        valid = [m for m in u_msgs if m in msg_probs]
                        if not valid:
                            continue
                        u_s = min(msg_spans[m][0] for m in valid)
                        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
                        if u_e > u_s:
                            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
                    active_poll = select_polluted_units_generic(
                        scored_units,
                        threshold=self.receipt_threshold,
                        margin_over_median=self.margin_over_median,
                        max_masked_units=self.max_masked_units,
                    )

            if active_poll:
                hw = self.bundle.get("head_weights") if mode == "length_diluted_kv" else None
                with torch.inference_mode():
                    apply_length_diluted_kv_inplace(prefix_cache, active_poll, hw)

        text = self._greedy_decode(last_id, prefix_cache)
        del prefix_cache, pre_out
        torch.cuda.empty_cache()

        return {
            "text": text,
            "p_call": p_call,
            "call_gate_open": call_open,
            "pred_poll_spans": [list(sp) for sp, _ in active_poll],
            "msg_spans": [list(sp) for sp in msg_spans],
        }
