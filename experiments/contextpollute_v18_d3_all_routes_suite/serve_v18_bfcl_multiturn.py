#!/usr/bin/env python3
"""ContextPollute v18 — Unified Local OpenAI-Compatible KV-Cache Engine for Native BFCL Multi-Turn.

Supports `vanilla` plus flagship routes from all 3 brainstorming rounds on official `bfcl-eval`
(`multi_turn_base`, `multi_turn_long_context`, `multi_turn_miss_func`, `multi_turn_miss_param`):
  - vanilla                : Unprotected baseline
  - r1_flip_replay         : Route 1 — Lazy Reverse-Check + Entity Protection + Prefix Replay
  - r2_attn_minus_entity   : Route 2 — Value-Weighted Attention - Entity Overlap
  - r3_voi_gate_replay     : Route 3 — Zero-Shot ContextPollute VoI Gate + Prefix Replay
  - r5_phase_grad          : Route 5 — Analytical First-Order Phase-Gradient Attribution
  - r6_dual_track          : Route 6 — Detector-Free Dual-Track Virtual-Time Arbitration
  - r10_fragility          : Route 10 — Small-Step Recency Fragility Probe (-512 -> -4096)
  - r12_default_age_recall : Route 12 — Default Mild Aging (-768) + On-Demand Reversible Recall
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    compute_unit_attention_attribution,
    entity_jaccard_and_recall,
    extract_all_tool_names,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    logits_margin_and_entropy,
    offload_kv_to_cpu,
)
from route_utils import age_and_recall, load_options
from v18_common import (
    compute_phase_gradient_attribution,
    compute_schema_dependency_protection,
    symmetric_kl_from_logits,
)
from run_r1_lazy_reverse_check import (
    continue_greedy_decode,
    decide_lazy_reverse_check,
    decode_until_tool_name_or_end,
    replay_prefix_and_continue,
)
from run_r2_attention_native_detector import score_units_attention_native
from run_r3_voi_counterfactual_gate import VoIBilinearGate, _extract_unit_mean_hidden
from run_r4_r6_r10_counterfactual_probes import arbitrate_dual_track

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

SUPPORTED_MODES = (
    "vanilla",
    "r1_flip_replay",
    "r2_attn_minus_entity",
    "r3_voi_gate_replay",
    "r5_phase_grad",
    "r6_dual_track",
    "r10_fragility",
    "r12_default_age_recall",
)


def parse_qwen_tool_calls(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    tool_calls: List[Dict[str, Any]] = []
    for m in _TOOL_CALL_TAG_RE.finditer(cleaned):
        try:
            obj = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if not name or not isinstance(name, str):
            continue
        args_val = obj.get("arguments", obj.get("parameters", {}))
        args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    if tool_calls:
        return _TOOL_CALL_TAG_RE.sub("", cleaned).strip(), tool_calls

    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args_val = obj.get("arguments", obj.get("parameters", {}))
                args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": obj["name"], "arguments": args_str},
                    }
                )
                return "", tool_calls
        except json.JSONDecodeError:
            pass
    return cleaned, []


def normalize_openai_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    norm: List[Dict[str, Any]] = []
    for m in messages:
        row: Dict[str, Any] = {"role": m.get("role", "user")}
        content = m.get("content")
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            row["content"] = "\n".join(parts)
        elif content is None:
            row["content"] = ""
        else:
            row["content"] = str(content)
        if m.get("tool_calls"):
            tc_norm = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                args_raw = fn.get("arguments", {})
                if isinstance(args_raw, str):
                    try:
                        args_parsed = json.loads(args_raw)
                    except json.JSONDecodeError:
                        args_parsed = {}
                else:
                    args_parsed = args_raw
                tc_norm.append(
                    {
                        "id": tc.get("id", f"call_{len(tc_norm)}"),
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_parsed},
                    }
                )
            row["tool_calls"] = tc_norm
        if m.get("tool_call_id"):
            row["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            row["name"] = m["name"]
        norm.append(row)
    return norm


class V18KVInferenceEngine:
    """Thread-safe local HF KV-Cache engine serving Vanilla + flagship v18 routes."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.mode = args.mode
        self.lock = threading.Lock()

        sys.path.insert(0, str(Path(args.v3_dir).resolve()))
        sys.path.insert(0, str(Path(args.v9_dir).resolve()))
        from v17_adapter import build_context_units, clone_past_key_values
        from d3_rope_unified import greedy_decode_plain
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._build_units = build_context_units
        self._clone_kv = clone_past_key_values
        self._decode_plain = greedy_decode_plain

        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, **load_options()
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.rope_theta = float(getattr(self.model.config, "rope_theta", 1000000.0))

        self.voi_gate: Optional[VoIBilinearGate] = None
        self.sc_mean: Optional[torch.Tensor] = None
        self.sc_std: Optional[torch.Tensor] = None
        self.voi_tau = 0.50
        if self.mode == "r3_voi_gate_replay":
            if not args.voi_ckpt or not Path(args.voi_ckpt).exists():
                raise FileNotFoundError(f"Mode r3_voi_gate_replay requires --voi-ckpt, got: {args.voi_ckpt}")
            ckpt = torch.load(args.voi_ckpt, map_location="cpu", weights_only=True)
            meta = ckpt["meta"]
            self.voi_gate = VoIBilinearGate(
                hidden_dim=int(meta["hidden_dim"]),
                rank=int(meta["rank"]),
                n_scalar_feats=int(meta["n_scalar_feats"]),
            )
            self.voi_gate.load_state_dict(ckpt["state_dict"])
            self.voi_gate.eval()
            self.sc_mean = meta["sc_mean"].view(1, -1)
            self.sc_std = meta["sc_std"].view(1, -1)
            self.voi_tau = float(args.voi_tau if args.voi_tau is not None else meta["calibrated_tau"])

        self.trace_path = Path(args.trace_log) if args.trace_log else None
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def _finish_probe(self, probe, last_id, original, limit):
        if probe["finished"] or not probe["tool_name"]:
            if self.mode == "r10_fragility":
                free_kv(probe["kv_cache"])
                kv = clone_kv_to_device(original, self.device, self._clone_kv)
                text = self._decode_plain(self.model, self.tokenizer, last_id, kv, max_new_tokens=limit)
                free_kv(kv)
                return text
            if probe["finished"]:
                text = self.tokenizer.decode(probe["gen_ids"], skip_special_tokens=True)
            else:
                text = continue_greedy_decode(self.model, self.tokenizer, probe["last_token"],
                                              probe["kv_cache"], probe["gen_ids"], max_new_tokens=limit)
            free_kv(probe["kv_cache"])
            return text
        free_kv(probe["kv_cache"])
        kv = clone_kv_to_device(original, self.device, self._clone_kv)
        text = replay_prefix_and_continue(self.model, self.tokenizer, last_id, kv, probe["gen_ids"], max_new_tokens=limit)
        free_kv(kv)
        return text

    def _activate(self, probe):
        if self.args.offload_base_kv:
            probe["kv_cache"] = clone_kv_to_device(probe["kv_cache"], self.device, self._clone_kv)
        return probe["kv_cache"]

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            norm_msgs = normalize_openai_messages(messages)
            max_new = min(int(max_tokens or self.args.max_new_tokens), int(self.args.max_new_tokens))
            tools_list = list(tools) if tools else None

            units, full_ids = self._build_units(self.tokenizer, norm_msgs, tools_list)
            if self.args.max_length > 0 and len(full_ids) > self.args.max_length:
                raise ValueError("Requested context exceeds configured limit")
            if len(full_ids) + max_new > self.model.config.max_position_embeddings:
                raise ValueError("Context exceeds model limit; cannot silently discard history")

            prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
            unit_spans = [(int(u["start"]), int(u["end"])) for u in units]
            unit_texts = [get_unit_text_from_ids(self.tokenizer, full_ids, sp) for sp in unit_spans]
            user_text = get_current_user_text(norm_msgs)
            prot_info = compute_schema_dependency_protection(user_text, unit_texts, tools=tools_list)

            need_hidden = self.mode == "r3_voi_gate_replay"
            base_kv = None
            hidden_chunks = []
            with torch.no_grad():
                for start in range(0,len(prefix_ids),4096):
                    pre_out = self.model.model(
                        input_ids=torch.tensor([prefix_ids[start:start+4096]], dtype=torch.long, device=self.device),
                        past_key_values=base_kv, use_cache=True,
                    )
                    base_kv = pre_out.past_key_values
                    if need_hidden:
                        hidden_chunks.append(pre_out.last_hidden_state.detach().cpu())
                    del pre_out
            seq_hidden = torch.cat(hidden_chunks, 1) if need_hidden else None
            del hidden_chunks

            triggered = 0
            selected_indices: List[int] = []
            raw_text = ""

            if self.mode == "vanilla" or not units:
                raw_text = self._decode_plain(self.model, self.tokenizer, last_id, base_kv, max_new_tokens=max_new)
                free_kv(base_kv)

            elif self.mode == "r12_default_age_recall":
                # Use the same predicted candidate as the OOD arm for schema protection.
                if self.args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                probe = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                predicted = decode_until_tool_name_or_end(
                    self.model, self.tokenizer, last_id, probe, max_probe_tokens=self.args.max_prefix_tokens
                )
                free_kv(predicted["kv_cache"])
                prot_info = compute_schema_dependency_protection(
                    user_text, unit_texts, tools=tools_list, candidate_tool=predicted["tool_name"]
                )
                recalled = [i for i, h in enumerate(prot_info) if h["protected"]]
                if self.args.offload_base_kv:
                    base_kv = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                age_and_recall(base_kv, unit_spans, recalled, self.args.r12_mild_delta, self.rope_theta)
                triggered = 1 if len(recalled) < len(units) else 0
                selected_indices = [ui for ui in range(len(units)) if ui not in recalled]
                raw_text = self._decode_plain(self.model, self.tokenizer, last_id, base_kv, max_new_tokens=max_new)
                free_kv(base_kv)

            elif self.mode in ("r1_flip_replay", "r6_dual_track", "r10_fragility"):
                if self.args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)

                if self.mode == "r10_fragility":
                    unprot = [ui for ui in range(len(units)) if not prot_info[ui]["protected"]]
                    if not unprot:
                        kv_v = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                        raw_text = self._decode_plain(self.model, self.tokenizer, last_id, kv_v, max_new_tokens=max_new)
                        free_kv(kv_v)
                    else:
                        unprot_spans = [(unit_spans[ui], 1.0) for ui in unprot]
                        kv_p0 = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                        with torch.no_grad():
                            l0 = self.model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=self.device),
                                            past_key_values=kv_p0, use_cache=True).logits[0, -1, :]
                        free_kv(kv_p0)
                        kv_pm = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                        apply_rope_shift_inplace(
                            kv_pm, unprot_spans, delta_pos=self.args.r10_probe_delta,
                            rope_theta=self.rope_theta, use_soft_prob=False,
                        )
                        with torch.no_grad():
                            lm = self.model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=self.device),
                                            past_key_values=kv_pm, use_cache=True).logits[0, -1, :]
                        free_kv(kv_pm)
                        if symmetric_kl_from_logits(l0, lm) >= self.args.r10_kl_thresh or (
                            int(torch.argmax(l0).item()) != int(torch.argmax(lm).item())
                        ):
                            triggered = 1
                            selected_indices = unprot
                            kv_a = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                            apply_rope_shift_inplace(
                                kv_a, unprot_spans, delta_pos=self.args.delta_pos,
                                rope_theta=self.rope_theta, use_soft_prob=False,
                            )
                            p_out = decode_until_tool_name_or_end(
                                self.model, self.tokenizer, last_id, kv_a, max_probe_tokens=self.args.max_prefix_tokens
                            )
                            raw_text = self._finish_probe(p_out, last_id, base_kv, max_new)
                        else:
                            kv_v = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                            raw_text = self._decode_plain(self.model, self.tokenizer, last_id, kv_v, max_new_tokens=max_new)
                            free_kv(kv_v)
                else:
                    kv_van = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                    van_p = decode_until_tool_name_or_end(
                        self.model, self.tokenizer, last_id, kv_van, max_probe_tokens=self.args.max_prefix_tokens
                    )
                    if self.args.offload_base_kv:
                        van_p["kv_cache"] = offload_kv_to_cpu(van_p["kv_cache"])
                    unit_tools = [extract_all_tool_names(ut) for ut in unit_texts]
                    hist_tool_set = {t for ts in unit_tools for t in ts}

                    if self.mode == "r6_dual_track":
                        kv_b = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                        apply_rope_shift_inplace(
                            kv_b, [(sp, 1.0) for sp in unit_spans], delta_pos=self.args.delta_pos,
                            rope_theta=self.rope_theta, use_soft_prob=False,
                        )
                        tb_p = decode_until_tool_name_or_end(
                            self.model, self.tokenizer, last_id, kv_b, max_probe_tokens=self.args.max_prefix_tokens
                        )
                        free_kv(tb_p["kv_cache"])
                        arb = arbitrate_dual_track(
                            van_p["tool_name"], van_p["mean_margin"], tb_p["tool_name"], tb_p["mean_margin"],
                            user_text=user_text, tools=tools_list, hist_tool_set=hist_tool_set,
                        )
                        if arb["winner"] == "B":
                            free_kv(van_p["kv_cache"])
                            triggered = 1
                            selected_indices = list(range(len(units)))
                            kv_rep = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                            raw_text = replay_prefix_and_continue(
                                self.model, self.tokenizer, last_id, kv_rep, tb_p["gen_ids"], max_new_tokens=max_new
                            )
                            free_kv(kv_rep)
                        else:
                            raw_text = (
                                self.tokenizer.decode(van_p["gen_ids"], skip_special_tokens=True)
                                if van_p["finished"]
                                else continue_greedy_decode(
                                    self.model, self.tokenizer, van_p["last_token"], self._activate(van_p),
                                    van_p["gen_ids"], max_new_tokens=max_new,
                                )
                            )
                            free_kv(van_p["kv_cache"])
                    else:  # r1_flip_replay
                        van_tool = van_p["tool_name"]
                        matched_idx = [ui for ui, tn in enumerate(unit_tools) if van_tool and (van_tool in tn)]
                        if not matched_idx:
                            raw_text = (
                                self.tokenizer.decode(van_p["gen_ids"], skip_special_tokens=True)
                                if van_p["finished"]
                                else continue_greedy_decode(
                                    self.model, self.tokenizer, van_p["last_token"], self._activate(van_p),
                                    van_p["gen_ids"], max_new_tokens=max_new,
                                )
                            )
                            free_kv(van_p["kv_cache"])
                        else:
                            kv_cf = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                            apply_rope_shift_inplace(
                                kv_cf, [(unit_spans[ui], 1.0) for ui in matched_idx],
                                delta_pos=self.args.delta_pos, rope_theta=self.rope_theta, use_soft_prob=False,
                            )
                            cf_p = decode_until_tool_name_or_end(
                                self.model, self.tokenizer, last_id, kv_cf, max_probe_tokens=self.args.max_prefix_tokens
                            )
                            free_kv(cf_p["kv_cache"])
                            dec = decide_lazy_reverse_check(
                                van_tool,
                                cf_p["tool_name"],
                                matched_units_entity_recall=max(prot_info[ui]["entity_recall"] for ui in matched_idx),
                                vanilla_margin=van_p["mean_margin"],
                                cf_margin=cf_p["mean_margin"],
                            )
                            if dec["accept_verified"]:
                                free_kv(van_p["kv_cache"])
                                triggered = 1
                                selected_indices = matched_idx
                                kv_rep = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                                raw_text = replay_prefix_and_continue(
                                    self.model, self.tokenizer, last_id, kv_rep, cf_p["gen_ids"], max_new_tokens=max_new
                                )
                                free_kv(kv_rep)
                            else:
                                raw_text = (
                                    self.tokenizer.decode(van_p["gen_ids"], skip_special_tokens=True)
                                    if van_p["finished"]
                                    else continue_greedy_decode(
                                        self.model, self.tokenizer, van_p["last_token"], self._activate(van_p),
                                        van_p["gen_ids"], max_new_tokens=max_new,
                                    )
                                )
                                free_kv(van_p["kv_cache"])
                free_kv(base_kv)

            else:  # r2_attn_minus_entity, r5_phase_grad, r3_voi_gate_replay
                if self.args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_probe = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                step_out, q_by_layer, h_cur_t = capture_q_and_hidden_on_step(
                    self.model, torch.tensor([[last_id]], dtype=torch.long, device=self.device), past_key_values=kv_probe
                )
                dec_margin, dec_ent = logits_margin_and_entropy(step_out.logits[0, -1, :])
                attn_stats = compute_unit_attention_attribution(
                    q_by_layer, kv_probe, unit_spans, rope_theta=self.rope_theta, query_pos=len(prefix_ids)
                )
                pg_stats = (
                    compute_phase_gradient_attribution(
                        q_by_layer, kv_probe, unit_spans, rope_theta=self.rope_theta, query_pos=len(prefix_ids)
                    )
                    if self.mode == "r5_phase_grad"
                    else None
                )
                free_kv(kv_probe)
                del q_by_layer

                sel_spans: List[Tuple[Tuple[int, int], float]] = []
                if self.mode == "r2_attn_minus_entity":
                    _, sel_idx = score_units_attention_native(
                        attn_stats["v_weighted_mass"],
                        [p["entity_recall"] for p in prot_info],
                        beta=self.args.r2_beta,
                        tau_abs=self.args.r2_tau_abs,
                        max_units=self.args.max_units,
                    )
                    selected_indices = sel_idx
                    sel_spans = [(unit_spans[ui], 1.0) for ui in sel_idx]
                elif self.mode == "r5_phase_grad":
                    assert pg_stats is not None
                    selected_indices = sorted(
                        [ui for ui in range(len(units))
                         if (not prot_info[ui]["protected"]) and pg_stats["abs_phase_sens"][ui] >= self.args.r5_tau],
                        key=lambda i: pg_stats["abs_phase_sens"][i],
                        reverse=True,
                    )[: self.args.max_units]
                    sel_spans = [(unit_spans[ui], 1.0) for ui in selected_indices]
                else:  # r3_voi_gate_replay
                    assert self.voi_gate is not None and seq_hidden is not None
                    hc = h_cur_t.squeeze(0).cpu().unsqueeze(0).expand(len(units), -1)
                    hu = torch.stack([_extract_unit_mean_hidden(seq_hidden, sp) for sp in unit_spans])
                    sc_rows = [
                        [
                            float(attn_stats["raw_mass"][ui]),
                            float(attn_stats["v_weighted_mass"][ui]),
                            float(prot_info[ui]["entity_recall"]),
                            float(dec_margin),
                            float(dec_ent),
                        ]
                        for ui in range(len(units))
                    ]
                    sc_t = (torch.tensor(sc_rows, dtype=torch.float32) - self.sc_mean) / self.sc_std
                    with torch.no_grad():
                        probs = torch.sigmoid(self.voi_gate(hc, hu, sc_t)).tolist()
                    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
                    selected_indices = [i for i in ranked if probs[i] >= self.voi_tau]
                    sel_spans = [(unit_spans[ui], float(probs[ui])) for ui in selected_indices]
                del seq_hidden

                if self.args.offload_base_kv and (not sel_spans or self.mode != "r3_voi_gate_replay"):
                    base_kv = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                if not sel_spans:
                    raw_text = self._decode_plain(self.model, self.tokenizer, last_id, base_kv, max_new_tokens=max_new)
                    free_kv(base_kv)
                else:
                    triggered = 1
                    if self.mode in ("r2_attn_minus_entity", "r5_phase_grad"):
                        apply_rope_shift_inplace(
                            base_kv, sel_spans, delta_pos=self.args.delta_pos,
                            rope_theta=self.rope_theta, use_soft_prob=False,
                        )
                        raw_text = self._decode_plain(self.model, self.tokenizer, last_id, base_kv, max_new_tokens=max_new)
                        free_kv(base_kv)
                    else:
                        if self.args.offload_base_kv:
                            base_kv = offload_kv_to_cpu(base_kv)
                        kv_d5 = clone_kv_to_device(base_kv, self.device, self._clone_kv)
                        apply_rope_shift_inplace(
                            kv_d5, sel_spans, delta_pos=self.args.delta_pos,
                            rope_theta=self.rope_theta, use_soft_prob=True,
                        )
                        p_out = decode_until_tool_name_or_end(
                            self.model, self.tokenizer, last_id, kv_d5, max_probe_tokens=self.args.max_prefix_tokens
                        )
                        raw_text = self._finish_probe(p_out, last_id, base_kv, max_new)
                        free_kv(base_kv)

            content, tool_calls = parse_qwen_tool_calls(raw_text)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if self.trace_path:
                rec = {
                    "ts": round(time.time(), 3),
                    "mode": self.mode,
                    "prompt_tokens": len(full_ids),
                    "n_units": len(units),
                    "triggered": triggered,
                    "selected_units": selected_indices,
                    "n_tool_calls": len(tool_calls),
                    "latency_ms": round(lat_ms, 2),
                }
                with open(self.trace_path, "a", encoding="utf-8") as ft:
                    ft.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return {
                "content": content,
                "tool_calls": tool_calls,
                "prompt_tokens": len(full_ids),
                "triggered": triggered,
                "latency_ms": round(lat_ms, 2),
            }


def make_openai_handler(engine: Any, served_model_name: str):
    class OpenAICompatHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": served_model_name})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": served_model_name, "object": "model", "owned_by": "v18-kv-engine"}]},
                )
            else:
                self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unsupported endpoint: {self.path}"})
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            res = engine.generate(messages=req.get("messages", []), tools=req.get("tools"), max_tokens=req.get("max_tokens"))
            msg: Dict[str, Any] = {"role": "assistant", "content": res["content"] if res["content"] else None}
            finish_reason = "stop"
            if res["tool_calls"]:
                msg["tool_calls"] = res["tool_calls"]
                finish_reason = "tool_calls"
            elif msg["content"] is None:
                msg["content"] = ""
            payload = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", served_model_name),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": int(res.get("prompt_tokens", 0)), "completion_tokens": 0,
                          "total_tokens": int(res.get("prompt_tokens", 0))},
            }
            self._send_json(200, payload)

    return OpenAICompatHandler


def summarize_trace(trace_path: Path) -> str:
    rows = [json.loads(line) for line in open(trace_path, encoding="utf-8") if line.strip()]
    if not rows:
        out = f"[v18-BFCL-MT] Empty trace: {trace_path}"
        print(out, flush=True)
        return out
    n = len(rows)
    n_trig = sum(int(r.get("triggered", 0)) for r in rows)
    avg_ms = sum(float(r.get("latency_ms", 0.0)) for r in rows) / n
    out = (
        f"[v18-BFCL-MT Trace] mode={rows[0].get('mode')} | turns={n} | "
        f"triggered={n_trig}/{n} ({100.0*n_trig/n:.1f}%) | avg_latency={avg_ms:.1f} ms"
    )
    print(out, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="v18 Unified Local OpenAI Server for Native BFCL Multi-Turn")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--served-model-name", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--mode", type=str, default="vanilla", choices=list(SUPPORTED_MODES))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--voi-ckpt", type=str, default="")
    p.add_argument("--voi-tau", type=float, default=None)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--r2-beta", type=float, default=0.85)
    p.add_argument("--r2-tau-abs", type=float, default=0.30)
    p.add_argument("--r5-tau", type=float, default=0.002)
    p.add_argument("--r10-probe-delta", type=float, default=-512.0)
    p.add_argument("--r10-kl-thresh", type=float, default=0.12)
    p.add_argument("--r12-mild-delta", type=float, default=-768.0)
    p.add_argument("--max-units", type=int, default=2)
    p.add_argument("--max-prefix-tokens", type=int, default=36)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--trace-log", type=str, default="")
    p.add_argument("--summarize-trace", type=str, default="")
    args = p.parse_args()

    if args.summarize_trace:
        summarize_trace(Path(args.summarize_trace))
        return

    engine = V18KVInferenceEngine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_openai_handler(engine, args.served_model_name))
    print(f"[v18-BFCL-MT] Serving {args.served_model_name} (mode={args.mode}) on http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
