"""Minimal D3/CP adapter from agents@1861891.

Ported from contextpollute_dual_gate_v3 (native rendering, atomic turns and
action parsing) and contextpollute_v9_d3_rope (the frozen D3 inference path).
The original files are absent on the CP mechanism branch. No fitting or
oracle span utilities are imported here.
"""
from __future__ import annotations

import bisect
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_historical_thinking(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            m["content"] = _THINK_RE.sub("", m["content"]).strip()
        out.append(m)
    return out


def render_chat(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    clean = strip_historical_thinking(messages)
    try:
        return tok.apply_chat_template(
            clean,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            clean,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )


def compute_message_token_spans(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    max_length: int = 0,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    full_text = render_chat(tok, messages, tools, add_generation_prompt=True)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids: List[int] = enc["input_ids"]
    if max_length > 0 and len(full_ids) > max_length:
        return full_ids, [(0, 0)] * len(messages)

    offsets = enc.get("offset_mapping")
    if not offsets:
        spans: List[Tuple[int, int]] = []
        prev_len = 0
        for idx in range(len(messages)):
            prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
            cur_len = min(len(tok.encode(prefix_text, add_special_tokens=False)), len(full_ids))
            spans.append((prev_len, max(cur_len, prev_len)))
            prev_len = max(cur_len, prev_len)
        return full_ids, spans

    end_chars = [e for _, e in offsets]

    # Fast path 1: Qwen chat template wraps each message in <|im_start|>...<|im_end|>\n
    im_blocks = list(re.finditer(r"<\|im_start\|>.*?<\|im_end\|>\n?", full_text, re.DOTALL))
    if len(im_blocks) == len(messages):
        spans = []
        prev_tok = 0
        for m in im_blocks:
            cur_tok = bisect.bisect_left(end_chars, m.end())
            if cur_tok < len(offsets) and offsets[cur_tok][0] < m.end():
                cur_tok += 1
            cur_tok = min(cur_tok, len(full_ids))
            spans.append((prev_tok, max(cur_tok, prev_tok)))
            prev_tok = max(cur_tok, prev_tok)
        return full_ids, spans

    # Fast path 2: Llama-3 chat template wraps each message in <|start_header_id|>...<|eot_id|>/<|eom_id|>
    llama_blocks = list(re.finditer(r"<\|start_header_id\|>.*?(?:<\|eot_id\|>|<\|eom_id\|>)", full_text, re.DOTALL))
    if len(llama_blocks) == len(messages):
        spans = []
        prev_tok = 0
        for b_idx, m in enumerate(llama_blocks):
            blk_start = m.start()
            blk_end = m.end()
            # Llama-3.1/3.2 injects tool schemas into the first user message ("Given the following functions...").
            # Strip the tool-schema preamble so msg_spans[b_idx] covers ONLY the actual message tokens.
            blk_text = full_text[blk_start:blk_end]
            if messages[b_idx].get("role") == "user" and "Given the following functions" in blk_text:
                msg_content = str(messages[b_idx].get("content") or "").strip()
                if msg_content:
                    pos = full_text.rfind(msg_content, blk_start, blk_end)
                    if pos > blk_start:
                        blk_start = pos
            s_tok = bisect.bisect_left(end_chars, blk_start)
            if blk_start == m.start():
                s_tok = prev_tok
            e_tok = bisect.bisect_left(end_chars, blk_end)
            if e_tok < len(offsets) and offsets[e_tok][0] < blk_end:
                e_tok += 1
            e_tok = min(e_tok, len(full_ids))
            s_tok = min(max(s_tok, prev_tok), e_tok)
            spans.append((s_tok, e_tok))
            prev_tok = max(e_tok, prev_tok)
        return full_ids, spans

    spans = []
    prev_tok = 0
    for idx in range(len(messages)):
        try:
            prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
        except Exception:
            prefix_text = render_chat(tok, messages[: idx + 1], None, add_generation_prompt=False)
        c_end = len(prefix_text)
        cur_tok = bisect.bisect_left(end_chars, c_end)
        if cur_tok < len(offsets) and offsets[cur_tok][0] < c_end:
            cur_tok += 1
        cur_tok = min(cur_tok, len(full_ids))
        spans.append((prev_tok, max(cur_tok, prev_tok)))
        prev_tok = max(cur_tok, prev_tok)
    return full_ids, spans


def build_atomic_tool_turns(messages: Sequence[Dict[str, Any]]) -> List[List[int]]:
    units: List[List[int]] = []
    i = 0
    n = len(messages)
    while i < n:
        role = messages[i].get("role")
        if role == "assistant":
            unit = [i]
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                unit.append(j)
                j += 1
            units.append(unit)
            i = j
        elif role == "tool":
            units.append([i])
            i += 1
        else:
            i += 1
    return units


def parse_action_compat(metrics_mod: Any, raw_text: str) -> Any:
    """Parse tool-call or answer action, adding Llama-3 {"name", "parameters"} JSON support."""
    if metrics_mod is None or not hasattr(metrics_mod, "parse_action_from_text"):
        return raw_text
    parsed = metrics_mod.parse_action_from_text(raw_text)
    if isinstance(parsed, dict) and parsed.get("decision") == "ANSWER":
        txt = raw_text.strip()
        if txt.startswith("{"):
            try:
                obj, _ = json.JSONDecoder().raw_decode(txt)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and (
                    isinstance(obj.get("parameters"), dict) or isinstance(obj.get("arguments"), dict)
                ):
                    args_dict = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj.get("parameters")
                    return {
                        "decision": "CALL_TOOL",
                        "tool_name": obj["name"],
                        "arguments": args_dict or {},
                        "answer": "",
                    }
            except Exception:
                pass
    return parsed


class LowRankBilinearListwiseGate(nn.Module):
    """Exact architecture matching `fit_d3_listwise_gate.py` checkpoints."""

    def __init__(self, d_model: int, n_layers: int = 2, rank: int = 64) -> None:
        super().__init__()
        self.d_in = d_model * n_layers
        self.proj_q = nn.Linear(self.d_in, rank, bias=False)
        self.proj_m = nn.Linear(self.d_in, rank, bias=False)
        self.proj_l = nn.Linear(self.d_in, rank, bias=False)
        self.scalar_head = nn.Linear(4 * n_layers + 4, 1)

    def forward(
        self,
        hq: torch.Tensor,         # [M, d_in]
        hm_mean: torch.Tensor,    # [M, d_in]
        hm_last: torch.Tensor,    # [M, d_in]
        hc: torch.Tensor,         # [M, d_in]
        scalars: torch.Tensor,    # [M, 4*n_layers + 1]
    ) -> torch.Tensor:
        hm_ctr = hm_mean - hm_mean.mean(dim=0, keepdim=True)
        hl_ctr = hm_last - hm_last.mean(dim=0, keepdim=True)

        pq = F.normalize(self.proj_q(hq), p=2, dim=-1)
        pm = F.normalize(self.proj_m(hm_ctr), p=2, dim=-1)
        pl = F.normalize(self.proj_l(hl_ctr), p=2, dim=-1)
        pc = F.normalize(self.proj_m(hc), p=2, dim=-1)

        s_qm = (pq * pm).sum(dim=-1, keepdim=True)
        s_ql = (pq * pl).sum(dim=-1, keepdim=True)
        s_mc = (pm * pc).sum(dim=-1, keepdim=True)
        feats = torch.cat([s_qm, s_ql, s_mc, scalars], dim=-1)
        return self.scalar_head(feats).squeeze(-1)


def score_units_d3(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    gate_model: LowRankBilinearListwiseGate,
    build_atomic_fn: Any,
    hq_list: Optional[Sequence[torch.Tensor]] = None,
) -> List[Tuple[Tuple[int, int], float]]:
    """Score atomic tool turns using exact `fit_d3_listwise_gate.py` feature extraction."""
    n_layers = len(rcpt_prefix_h_list)
    cand_idx: List[Tuple[int, int, int]] = []
    for m_i, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() in ("assistant", "tool") and m_i < len(msg_spans):
            ts, te = msg_spans[m_i]
            te = min(int(te), prefix_len)
            ts = max(0, int(ts))
            if te > ts:
                cand_idx.append((m_i, ts, te))
    if not cand_idx:
        return []

    hq_src = hq_list if hq_list is not None else [rcpt_prefix_h_list[i][-1] for i in range(n_layers)]
    hq_per_layer = [F.normalize(hq_src[i].float(), p=2, dim=-1) for i in range(n_layers)]
    hq_cat = torch.cat(hq_per_layer, dim=-1)

    per_layer_means = [
        [F.normalize(rcpt_prefix_h_list[i][ts:te].float().mean(dim=0), p=2, dim=-1) for _, ts, te in cand_idx]
        for i in range(n_layers)
    ]
    hc_per_layer = [F.normalize(torch.stack(ms, dim=0).mean(dim=0), p=2, dim=-1) for ms in per_layer_means]
    hc_cat = torch.cat(hc_per_layer, dim=-1)

    hm_means, hm_lasts, scalar_rows = [], [], []
    m_cnt = len(cand_idx)
    for r_i, (m_i, ts, te) in enumerate(cand_idx):
        m_vecs = [per_layer_means[i][r_i] for i in range(n_layers)]
        l_vecs = [F.normalize(rcpt_prefix_h_list[i][te - 1].float(), p=2, dim=-1) for i in range(n_layers)]
        hm_means.append(torch.cat(m_vecs, dim=-1))
        hm_lasts.append(torch.cat(l_vecs, dim=-1))
        sc: List[float] = []
        for i in range(n_layers):
            sc.extend([
                float((hq_per_layer[i] * m_vecs[i]).sum().item()),
                float((m_vecs[i] * hc_per_layer[i]).sum().item()),
                float((hq_per_layer[i] * l_vecs[i]).sum().item()),
                float((l_vecs[i] * hc_per_layer[i]).sum().item()),
            ])
        sc.append((r_i + 1) / float(m_cnt))
        scalar_rows.append(sc)

    hq_t = hq_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hc_t = hc_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hm_t = torch.stack(hm_means, dim=0)
    hl_t = torch.stack(hm_lasts, dim=0)
    sc_t = torch.tensor(scalar_rows, dtype=torch.float32)

    with torch.inference_mode():
        probs = torch.sigmoid(gate_model(hq_t, hm_t, hl_t, hc_t, sc_t)).tolist()

    msg_probs = {m_i: float(p) for (m_i, _, _), p in zip(cand_idx, probs)}
    units = build_atomic_fn(poll_msgs)
    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return scored_units


def collect_eos_ids(tok: Any) -> set:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids
