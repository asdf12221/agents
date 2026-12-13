#!/usr/bin/env python3
"""ContextPollute v20 — Local OpenAI-Compatible Server for Native BFCL Multi-Turn.

Serves any v20 mode (`vanilla` or any of `m1_temporal_bandgap` .. `m19_star_topology_rope`)
for native closed-loop BFCL Multi-Turn (`multi_turn_base,multi_turn_long_context`) on
Qwen3-4B, Hermes-3-Llama-3.1-8B, or Llama-3.1-8B-Instruct.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from suite_config import HERE
from kv_geometry_core import (
    ALL_METHODS,
    clone_kv_to_device,
    compute_attention_diagnostics,
    execute_v20_method,
    free_kv,
    get_decoder_layers,
    get_rope_theta,
    offload_kv_to_cpu,
    segment_context_roles,
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RAW_JSON_CALL_RE = re.compile(r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\}', re.DOTALL)


def parse_tool_calls_from_text(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse Qwen3 / Hermes `<tool_call>{...}</tool_call>` or bare JSON tool calls."""
    calls: List[Dict[str, Any]] = []
    matches = list(_TOOL_CALL_TAG_RE.finditer(text))
    if matches:
        for m in matches:
            try:
                obj = json.loads(m.group(1))
                name = str(obj.get("name", ""))
                args = obj.get("arguments", {})
                if name:
                    calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:10]}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                            },
                        }
                    )
            except Exception:
                continue
        clean_txt = _TOOL_CALL_TAG_RE.sub("", text).strip()
        return clean_txt, calls

    # Fallback: bare JSON function call (common in Hermes/Llama outputs)
    raw_matches = list(_RAW_JSON_CALL_RE.finditer(text))
    for m in raw_matches:
        try:
            obj = json.loads(m.group(0))
            name = str(obj.get("name", ""))
            args = obj.get("arguments", {})
            if name:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
        except Exception:
            continue
    if calls:
        clean_txt = _RAW_JSON_CALL_RE.sub("", text).strip()
        return clean_txt, calls
    return text.strip(), []


def normalize_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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


def compute_spans_fallback(
    tokenizer: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Incremental chat-template token span calculator (model-agnostic)."""
    kwargs: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
    if tools:
        kwargs["tools"] = tools

    spans: List[Tuple[int, int]] = []
    prev_len = 0
    for i in range(len(messages)):
        sub = messages[: i + 1]
        try:
            ids_i = tokenizer.apply_chat_template(sub, **kwargs)
        except TypeError:
            ids_i = tokenizer.apply_chat_template(sub, tokenize=True, add_generation_prompt=False)
        if not isinstance(ids_i, list):
            ids_i = list(ids_i)
        cur_len = len(ids_i)
        spans.append((prev_len, max(prev_len, cur_len)))
        prev_len = cur_len

    try:
        full_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **({"tools": tools} if tools else {})
        )
    except TypeError:
        full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if not isinstance(full_ids, list):
        full_ids = list(full_ids)
    return full_ids, spans


class V20RuntimeEngine:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        mode: str,
        *,
        offload_base_kv: bool = True,
        trace_log: Optional[str] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode
        self.offload_base_kv = offload_base_kv
        self.trace_log = Path(trace_log) if trace_log else None
        self.lock = threading.Lock()
        self.rope_theta = get_rope_theta(model, default=1000000.0)

        self.dec_layers = get_decoder_layers(model)
        self.n_layers = len(self.dec_layers)
        self.shallow_li = max(0, min(self.n_layers - 1, int(round(0.25 * (self.n_layers - 1)))))
        self.mid_li = max(0, min(self.n_layers - 1, int(round(0.55 * (self.n_layers - 1)))))
        self.deep_li = max(0, min(self.n_layers - 1, int(round(0.75 * (self.n_layers - 1)))))

        self.need_diag = mode in {
            "m4_mass_budgeted_rope",
            "m6_highfreq_guided_rope",
            "m14_layer_disagreement_gate",
            "m18_online_induction_heads",
        }
        self.need_m10 = mode == "m10_counterfactual_q_align"

        watch = {self.shallow_li, self.mid_li, self.deep_li} if self.need_diag else set()
        if mode == "m18_online_induction_heads":
            watch.update(range(int(self.n_layers * 0.25), self.n_layers))
        self.m10_layers = sorted({self.mid_li, self.deep_li}) if self.need_m10 else []
        watch.update(self.m10_layers)

        self._buf: Dict[int, torch.Tensor] = {}
        self._cap_on = [False]
        self._handles = []
        for li in sorted(watch):
            def _make_h(layer_id: int):
                def _h(_m, inp):
                    if self._cap_on[0] and inp:
                        self._buf[layer_id] = inp[0][0, -1].detach().float().cpu()
                return _h
            self._handles.append(self.dec_layers[li].register_forward_pre_hook(_make_h(li)))

    @torch.no_grad()
    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 512,
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        with self.lock:
            t0 = time.perf_counter()
            dev = next(self.model.parameters()).device
            messages=normalize_openai_messages(messages)
            if getattr(self.tokenizer,"is_fast",False):
                from run_contextpollute_dual_gate_probe import compute_message_token_spans
                full_ids,msg_spans=compute_message_token_spans(self.tokenizer,messages,tools or None,max_length=0)
            else:
                full_ids,msg_spans=compute_spans_fallback(self.tokenizer,messages,tools)
            max_tokens=min(256,int(max_tokens))
            if len(full_ids)<2 or len(full_ids)+max_tokens>getattr(self.model.config,"max_position_embeddings",131072):
                raise ValueError("Invalid BFCL input length")
            prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
            roles = segment_context_roles(messages, msg_spans, len(prefix_ids))

            self._cap_on[0] = False
            base_kv=None
            for start in range(0,len(prefix_ids),4096):
                pre_out=self.model(input_ids=torch.tensor([prefix_ids[start:start+4096]],device=dev),
                    past_key_values=base_kv,use_cache=True,logits_to_keep=1)
                base_kv=pre_out.past_key_values
                del pre_out

            diag: Dict[str, Any] = {}
            if self.need_diag and roles.hist_tool_spans:
                self._buf.clear()
                self._cap_on[0] = True
                kv_p = clone_kv_to_device(base_kv, dev)
                self.model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                    past_key_values=kv_p,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self._cap_on[0] = False
                diag = compute_attention_diagnostics(
                    self.model, kv_p, self._buf, roles, rope_theta=self.rope_theta
                )
                free_kv(kv_p)

            pure_q_states: Optional[Dict[int, torch.Tensor]] = None
            if self.need_m10 and roles.last_user_span is not None and roles.hist_tool_spans:
                us, ue = roles.last_user_span
                u_ids = prefix_ids[us:ue] + [last_id]
                if len(u_ids) >= 2:
                    self._buf.clear()
                    self._cap_on[0] = True
                    self.model(
                        input_ids=torch.tensor([u_ids], dtype=torch.long, device=dev),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    self._cap_on[0] = False
                    pure_q_states = {li: self._buf[li].clone() for li in self.m10_layers if li in self._buf}

            if self.offload_base_kv:
                base_kv = offload_kv_to_cpu(base_kv)

            raw_text, triggered = execute_v20_method(
                self.mode,
                self.model,
                self.tokenizer,
                base_kv,
                last_id,
                roles,
                diag,
                rope_theta=self.rope_theta,
                max_new_tokens=max_tokens,
                pure_q_states=pure_q_states,
            )
            free_kv(base_kv)
            clean_text, tool_calls = parse_tool_calls_from_text(raw_text)
            ms = (time.perf_counter() - t0) * 1000.0
            meta = {
                "mode": self.mode,
                "triggered": bool(triggered),
                "n_hist_tool_units": len(roles.hist_tool_spans),
                "prompt_tokens": len(full_ids),
                "latency_ms": round(ms, 1),
            }
            if self.trace_log is not None:
                self.trace_log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.trace_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**meta, "n_tool_calls": len(tool_calls)}, ensure_ascii=False) + "\n")
            return clean_text, tool_calls, meta


def make_handler(engine: V20RuntimeEngine, served_model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "mode": engine.mode})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": served_model_name, "object": "model"}]},
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages", [])
            tools = req.get("tools")
            max_tokens = int(req.get("max_tokens", 512) or 512)

            content, tool_calls, meta = engine.generate(messages, tools=tools, max_tokens=max_tokens)
            msg: Dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": served_model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }
                ],
                "usage": {"prompt_tokens": meta["prompt_tokens"], "completion_tokens": 0, "total_tokens": meta["prompt_tokens"]},
            }
            self._send_json(200, resp)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="ContextPollute v20 — BFCL Multi-Turn Local OpenAI Server")
    p.add_argument("--model", required=True)
    p.add_argument("--served-model-name", default="")
    p.add_argument("--mode", default="vanilla", choices=["vanilla"] + ALL_METHODS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18100)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--trace-log", default="")
    args = p.parse_args()
    if args.host!="127.0.0.1": raise ValueError("Loopback only")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"":0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    served = args.served_model_name or args.model
    engine = V20RuntimeEngine(
        model, tokenizer, args.mode, offload_base_kv=args.offload_base_kv, trace_log=args.trace_log or None
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, served))
    print(f"[v20-server] Serving on http://{args.host}:{args.port} | model={served} | mode={args.mode}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
