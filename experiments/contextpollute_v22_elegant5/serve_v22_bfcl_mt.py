#!/usr/bin/env python3
"""ContextPollute v22 — Local OpenAI-Compatible Server for Native BFCL Multi-Turn.

Serves `vanilla` or any of the 5 elegant methods (`e1_harmonic_bandpass_rope` ..
`e5_entropy_intent_anchoring`) for native closed-loop BFCL Multi-Turn evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_V20_DIR = Path(__file__).resolve().parent.parent / "contextpollute_v20_nod3_19routes"
if _V20_DIR.exists() and str(_V20_DIR) not in sys.path:
    sys.path.insert(0, str(_V20_DIR))

from serve_v20_bfcl_mt import (  # noqa: E402
    compute_spans_fallback,
    normalize_openai_messages,
    parse_tool_calls_from_text,
)
from elegant5_core import (  # noqa: E402
    ALL_ELEGANT5_METHODS,
    build_pure_intent_prefix_ids,
    execute_elegant5_method,
    extract_action_spans,
    free_kv,
    get_rope_theta,
    segment_context_roles,
)


class V22InferenceEngine:
    def __init__(
        self,
        model_path: str,
        method: str,
        *,
        max_new_tokens: int = 512,
        trace_path: Optional[str] = None,
    ) -> None:
        valid = {"vanilla"} | set(ALL_ELEGANT5_METHODS)
        if method not in valid:
            raise ValueError(f"Invalid method {method}; expected one of {sorted(valid)}")
        self.method = method
        self.max_new_tokens = max_new_tokens
        self.trace_path = Path(trace_path) if trace_path else None
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        self.dev = next(self.model.parameters()).device
        self.rope_theta = get_rope_theta(self.model, default=1000000.0)
        self.lock = threading.Lock()

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        norm_msgs = normalize_openai_messages(messages)
        full_ids, msg_spans = compute_spans_fallback(self.tokenizer, norm_msgs, tools)
        prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
        roles = segment_context_roles(norm_msgs, msg_spans, len(prefix_ids))
        action_spans = extract_action_spans(norm_msgs, msg_spans, len(prefix_ids))
        budget = min(int(max_tokens or self.max_new_tokens), self.max_new_tokens)

        t0 = time.perf_counter()
        with self.lock:
            with torch.no_grad():
                pre_out = self.model(
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=self.dev),
                    use_cache=True,
                    logits_to_keep=1,
                )
            base_kv = pre_out.past_key_values

            pure_intent_kv: Optional[Any] = None
            if self.method == "e5_entropy_intent_anchoring" and roles.hist_tool_spans:
                pure_prefix = build_pure_intent_prefix_ids(prefix_ids, roles)
                if pure_prefix:
                    with torch.no_grad():
                        p_out = self.model(
                            input_ids=torch.tensor([pure_prefix], dtype=torch.long, device=self.dev),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    pure_intent_kv = p_out.past_key_values

            try:
                raw_txt, trig, meta = execute_elegant5_method(
                    self.method,
                    self.model,
                    self.tokenizer,
                    base_kv,
                    last_id,
                    roles,
                    rope_theta=self.rope_theta,
                    max_new_tokens=budget,
                    pure_intent_kv=pure_intent_kv,
                    action_spans=action_spans,
                )
            finally:
                free_kv(base_kv)
                if pure_intent_kv is not None:
                    free_kv(pure_intent_kv)

        ms = (time.perf_counter() - t0) * 1000.0
        clean_txt, tool_calls = parse_tool_calls_from_text(raw_txt)
        trace = {
            "method": self.method,
            "prompt_tokens": len(full_ids),
            "n_hist_tool_units": len(roles.hist_tool_spans),
            "triggered": bool(trig),
            "latency_ms": round(ms, 1),
            "n_tool_calls": len(tool_calls),
            "meta": meta,
        }
        if self.trace_path:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
        return clean_txt, tool_calls, trace


def serve(args: argparse.Namespace) -> None:
    engine = V22InferenceEngine(
        args.model,
        args.method,
        max_new_tokens=args.max_new_tokens,
        trace_path=args.trace,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/models"):
                self._send_json(200, {"status": "ok", "data": [{"id": args.served_model_name}]})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            clean_txt, tool_calls, trace = engine.generate(
                req.get("messages", []),
                tools=req.get("tools"),
                max_tokens=req.get("max_tokens"),
            )
            msg: Dict[str, Any] = {"role": "assistant", "content": clean_txt or None}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", args.served_model_name),
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }
                ],
                "usage": {"prompt_tokens": trace["prompt_tokens"], "completion_tokens": 0, "total_tokens": trace["prompt_tokens"]},
            }
            self._send_json(200, resp)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[v22 BFCL server] method={args.method} listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description="ContextPollute v22 — BFCL Multi-Turn OpenAI Server")
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, choices=["vanilla"] + ALL_ELEGANT5_METHODS)
    p.add_argument("--served-model-name", default="v22-local")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--trace", default="")
    serve(p.parse_args())


if __name__ == "__main__":
    main()
