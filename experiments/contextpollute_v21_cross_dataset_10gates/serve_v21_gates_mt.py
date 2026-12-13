#!/usr/bin/env python3
"""Shared transport and decoding policy for selected M and G arms."""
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

from joint_config import HERE,CATS
from cross_dataset_gates_core import ALL_GATES,signals,execute_gated_decode
from kv_geometry_core import ALL_METHODS,free_kv,offload_kv_to_cpu
from serve_v20_bfcl_mt import V20RuntimeEngine,parse_tool_calls_from_text,normalize_openai_messages

class JointEngine(V20RuntimeEngine):
    @torch.no_grad()
    def generate(self,messages,tools=None,max_tokens=256):
        # BFCL typically supplies only a user message first. Give template-injected
        # schema its own span for all arms, including vanilla and schema actuators.
        if messages and messages[0].get("role")!="system":
            messages=[dict(role="system",content="You are a helpful assistant.")]+list(messages)
        if self.mode not in ALL_GATES:
            return super().generate(messages,tools=tools,max_tokens=max_tokens)
        from run_contextpollute_dual_gate_probe import compute_message_token_spans
        with self.lock:
            t0=time.perf_counter()
            dev=next(self.model.parameters()).device
            msgs=normalize_openai_messages(messages)
            ids,ms=compute_message_token_spans(self.tokenizer,msgs,tools or None,max_length=0)
            limit=min(256,int(max_tokens))
            if len(ids)<2 or len(ids)+limit>self.model.config.max_position_embeddings:
                raise ValueError("Context limit")
            prefix,last=ids[:-1],int(ids[-1])
            base=None
            for j in range(0,len(prefix),4096):
                base=self.model(input_ids=torch.tensor([prefix[j:j+4096]],device=dev),
                    past_key_values=base,use_cache=True,logits_to_keep=1).past_key_values
            roles,sig=signals(self.model,self.tokenizer,msgs,tools,base,prefix,last,[self.mode],self.rope_theta,ms)
            if self.offload_base_kv:
                base=offload_kv_to_cpu(base)
            raw,trig,debug=execute_gated_decode(self.mode,self.model,self.tokenizer,base,last,roles,sig,
                                rope_theta=self.rope_theta,max_new_tokens=limit)
            free_kv(base)
            content,calls=parse_tool_calls_from_text(raw)
            return content,calls,dict(mode=self.mode,triggered=bool(trig),n_hist_tool_units=len(roles.hist_tool_spans),
                     prompt_tokens=len(ids),latency_ms=round(1000*(time.perf_counter()-t0),1),diagnostics=debug)

def make_handler(engine, served_model_name, trace_log=None):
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
            if trace_log:
                sid=self.headers["X-BFCL-ID"]
                attempt=self.headers["X-Attempt"]
                step=int(self.headers["X-Request"])
                if not attempt or not any(sid in {f"{c}_{i}" for i in range(200)} for c in CATS):
                    raise ValueError("Unknown BFCL request")
                with open(trace_log,"a") as fp:
                    fp.write(json.dumps(dict(**meta,id=sid,attempt=attempt,step=step,
                              n_tool_calls=len(tool_calls)),allow_nan=False)+"\n")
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
    p = argparse.ArgumentParser(description="ContextPollute v20/v21 — BFCL Multi-Turn Local OpenAI Server")
    p.add_argument("--model", required=True)
    p.add_argument("--served-model-name", default="")
    p.add_argument("--mode", default="vanilla", choices=["vanilla"] + ALL_METHODS + ALL_GATES)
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
    engine = JointEngine(
        model, tokenizer, args.mode, offload_base_kv=args.offload_base_kv, trace_log=None
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, served,args.trace_log))
    print(f"[joint-server] Serving on http://{args.host}:{args.port} | model={served} | mode={args.mode}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
