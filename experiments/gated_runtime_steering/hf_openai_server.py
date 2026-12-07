#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions server for local Qwen3 HF models."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        msg: dict[str, Any] = {"role": role, "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            msg["name"] = m["name"]
        out.append(msg)
    return out


def parse_qwen_response(text: str) -> tuple[str | None, list[dict[str, Any]] | None]:
    calls = []
    for m in _TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": obj["name"],
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
        except ValueError:
            pass
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    if calls:
        return (cleaned or None), calls
    return text.strip(), None


def make_handler(model: Any, tok: Any, model_id: str, gen_lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model"}]},
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = normalize_messages(req.get("messages", []))
            tools = req.get("tools") or None
            resp_fmt = req.get("response_format")
            if isinstance(resp_fmt, dict) and resp_fmt.get("type") == "json_schema":
                schema = (resp_fmt.get("json_schema") or {}).get("schema")
                if schema:
                    schema_hint = (
                        "\n\nYou MUST respond with ONLY a valid JSON object matching this exact JSON schema "
                        "(no markdown fences, no extra keys):\n"
                        + json.dumps(schema, ensure_ascii=False)
                    )
                    if messages and messages[0]["role"] == "system":
                        messages[0] = {**messages[0], "content": messages[0]["content"] + schema_hint}
                    else:
                        messages.insert(0, {"role": "system", "content": schema_hint.strip()})
            max_tokens = min(int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024), 2048)
            temperature = float(req.get("temperature") or 0.0)

            try:
                prompt = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=False,
                )

            with gen_lock:
                inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                prompt_toks = int(inputs["input_ids"].shape[1])
                do_sample = temperature > 1e-4
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": tok.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                with torch.inference_mode():
                    out = model.generate(**inputs, **gen_kwargs)
                gen_ids = out[0, prompt_toks:]
                comp_toks = int(gen_ids.shape[0])
                raw_text = tok.decode(gen_ids, skip_special_tokens=True)

            content, tool_calls = parse_qwen_response(raw_text)
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            else:
                finish_reason = "stop"

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                },
            )

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-id", default="Qwen3-8B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": "cuda:0"},
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).eval()
    print(f"Serving {args.model_id} on http://{args.host}:{args.port}/v1", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(model, tok, args.model_id, threading.Lock()))
    srv.serve_forever()


if __name__ == "__main__":
    main()
