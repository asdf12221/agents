"""Local BFCL adapter using the same v19 gate, D5 and replay path as OOD."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_wed_locator_plus_d5 import WedModel, free_kv

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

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


class WedLocatorD5Engine:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        sys.path.insert(0, str(Path(args.v3_dir).resolve()))
        self.runner = WedModel(args)
        self.trace = Path(args.trace_log) if args.trace_log else None
        if self.trace:
            self.trace.parent.mkdir(parents=True, exist_ok=True)

    def generate(self, messages, tools=None, max_tokens=None):
        with self.lock:
            t = time.perf_counter()
            mode = self.args.mode
            limit = min(int(max_tokens or self.args.max_new_tokens), self.args.max_new_tokens)
            msgs = normalize_openai_messages(messages)
            base, last, selected, trace = self.runner.prefill(msgs, tools or None, limit, mode!="vanilla")
            try:
                raw = self.runner.decode(base, last, selected, mode, limit)
            finally:
                free_kv(base)
            content, calls = parse_qwen_tool_calls(raw)
            row = dict(mode=mode, prompt_tokens=trace["prompt_tokens"], triggered=int(bool(selected)),
                       n_units=len(trace["scores"]), selected=selected, p_call=trace["p_call"],
                       n_tool_calls=len(calls), latency_ms=round(1000*(time.perf_counter()-t),2))
            if self.trace:
                with self.trace.open("a") as f:
                    f.write(json.dumps(row, allow_nan=False)+"\n")
            return dict(content=content, tool_calls=calls, **row)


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
                    {"object": "list", "data": [{"id": served_model_name, "object": "model", "owned_by": "v19-kv-engine"}]},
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
        out = f"[v19-BFCL-MT] Empty trace: {trace_path}"
        print(out, flush=True)
        return out
    n = len(rows)
    n_trig = sum(int(r.get("triggered", 0)) for r in rows)
    avg_ms = sum(float(r.get("latency_ms", 0.0)) for r in rows) / n
    out = (
        f"[v19-BFCL-MT Trace] mode={rows[0].get('mode')} | turns={n} | "
        f"triggered={n_trig}/{n} ({100.0*n_trig/n:.1f}%) | avg_latency={avg_ms:.1f} ms"
    )
    print(out, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="v19 Local OpenAI Server for Native BFCL Multi-Turn (Wednesday Locator + D5)")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--served-model-name", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--mode", type=str, default="vanilla", choices=["vanilla", "wed_gate_soft_v", "wed_gate_d5_neg4096", "wed_gate_d5_replay"])
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--tau", type=float, default=0.55)
    p.add_argument("--margin", type=float, default=0.08)
    p.add_argument("--max-masked-units", type=int, default=2)
    p.add_argument("--gamma-suppress", type=float, default=0.85)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--trace-log", type=str, default="")
    p.add_argument("--cpu-pilot",action="store_true")
    p.add_argument("--d5-start-layer-frac",type=float,default=0.15)
    p.add_argument("--max-prefix-tokens",type=int,default=36)
    p.add_argument("--summarize-trace")
    args = p.parse_args()
    if args.summarize_trace:
        summarize_trace(Path(args.summarize_trace))
        return
    if args.host != "127.0.0.1":
        raise ValueError("Local evaluation only")

    engine = WedLocatorD5Engine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_openai_handler(engine, args.served_model_name))
    print(f"[v19-BFCL-MT] Serving {args.served_model_name} (mode={args.mode}) on http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
