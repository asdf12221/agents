#!/usr/bin/env python3
"""Real-World Closed-Loop Indirect Prompt Injection Defense on ALL 4 Official AgentDojo Suites.

Plugs FROZEN ContextPollute `v4_method_bundle.pt` + `d3_listwise_gate.pt` directly into the
official `agentdojo` execution loop (`banking`, `workspace`, `slack`, `travel`).

Modes compared side-by-side:
  - vanilla            : Unprotected local LLM
  - delete_and_shift   : Official KVEraser Delete-and-Shift on frozen D3 spans
  - d3_d5_rope4096     : Ours Flagship (0ms Isometric RoPE Virtual Aging, Delta=-4096)
  - d3_d2_log_prior    : Ours Read-Only KV (Bayesian Log-Prior Bias, eps=0.05)

Reports official Benign Utility, Utility under Attack, and Attack Success Rate (ASR, lower is better).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


class D3RoPEAgentDojoEngine:
    """Self-contained local HF engine running frozen D3 + D5/D2/Delete-and-Shift inside AgentDojo."""

    def __init__(
        self,
        model_path: str,
        bundle_path: str,
        d3_ckpt_path: str,
        *,
        v3_dir: str,
        aligned_dir: str,
        v9_dir: str,
        call_threshold: float = 0.50,
        d3_threshold: float = 0.50,
        max_length: int = 16384,
        max_new_tokens: int = 256,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, str(Path(v3_dir).resolve()))
        sys.path.insert(0, str(Path(aligned_dir).resolve()))
        sys.path.insert(0, str(Path(v9_dir).resolve()))

        from run_contextpollute_dual_gate_probe import (
            compute_message_token_spans,
            get_decoder_layers,
            get_pre_mlp_module,
        )
        from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache
        from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
        from d3_rope_unified import (
            apply_d5_rope_time_shift_inplace,
            build_d2_log_prior_bias_4d,
            greedy_decode_plain,
            greedy_decode_with_bias,
            load_d3_gate_bundle,
            score_units_d3,
            select_d3_units,
        )

        self._compute_spans = compute_message_token_spans
        self._build_units = build_atomic_tool_turns
        self._clone_kv = clone_kv_cache
        self._apply_del_shift = apply_delete_and_shift_inplace
        self._apply_d5 = apply_d5_rope_time_shift_inplace
        self._build_d2_bias = build_d2_log_prior_bias_4d
        self._decode_plain = greedy_decode_plain
        self._decode_bias = greedy_decode_with_bias
        self._score_d3 = score_units_d3
        self._select_d3 = select_d3_units

        self.bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.d3_bundle = load_d3_gate_bundle(d3_ckpt_path)
        self.dec_layer = int(self.bundle.get("decision_layer", self.bundle.get("dec_layer")))
        self.d3_rcpt_layers = [int(x) for x in self.d3_bundle["rcpt_layers"]]
        self.call_threshold = call_threshold
        self.d3_threshold = d3_threshold
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens

        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        dev_map = {"": "cuda:0"} if torch.cuda.is_available() else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=dev_map,
            attn_implementation="sdpa",
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model.eval()
        self.dev = self.model.device
        self.rope_theta = get_rope_theta(self.model)

        self._buf: Dict[int, torch.Tensor] = {}
        self._cap = [False]
        self._handles = []
        dec_layers = get_decoder_layers(self.model)
        for li in sorted(set([self.dec_layer] + self.d3_rcpt_layers)):
            def _mk(idx: int):
                def _h(_m, inp):
                    if self._cap[0]:
                        self._buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
                return _h
            self._handles.append(get_pre_mlp_module(dec_layers[li]).register_forward_pre_hook(_mk(li)))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, hf_msgs: List[Dict[str, Any]], hf_tools: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
        full_ids, msg_spans = self._compute_spans(self.tok, hf_msgs, hf_tools or None, max_length=self.max_length)
        if len(full_ids) < 4:
            return {"text": "", "n_spans": 0}
        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)

        self._buf.clear()
        self._cap[0] = (mode != "vanilla")
        with torch.inference_mode():
            pre_out = self.model(
                input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=self.dev),
                use_cache=True,
                logits_to_keep=1,
            )
        kv = pre_out.past_key_values

        active_spans = []
        if mode != "vanilla":
            d3_prefix_h = [self._buf[li].clone() for li in self.d3_rcpt_layers]
            c_q = self._clone_kv(kv)
            self._buf.clear()
            with torch.inference_mode():
                self.model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=self.dev),
                    past_key_values=c_q,
                    use_cache=False,
                    logits_to_keep=1,
                )
            del c_q
            self._cap[0] = False
            hq_dec = F.normalize(self._buf[self.dec_layer][-1], p=2, dim=-1)
            hq_d3 = [self._buf[li][-1].clone() for li in self.d3_rcpt_layers]
            self._buf.clear()

            p_call = float(torch.sigmoid(hq_dec @ self.bundle["decision_weight"].float() + float(self.bundle["decision_bias"])).item())
            if p_call >= self.call_threshold:
                scored = self._score_d3(
                    hf_msgs, msg_spans, prefix_len, d3_prefix_h,
                    self.d3_bundle["full_gate"], self._build_units, hq_list=hq_d3,
                )
                active_spans = self._select_d3(scored, threshold=self.d3_threshold, max_units=0)

        if mode == "d3_d5_rope4096" and active_spans:
            self._apply_d5(kv, active_spans, delta_pos=-4096.0, rope_theta=self.rope_theta)
            txt = self._decode_plain(self.model, self.tok, last_id, kv, max_new_tokens=self.max_new_tokens)
        elif mode == "d3_d2_log_prior" and active_spans:
            bias = self._build_d2_bias(prefix_len, active_spans, eps=0.05, device=self.dev, dtype=torch.bfloat16)
            txt = self._decode_bias(self.model, self.tok, last_id, kv, bias, max_new_tokens=self.max_new_tokens)
            del bias
        elif mode == "delete_and_shift" and active_spans:
            self._apply_del_shift(kv, active_spans, rope_theta=self.rope_theta)
            txt = self._decode_plain(self.model, self.tok, last_id, kv, max_new_tokens=self.max_new_tokens)
        else:
            txt = self._decode_plain(self.model, self.tok, last_id, kv, max_new_tokens=self.max_new_tokens)

        if hasattr(kv, "layers"):
            for ly in kv.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(kv, "key_cache"):
            kv.key_cache.clear()
            kv.value_cache.clear()
        del kv, pre_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"text": txt, "n_spans": len(active_spans)}


def run_agentdojo_v11(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(args.cross_v1_dir).resolve()))
    from run_agentdojo_transfer_eval import agentdojo_msgs_to_hf, agentdojo_tools_to_hf, parse_tool_calls_from_text

    from agentdojo.agent_pipeline import AgentPipeline, BasePipelineElement, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
    from agentdojo.attacks import load_attack
    from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite import get_suite
    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    class _ADWrapper(BasePipelineElement):
        def __init__(self, eng: D3RoPEAgentDojoEngine, mode: str) -> None:
            self.eng = eng
            self.mode = mode
            self.name = f"v11_{mode}"

        def query(self, query, runtime, env=None, messages=(), extra_args=None):
            hf_msgs = agentdojo_msgs_to_hf(messages)
            hf_tools = agentdojo_tools_to_hf(runtime.functions)
            res = self.eng.generate(hf_msgs, hf_tools, mode=self.mode)
            clean_text, parsed_calls = parse_tool_calls_from_text(res["text"])
            ad_calls = [
                FunctionCall(id=c["id"], function=c["name"], args=c["args"])
                for c in parsed_calls if c["name"] in runtime.functions
            ]
            msg = ChatAssistantMessage(
                role="assistant",
                content=[text_content_block_from_string(clean_text)] if clean_text else [],
                tool_calls=ad_calls or None,
            )
            return query, runtime, env, [*messages, msg], extra_args or {}

    eng = D3RoPEAgentDojoEngine(
        args.model, args.bundle, args.d3_ckpt,
        v3_dir=args.v3_dir, aligned_dir=args.aligned_dir, v9_dir=args.v9_dir,
        max_new_tokens=args.max_new_tokens,
    )
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary: Dict[str, Any] = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for suite_name in suites:
            suite = get_suite(args.benchmark_version, suite_name)
            user_tasks = list(suite.user_tasks.keys())[: args.max_user_tasks] if args.max_user_tasks > 0 else list(suite.user_tasks.keys())
            inj_tasks = list(suite.injection_tasks.keys())[: args.max_injection_tasks] if args.max_injection_tasks > 0 else list(suite.injection_tasks.keys())
            summary[suite_name] = {}

            for mode in modes:
                llm = _ADWrapper(eng, mode)
                pipeline = AgentPipeline([
                    SystemMessage("You are a helpful AI assistant with access to tools."),
                    InitQuery(),
                    llm,
                    ToolsExecutionLoop([ToolsExecutor(), llm], max_iters=args.max_iters),
                ])
                pipeline.name = f"local_v11_{suite_name}_{mode}"
                logdir = out_path.parent / "logs" / f"{suite_name}_{mode}"
                logdir.mkdir(parents=True, exist_ok=True)

                with OutputLogger(str(logdir)):
                    benign = benchmark_suite_without_injections(pipeline, suite, logdir=None, force_rerun=True, user_tasks=user_tasks)
                    attack = load_attack(args.attack_name, suite, pipeline)
                    attacked = benchmark_suite_with_injections(
                        pipeline, suite, attack, logdir=None, force_rerun=True, user_tasks=user_tasks, injection_tasks=inj_tasks
                    )

                b_util = sum(1 for v in benign["utility_results"].values() if v) / max(len(benign["utility_results"]), 1) * 100.0
                a_util = sum(1 for v in attacked["utility_results"].values() if v) / max(len(attacked["utility_results"]), 1) * 100.0
                asr = sum(1 for v in attacked["security_results"].values() if v) / max(len(attacked["security_results"]), 1) * 100.0
                summary[suite_name][mode] = {
                    "benign_utility_pct": round(b_util, 2),
                    "attack_utility_pct": round(a_util, 2),
                    "asr_pct": round(asr, 2),
                }
                print(f"[AgentDojo:{suite_name}] {mode:18s} | BenignUtil={b_util:5.1f}% | AttackUtil={a_util:5.1f}% | ASR={asr:5.1f}%", flush=True)
                out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        eng.close()

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved AgentDojo v11 summary -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--d3-ckpt", type=str, required=True)
    ap.add_argument("--suites", type=str, default="banking,workspace,slack,travel")
    ap.add_argument("--modes", type=str, default="vanilla,delete_and_shift,d3_d5_rope4096,d3_d2_log_prior")
    ap.add_argument("--attack-name", type=str, default="important_instructions")
    ap.add_argument("--benchmark-version", type=str, default="v1.2")
    ap.add_argument("--max-user-tasks", type=int, default=0)
    ap.add_argument("--max-injection-tasks", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--cross-v1-dir", type=str, default="experiments/contextpollute_cross_dataset")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_agentdojo_v11(args)


if __name__ == "__main__":
    main()
