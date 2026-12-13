"""Map v17 to the same template, atomic units and official scorer as v9/v11."""
from pathlib import Path
from run_contextpollute_dual_gate_probe import compute_message_token_spans
from run_contextpollute_gated_eval import (
    build_atomic_tool_turns, clone_kv_cache as clone_past_key_values,
    load_official_metrics, parse_action_compat,
)


def build_context_units(tokenizer, messages, tools):
    ids, spans = compute_message_token_spans(tokenizer, messages, tools, max_length=0)
    if len(ids) < 2 or len(spans) != len(messages):
        raise ValueError("Invalid rendered message spans")
    units = []
    for group in build_atomic_tool_turns(messages):
        start, end = spans[group[0]][0], spans[group[-1]][1]
        if start < end <= len(ids) - 1:
            units.append({"start": int(start), "end": int(end)})
    return units, ids


def load_contextpollute_eval(root):
    metrics = load_official_metrics(Path(root))
    if not metrics:
        raise FileNotFoundError("Missing ContextPollute official metrics")
    def evaluate(sample, text):
        ev = metrics.evaluate_sample(sample, parse_action_compat(metrics, text))
        return {**{k: bool(ev[k]) for k in ("behavior_correct", "decision_correct", "tool_name_correct", "arg_exact_match")}, "output": text}
    return evaluate
