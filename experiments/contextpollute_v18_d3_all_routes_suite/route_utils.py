"""Shared semantics for counterfactual replay and user-only likelihood."""
import json
import os
import torch
from v17_common import clone_kv_to_device, free_kv
from run_r1_lazy_reverse_check import replay_prefix_and_continue


def resume_records(path, enabled, samples, views, arms):
    records = []
    if enabled and path.exists():
        records = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]
    expected = [(r["id"], v, r["provenance"]["seed_id"]) for r in samples for v in views]
    seen = [(r["sample_id"], r["view"], r["seed_id"]) for r in records]
    if seen != expected[:len(seen)] or any(set(r["arms"]) != set(arms) for r in records):
        raise ValueError(f"Incompatible or incomplete records in {path}")
    return records, {(i, v) for i, v, _ in seen}


def replay_if_named(model, tok, last_id, base, probe, clone, fallback, limit):
    # Never append after EOS or teacher-force an arbitrary non-tool text fragment.
    free_kv(probe["kv_cache"])
    if probe["finished"] or not probe["tool_name"]:
        return fallback
    copy = clone_kv_to_device(base, next(model.parameters()).device, clone)
    try:
        return replay_prefix_and_continue(model, tok, last_id, copy, probe["gen_ids"], max_new_tokens=limit)
    finally:
        free_kv(copy)


def user_positions(tokenizer, messages, tools, prefix):
    """Score only the current user content, excluding the header and generation suffix."""
    from run_contextpollute_dual_gate_probe import render_chat
    from v17_common import get_current_user_text
    text = render_chat(tokenizer, messages, tools, add_generation_prompt=True)
    query = get_current_user_text(messages)
    if not query.strip():
        raise ValueError("No user text for R9")
    header = "<|im_start|>user\n"
    pos = text.rfind(header)
    start = text.find(query, pos+len(header)) if pos >= 0 else text.rfind(query)
    if start < 0:
        raise ValueError("Could not locate current user in the rendered chat")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"][:-1] != prefix:
        raise ValueError("R9 tokenizer mismatch")
    idx = [j for j,(a,b) in enumerate(encoded["offset_mapping"])
           if 0 < j < len(prefix) and b > start and a < start+len(query)]
    if not idx:
        raise ValueError("User span has no tokens")
    return idx


@torch.no_grad()
def user_nll(model, tokenizer, messages, tools, prefix, hidden):
    idx = user_positions(tokenizer, messages, tools, prefix)
    loss = 0.0
    for i in range(0, len(idx), 32):
        block = idx[i:i+32]
        h = hidden[0, [j-1 for j in block]]
        logits = model.lm_head(h).float()
        labels = torch.tensor([prefix[j] for j in block], device=logits.device)
        loss += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
    return loss/len(idx), [prefix[j] for j in idx]


def age_and_recall(cache, spans, recalled, mild_delta, theta):
    """Apply both rotations in fp32 before the final cast to avoid a bf16 roundtrip."""
    from v17_common import get_k_tensor, iter_kv_layers, get_inv_freq, rotate_half
    layers, mode = iter_kv_layers(cache)
    for layer in range(int(layers*.15),layers):
        key = get_k_tensor(cache, layer, mode)
        angles = get_inv_freq(key.size(-1), theta).to(key.device) * mild_delta
        c, s = angles.cos().repeat(2), angles.sin().repeat(2)
        for i,(a,b) in enumerate(spans):
            segment = key[:,:,a:b,:]
            original = segment.float()
            aged = original*c + rotate_half(original)*s
            if i in recalled:
                restored = aged*c - rotate_half(aged)*s
                # Do not commit round-off to protected entries.
                aged = torch.where(restored.to(key.dtype) == segment, restored, original)
            segment.copy_(aged.to(key.dtype))


def load_options():
    # CPU is for isolated integration tests only, never for production merging.
    if os.getenv("V18_CPU_PILOT") == "1":
        return dict(device_map={"": "cpu"}, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa")
    return dict(device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa")
