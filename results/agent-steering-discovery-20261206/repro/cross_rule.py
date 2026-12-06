"""Test whether state edits transfer across a reversed action mapping."""
import json

import torch

from publishing_queue import make_prompt


LAYERS = (8, 16, 24)


def make_batch(tokenizer, prompts, device):
    tokenizer.padding_side = "left"
    prompts = [tokenizer.apply_chat_template(
        p, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) for p in prompts]
    return tokenizer(prompts, return_tensors="pt", padding=True,
                     add_special_tokens=False).to(device)


@torch.inference_mode()
def make_directions(model, tokenizer):
    features = {}
    handles = []
    for layer in LAYERS:
        def capture(_module, _args, output, index=layer):
            features[index] = output[:, -1].float().detach()
        handles.append(model.model.layers[layer].register_forward_hook(capture))
    try:
        # Fit on four short reference contexts, with two states and two maps.
        train = [make_prompt(17, 0, state, swap, "short", 0)
                 for swap in (0, 1) for state in (0, 1)]
        model(**make_batch(tokenizer, train, model.device), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    directions = {}
    random = torch.Generator().manual_seed(479)
    for layer, hidden in features.items():
        forward_only = hidden[1]-hidden[0]
        reverse = hidden[3]-hidden[2]
        balanced = (forward_only+reverse)/2
        control = torch.randn(forward_only.shape, generator=random).to(model.device)
        control *= forward_only.norm()/control.norm()
        directions[layer] = {
            "trained_forward": forward_only,
            "balanced": balanced,
            "random": control,
        }
    return directions


@torch.inference_mode()
def margins(model, inputs, edit=None):
    hook = None
    if edit is not None:
        layer, delta = edit
        def add_to_last_token(_module, _args, output):
            edited = output.clone()
            edited[:, -1] += delta.to(dtype=output.dtype)
            return edited
        hook = model.model.layers[layer].register_forward_hook(add_to_last_token)
    try:
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
    finally:
        if hook is not None:
            hook.remove()


def run(model, tokenizer, destination):
    original_side = tokenizer.padding_side
    directions = make_directions(model, tokenizer)
    token_a, token_b = [tokenizer.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
    # The test traces contain later, irrelevant document events missing in donors.
    rows = [(seed, swap, state) for seed in range(201, 205)
            for swap in (0, 1) for state in (0, 1)]
    try:
        with destination.open("x", encoding="utf-8") as output:
            for start in range(0, len(rows), 8):
                group = rows[start:start+8]
                prompts = [make_prompt(seed, 20, state, swap, "base", 8)
                           for seed, swap, state in group]
                alternative = [make_prompt(seed, 20, 1-state, swap, "base", 8)
                               for seed, swap, state in group]
                base = make_batch(tokenizer, prompts, model.device)
                alternate = make_batch(tokenizer, alternative, model.device)
                original = margins(model, base)
                baseline = original[:, token_a] - original[:, token_b]
                physical = margins(model, alternate)
                physical = physical[:, token_a] - physical[:, token_b]
                # The edit aims at the hypothetical opposite state. It sees no map.
                signs = torch.tensor([1-2*state for _, _, state in group],
                                     device=model.device)[:, None]
                for layer in LAYERS:
                    for name, direction in directions[layer].items():
                        for alpha in (0.5, 1.0, 2.0):
                            edited = margins(model, base, (layer, signs*alpha*direction[None,:]))
                            contrasts = (edited[:, token_a]-edited[:, token_b]).tolist()
                            for (seed, swap, state), before, after, target in zip(
                                    group, baseline.tolist(), contrasts, physical.tolist(), strict=True):
                                output.write(json.dumps({
                                    "seed": seed, "map": swap, "state": state, "layer": layer,
                                    "edit": name, "alpha": alpha, "baseline": before,
                                    "edited": after, "true_counterfactual": target,
                                })+"\n")
                output.flush()
    finally:
        tokenizer.padding_side = original_side
