"""BFCL single-token gate audit; does not execute any tool."""
import json
import random

import torch

from bfcl_pilot import SYSTEM
from cross_rule import LAYERS, margins


def sample_prompts(tokenizer, dataset):
    rng = random.Random(731)
    prompts = {"train": [], "dev": [], "test": []}
    for label, kind in enumerate(("irrelevance", "multiple")):
        rows = [json.loads(line) for line in
                (dataset/f"BFCL_v4_{kind}.json").read_text().splitlines()]
        sample = rng.sample(rows, 104)
        blocks = zip(("train", "dev", "test"), (sample[:36], sample[36:64], sample[64:]))
        for split, source in blocks:
            for row in source:
                tools = [{"type": "function", "function": item}
                         for item in row["function"]]
                messages = [{"role":"system", "content":SYSTEM}]+row["question"][0]
                prompt = tokenizer.apply_chat_template(
                    messages, tools=tools, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompts[split].append((row["id"], label, prompt))
    return prompts


def blocks(rows, tok, device):
    for start in range(0, len(rows), 8):
        batch = tok([x[2] for x in rows[start:start+8]], padding=True,
                    return_tensors="pt", add_special_tokens=False).to(device)
        yield start, batch


@torch.inference_mode()
def train(model, tok, rows):
    activations = {l: [] for l in LAYERS}
    handles = []
    for layer in LAYERS:
        def collect(_module, _args, out, index=layer):
            activations[index].append(out[:, -1].detach().float().cpu())
        handles.append(model.model.layers[layer].register_forward_hook(collect))
    try:
        for _, batch in blocks(rows, tok, model.device):
            margins(model, batch)
    finally:
        for h in handles:
            h.remove()
    call = torch.tensor([bool(row[1]) for row in rows])
    directions = {}
    for layer, attrs in activations.items():
        vals = torch.cat(attrs)
        directions[layer] = (vals[call].mean(0)-vals[~call].mean(0)).to(model.device)
    return directions


def auc(scores, truth):
    pos = [s for s, y in zip(scores, truth, strict=True) if y]
    neg = [s for s, y in zip(scores, truth, strict=True) if not y]
    return sum((p > n)+0.5*(p == n) for p in pos for n in neg)/(len(pos)*len(neg))


@torch.inference_mode()
def scores(model, tok, rows, token, edit=None):
    values = []
    for _, batch in blocks(rows, tok, model.device):
        logits = margins(model, batch, edit)
        call = logits[:, token].clone()
        logits[:, token] = -torch.inf
        values.extend((call-logits.amax(-1)).tolist())
    return values


def frontier(scores, labels):
    thresholds = [min(scores)-1] + sorted(set(scores)) + [max(scores)+1]
    return [{"threshold": t,
             "false_calls": sum(s >= t for s, label in zip(scores, labels) if not label),
             "missed_calls": sum(s < t for s, label in zip(scores, labels) if label)}
            for t in thresholds]


def run(model, tok, dataset, output):
    original_side = tok.padding_side
    tok.padding_side = "left"
    try:
        token, = tok.encode("<tool_call>", add_special_tokens=False)
        splits = sample_prompts(tok, dataset)
        directions = train(model, tok, splits["train"])
        dev_truth = [r[1] for r in splits["dev"]]
        dev = {}
        config = [(None, 0)] + [(layer, alpha) for layer in LAYERS for alpha in (0.5, 1, 2)]
        for layer, alpha in config:
            edit = None if layer is None else (layer, alpha*directions[layer])
            dev[(layer, alpha)] = auc(scores(model, tok, splits["dev"], token, edit), dev_truth)
        selected = max(config[1:], key=dev.__getitem__)
        data = {"token_id": token, "validation": [
            {"layer": layer, "alpha": alpha, "auc": val} for (layer, alpha), val in dev.items()
        ]}
        rows = splits["test"]
        truth = [row[1] for row in rows]
        for method, (layer, alpha) in (("logit_bias", config[0]), ("activation", selected)):
            edit = None if layer is None else (layer, alpha*directions[layer])
            values = scores(model, tok, rows, token, edit)
            data[method] = {
                "layer": layer, "alpha": alpha, "auc": auc(values, truth),
                "frontier": frontier(values, truth),
                "scores": [{"id": row[0], "label": row[1], "score": score}
                           for row, score in zip(rows, values, strict=True)],
            }
        print("bfcl gate", {method:data[method]["auc"]
                           for method in ("logit_bias", "activation")}, flush=True)
        output.write_text(json.dumps(data, indent=2))
    finally:
        tok.padding_side = original_side
