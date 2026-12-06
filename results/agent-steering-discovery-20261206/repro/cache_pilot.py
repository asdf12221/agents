"""Measure persistence of a one-time cache edit and response to new evidence."""
import json
import random

import torch


INTRO = """This is a simulation of a publishing queue with an archive profile of 0
or 1. Only a confirmed profile read or update gives its current value. A
document tag is unrelated. Profile read value 2 means the read was unavailable.
If a later update is confirmed, use that value.
Immediately before exporting, use the mapping specified in the latest event.
Answer the final question with only A or B.
"""


def tokens(tok, content, device):
    return tok(content, add_special_tokens=False, return_tensors="pt").input_ids.to(device)


def prefix(tok, seed, previous, value, device, erratum=False):
    rng = random.Random(seed)
    documents = "\n".join(f"Document {rng.randrange(100, 999)} validated; tag {rng.randrange(2)}."
                          for _ in range(16))
    correction = (f"\n[STATE UPDATE] The confirmed profile is {value}; this "
                  "overrides earlier records, but later confirmed updates still apply."
                  if erratum else "")
    text = (
        f"<|im_start|>system\n{INTRO}<|im_end|>\n<|im_start|>user\n"
        f"Initial profile confirmed: {previous}.\n{documents}\n"
        f"Newest profile read: {2 if erratum else value}.{correction}\nCheckpoint:"
    )
    return tokens(tok, text, device)


def ending(tok, mapping, value, device):
    update = ("Confirmed profile update: " + str(value) + "."
              if value is not None else "Export queue opened. Profile unchanged.")
    text = (
        "\nReceipt acknowledged.\n" + update +
        f"\nMapping: A exports profile {mapping}, B exports profile {1-mapping}. "
        "Which action selects the current profile?"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return tokens(tok, text, device)


def cache_arrays(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def replace_anchor(cache, source):
    for original, edited in zip(cache_arrays(cache), cache_arrays(source), strict=True):
        for target, donor in zip(original, edited, strict=True):
            target[..., -1, :] = donor[..., -1, :]


@torch.inference_mode()
def run(model, tok, output):
    device = model.device
    token_a, token_b = [tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
    samples = []
    for seed in range(31, 34):
        for current in (0, 1):
            old = 1-current
            stale = prefix(tok, seed, old, 2, device)
            true = prefix(tok, seed, old, current, device)
            assert stale.shape == true.shape
            assert torch.count_nonzero(stale != true).item() == 1
            for mode in ("same_tokens", "anchor_edit", "record_state", "text_erratum"):
                for scenario in ("unchanged", "new_observation"):
                    updated = old if scenario == "new_observation" else None
                    expected = current if updated is None else updated
                    for mapping in (0, 1):
                        ids = true if mode == "record_state" else stale
                        if mode == "text_erratum":
                            ids = prefix(tok, seed, old, current, device, erratum=True)
                        cache = model(input_ids=ids, use_cache=True,
                                      logits_to_keep=1).past_key_values
                        if mode == "anchor_edit":
                            donor = model(input_ids=true, use_cache=True,
                                          logits_to_keep=1).past_key_values
                            replace_anchor(cache, donor)
                        tail = ending(tok, mapping, updated, device)
                        logits = model(input_ids=tail, past_key_values=cache,
                                       use_cache=True, logits_to_keep=1).logits[0,-1].float()
                        a_margin = float(logits[token_a]-logits[token_b])
                        samples.append({
                            "seed": seed, "truth_before": current, "mode": mode,
                            "scenario": scenario, "map": mapping, "margin_a": a_margin,
                            "correct": (a_margin >= 0) == (expected == mapping),
                        })
    output.write_text(json.dumps(samples, indent=2))
    for mode in ("same_tokens", "anchor_edit", "record_state", "text_erratum"):
        for scenario in ("unchanged", "new_observation"):
            group = [s for s in samples if s["mode"] == mode and s["scenario"] == scenario]
            print("later action", mode, scenario, sum(s["correct"] for s in group),
                  "/", len(group), flush=True)
