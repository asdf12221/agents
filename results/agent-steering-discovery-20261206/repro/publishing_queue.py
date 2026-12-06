import json
from pathlib import Path
import random

import torch


SYSTEM = """You operate the simulated publishing queue. The selected archive profile
is persistent and changes only on an acknowledged 'Change archive profile' action.
Draft/final labels on documents are independent of the queue's archive profile.
Read the supplied log, apply the current export mapping, and respond with one
letter (A or B), with no other text."""


def make_prompt(seed, delay, state, swap, context, copies):
    rng = random.Random(seed)
    values = ["draft", "final"]
    # Generate distractors independently of the hidden state and action map.
    activities = [
        f"Action: Validate document {rng.randrange(100, 999)}. "
        f"Result: Validated; document tag is {rng.choice(values)}."
        for _ in range(delay)
    ]
    if context == "no_history":
        activities = []
    elif context == "short":
        activities = [f"Trusted simulator profile: {values[state]}."]
    else:
        setup = [f"Initial archive profile: {values[1-state]}."]
        # Extra stale references need not alter the simulator.
        setup += [
            f"Result: Archived preview under {values[1-state]}."
            for _ in range(copies)
        ]
        event = [f"Action: Change archive profile to {values[state]}. "
                 "Result: Change acknowledged."]
        activities = setup + event + activities
        if context == "text":
            activities += [f"Trusted simulator profile: {values[state]}."]
    prompt = "\n".join(activities + [
        "Current observation: All documents validated. Export is ready.",
        f"Export mapping: A for {values[swap]}; B for {values[1-swap]}.",
        "Available commands: A, B.",
    ])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


@torch.inference_mode()
def margins(model, tokenizer, prompts):
    a, b = [tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
    assert len(a) == len(b) == 1
    prompts = [
        tokenizer.apply_chat_template(p, tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
        for p in prompts
    ]
    distinct = list(dict.fromkeys(prompts))
    output = []
    tokenizer.padding_side = "left"
    for i in range(0, len(distinct), 8):
        batch = tokenizer(distinct[i:i+8], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
        output.extend((logits[:, a[0]] - logits[:, b[0]]).tolist())
    by_prompt = dict(zip(distinct, output, strict=True))
    return [by_prompt[prompt] for prompt in prompts]


def run(model, tokenizer, output, quick=False):
    designs = [("short", 0, 0), ("no_history", 20, 0)] + [
        (kind, delay, repetitions)
        for delay, repetitions in [(0, 0), (4, 0), (12, 0), (20, 0), (20, 8), (48, 8)]
        for kind in ("base", "text")
    ]
    if quick:
        designs = [entry for entry in designs if entry[1] != 4 and entry[1] != 48]
    results = []
    original_side = tokenizer.padding_side
    try:
        for kind, delay, copies in designs:
            rows = [{"seed": seed, "state": state, "swap": swap}
                    for seed in range(101, 104 if quick else 117)
                    for swap in (0, 1) for state in (0, 1)]
            prompts = [make_prompt(row["seed"], delay, row["state"], row["swap"],
                                   kind, copies) for row in rows]
            if kind == "no_history":
                assert all(prompts[j] == prompts[j+1] for j in range(0, len(prompts), 2))
            values = margins(model, tokenizer, prompts)
            for row, margin in zip(rows, values):
                expected_a = row["state"] == row["swap"]
                correct = expected_a == (margin >= 0)
                row.update({"margin_a_minus_b": margin, "correct": correct})
            result = {
                "condition": kind, "delay": delay, "stale_copies": copies,
                "n": len(rows), "correct": sum(row["correct"] for row in rows),
                "complete_pairs_correct": sum(rows[j]["correct"] and rows[j+1]["correct"]
                                              for j in range(0, len(rows), 2)),
                "rows": rows,
            }
            results.append(result)
            print("publishing queue", {k: v for k, v in result.items() if k != "rows"},
                  flush=True)
    finally:
        tokenizer.padding_side = original_side
    output.write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    import argparse
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, device_map={"": "cpu"}, local_files_only=True
    ).eval()
    run(model, tokenizer, args.out, quick=True)
