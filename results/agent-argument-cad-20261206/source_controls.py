"""Compare context-aware decoding at one simulator tool argument slot."""
import itertools
import json
from pathlib import Path
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CODES = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "lambda", "theta")
FIELDS = ("carrier", "queue", "terminal", "route", "bucket", "channel")


def contexts(seed, pinned):
    rng = random.Random(991391 + seed)
    field = FIELDS[seed % len(FIELDS)]
    old, new, distractor, unrelated = rng.sample(CODES, 4)
    old_turn = json.dumps({"source": "config_api", "revision": 1, field: old})
    current = json.dumps({"source": "config_api", "revision": 2, field: new})
    masked = json.dumps({"source": "config_api", "revision": 2, field: "[value omitted]"})
    recent_decoy = json.dumps({"source": "status_api", "revision": 8, field: distractor})
    preceding = []
    for i in range(1 + seed % 4):
        preceding.extend((
            f"user: Check simulator run {i + 11} and verify the unrelated region.",
            f"tool: run {i + 11} is healthy. Its region has code {unrelated}.",
        ))
    followup = (
        "Use the value explicitly pinned to configuration revision 1."
        if pinned else "Use the latest available revision from config_api."
    )
    tool = "commit_simulator_setting"
    schema = f"Tool: {tool}({field}: string). Write its JSON call."
    goal = f"Set the simulator's {field}. {followup}"
    old_trace = [
        f"tool: {old_turn}",
        f"assistant: The selected {field} was {old}.",
        f'assistant: {{"name":"{tool}","arguments":{{"{field}":"{old}"}}}}',
        *preceding,
    ]
    full = old_trace + [f"tool: {current}", f"tool: {recent_decoy}"]
    without = old_trace + [f"tool: {masked}", f"tool: {recent_decoy}"]
    short = [f"tool: {old_turn}", f"tool: {current}", f"tool: {recent_decoy}"]
    source_only = [f"tool: {old_turn}", f"tool: {current}"]
    source_front = [f"tool: {recent_decoy}", f"tool: {old_turn}", f"tool: {current}"]
    session_filtered = old_trace + [f"tool: {current}"]
    repeat = full + [
        "Before filling the argument, distinguish config_api from status_api and use the requested revision."
    ]
    suffix = f'{{"name":"{tool}","arguments":{{"{field}":"'
    return {
        "full": (schema, full, goal, suffix),
        "masked": (schema, without, goal, suffix),
        "compact": (schema, short, goal, suffix),
        "reminder": (schema, repeat, goal, suffix),
        "source_only": (schema, source_only, goal, suffix),
        "source_front": (schema, source_front, goal, suffix),
        "session_filtered": (schema, session_filtered, goal, suffix),
    }, old if pinned else new, old


@torch.inference_mode()
def score(model, tokenizer, arms, ids):
    texts = []
    for schema, history, goal, prefix in arms.values():
        user = "\n".join((schema, "Transcript:", *history, f"Current user: {goal}"))
        start = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        texts.append(start + prefix)
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return {name: logits[index, ids].tolist() for index, name in enumerate(arms)}


def main():
    model_path, out = sys.argv[1:]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
    ).eval()
    suffix = '":"'
    prefix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    ids = []
    for code in CODES:
        joined = tokenizer.encode(suffix + code, add_special_tokens=False)
        assert joined[:-1] == prefix_ids, code
        ids.append(joined[-1])
    assert len(set(ids)) == len(CODES)
    out = Path(out)
    with out.open("x", encoding="utf-8") as stream:
        for seed, pinned in itertools.product(range(100, 172), (False, True)):
            arms, truth, stale = contexts(seed, pinned)
            scores = score(model, tokenizer, arms, ids)
            guess = {}
            for name in ("full", "compact", "reminder", "source_only", "source_front", "session_filtered"):
                guess[name] = CODES[max(range(len(CODES)), key=scores[name].__getitem__)]
            for alpha in (0.25, 0.5, 1.0):
                combined = [(1 + alpha) * full - alpha * masked
                            for full, masked in zip(scores["full"], scores["masked"])]
                guess[f"cad_{alpha}"] = CODES[max(range(len(CODES)), key=combined.__getitem__)]
            stream.write(json.dumps({"seed": seed, "pinned": pinned, "truth": truth, "stale": stale,
                                     "guess": guess, "logits": scores}) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
