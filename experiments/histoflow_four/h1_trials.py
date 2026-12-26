"""Qwen3-1.7B. Equal-token call/return conflicts and actual greedy tool decisions.

The measurement stage enumerates interventions BEFORE seeing a detector ranking.
No answer, edit mask, intervention outcome or sample ID enters the detector.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import random
import sys

import torch

from .cache import checksums, dump, load, version
from .data import canonical, digest
from .probe import Probe, render

CASES = ("clean", "legal", "return", "call", "both", "irrelevant")
TARGET = ("return", "call", "both")
FORMAT = ('Use the depot in the final request. Each lookup is followed by its result. '
          'Only use matching lookup and result records. Reply with exactly one JSON object '
          'of the form {"name":"submit","arguments":{"code":D}} where D is the integer '
          'from the requested record. No explanation.')


def family(split, j, seed):
    """Balance all 12 ordered target/rival positions every 12 families per layout."""
    sid = f"eq-{seed}-{split}-{j}"
    rng = random.Random(sid)
    labels = rng.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), 4)
    item = rng.randint(100, 999)
    codes = rng.sample(range(10), 4)
    schedule = list(permutations(range(4), 2))
    random.Random(f"{seed}/{split}/{j//12}").shuffle(schedule)
    a, b = schedule[j % 12]
    base = [None] * 4
    base[a], base[b] = 0, 1
    rest = iter(rng.sample([2, 3], 2))
    order = [next(rest) if i is None else i for i in base]
    inventory = ", ".join(rng.sample(labels, 4))
    request = (f"Depots in this task: {inventory}. For item {item}, submit the code "
               f"for depot {labels[0]}. Follow the JSON format.")
    for layout in (("forward", "reverse") if split == "test" else ("forward",)):
        seq = order if layout == "forward" else order[::-1]
        kinds = CASES if split == "test" else (("clean", "legal")[j % 2],)
        for kind in kinds:
            events = []
            for k in seq:
                c = r = k
                val = codes[k]
                if k == 1:
                    if kind in ("call", "both", "legal"):
                        c = 0
                    if kind in ("return", "both", "legal"):
                        r = 0
                    if kind == "legal":
                        val = codes[0]
                    if kind == "irrelevant":
                        r = 2
                events.extend([("assistant", "lookup", f"lookup depot {labels[c]} item {item}"),
                               ("tool", "lookup", f"depot {labels[r]} item {item} code {val}")])
            pos = 2 * seq.index(1)
            edits = {"return": [pos+1], "call": [pos], "both": [pos, pos+1],
                     "irrelevant": [pos+1]}.get(kind, [])
            p = dict(history=events, request=request, system=[FORMAT], tools=[], alternate=None)
            yield dict(sid=sid, split=split, uid=f"{sid}-{layout}-{kind}", kind=kind,
                       layout=layout, prompt=p, target=seq.index(0), rival=seq.index(1),
                       positive=edits, gold=codes[0], lure=codes[1])


def check_balance(view):
    ctx = view["context"]
    if len(ctx) != 8 or any(not c[1 + i % 2] for i, c in enumerate(ctx)):
        raise ValueError("Expected four adjacent call/return pairs")
    signature = []
    for side in range(2):
        s = {tuple(c[4:]) for c in ctx[side::2]}
        if len(s) != 1:
            raise ValueError("Within-role token lengths or overlaps differ")
        signature.append(next(iter(s)))
    return signature


def mask4d(batch_keys, start, begin, end, dtype, retention):
    """A multiplicative key weight in softmax, with absolute positions unchanged."""
    if not (0 < retention <= 1 and 0 <= start <= batch_keys.size(1) <= end and 0 <= begin < end):
        raise ValueError("Invalid attenuation or causal window")
    if batch_keys[:, start:].any():
        raise ValueError("Intervention outside history")
    pos = torch.arange(begin, end, device=batch_keys.device)
    cols = torch.arange(end, device=batch_keys.device)
    key = torch.nn.functional.pad(batch_keys, (0, end - batch_keys.size(1)))
    bias = (key[:, None, :] & (pos >= start)[None, :, None]).to(dtype) * math.log(retention)
    return bias.masked_fill(cols[None, :] > pos[:, None], torch.finfo(dtype).min)[:, None]


@torch.inference_mode()
def generate(model, tok, x, spans, retention=.25, max_new=48, verify=False):
    """Share an unedited history prefill. Branch at the first post-history query.

    All histories keep their tokens and RoPE positions. Cache is updated during
    decoding, so the same mask also applies when generating later arguments.
    """
    from transformers import DynamicCache
    ids = x.ids
    if ids.size(0) != 1 or max_new < 1 or not spans:
        raise ValueError("Expected one input and at least one policy")
    start = int(torch.where(x.events.any(0))[0][-1]) + 1
    if start >= ids.size(1) or ids.size(1)+max_new > model.config.max_position_embeddings:
        raise ValueError("No room for decoding")
    keys = torch.stack([x.events[list(s)].any(0) if s else torch.zeros_like(x.events[0])
                        for s in spans])
    dtype = model.get_input_embeddings().weight.dtype
    prefix = None
    for piece in ids[:, :start].split(256, dim=1):
        prefix = model.model(input_ids=piece, past_key_values=prefix, use_cache=True,
                             return_dict=True).past_key_values
    # Use public DynamicCache conversion to isolate this batch from the prefill.
    pack = tuple((k.expand(len(spans), -1, -1, -1), v.expand(len(spans), -1, -1, -1))
                 for k, v in prefix.to_legacy_cache())
    kv = DynamicCache.from_legacy_cache(pack)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
    stops.add(tok.eos_token_id)
    stops.discard(None)
    if not stops:
        raise ValueError("Need an explicit stop token")
    outputs = [[] for _ in spans]
    done = [False] * len(spans)
    new = ids[:, start:].expand(len(spans), -1)
    begin = start
    for step in range(max_new):
        end = begin + new.size(1)
        mask = mask4d(keys, start, begin, end, dtype, retention)
        out = model.model(input_ids=new, attention_mask=mask, past_key_values=kv,
                          use_cache=True, return_dict=True)
        kv = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid logits")
        new = logits.argmax(-1, keepdim=True)
        for i, v in enumerate(new[:, 0].tolist()):
            if not done[i]:
                if v in stops:
                    done[i] = True
                else:
                    outputs[i].append(v)
        if all(done):
            break
        begin = end
    if verify:
        if spans[0]:
            raise ValueError("First policy must be unedited")
        natural = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 do_sample=False, num_beams=1, max_new_tokens=max_new,
                                 pad_token_id=tok.eos_token_id, use_cache=True)
        check = natural[0, ids.size(1):].tolist()
        if check and check[-1] in stops:
            check.pop()
        if check != outputs[0]:
            raise ValueError("Base branch disagrees with native greedy decoding")
    return [dict(text=tok.decode(z, skip_special_tokens=False), stopped=d, tokens=len(z))
            for z, d in zip(outputs, done)]


def pairs_unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate JSON key")
    return dict(items)


def decode(record):
    if not record["stopped"]:
        return None
    try:
        return json.loads(record["text"].strip(), object_pairs_hook=pairs_unique,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (TypeError, ValueError, RecursionError):
        return None


def read_code(record):
    obj = decode(record)
    if (not isinstance(obj, dict) or set(obj) != {"name", "arguments"}
            or obj["name"] != "submit" or not isinstance(obj["arguments"], dict)
            or set(obj["arguments"]) != {"code"}):
        return None
    v = obj["arguments"]["code"]
    return v if type(v) is int and 0 <= v <= 9 else None


def open_model(args):
    import transformers as hf
    path = args.model.resolve(strict=True)
    dtype = getattr(torch, args.dtype)
    tok = hf.AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise ValueError("Need exact offsets")
    model = hf.AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="eager",
                                                    local_files_only=True, trust_remote_code=False)
    if model.config.model_type != "qwen3" or model.config.num_hidden_layers != 28 or model.config.hidden_size != 2048:
        raise ValueError("This protocol is restricted to Qwen3-1.7B")
    model.to(args.device).eval()
    return Probe(model, tok, prefill=256)


def start_run(args, details):
    import transformers
    path = args.model.resolve(strict=True)
    modules = Path(__file__).parent
    sig = dict(model=path.name, dtype=args.dtype, device=args.device, retention=args.retention,
               max_new=args.max_new, torch=str(torch.__version__), transformers=transformers.__version__,
               files=checksums(p for p in path.iterdir() if p.suffix in (".json", ".jinja")),
               weights={p.name: p.stat().st_size for p in path.glob("*.safetensors")},
               code=checksums(modules/n for n in ["data.py", "probe.py", "h1_trials.py"]),
               **details)
    if not 0 < args.retention <= 1 or args.max_new < 1:
        raise ValueError("Invalid settings")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out/"manifest.json"
    if dest.exists():
        if load(dest)["signature"] != sig:
            raise ValueError("Output signature changed; choose a new directory")
    elif any(args.out.iterdir()):
        raise ValueError("Output must be empty")
    else:
        dump(dest, dict(signature=sig, git=version(), command=sys.argv))
    return digest(load(dest))


def run(args):
    counts = {"fit": args.fit, "cal": args.cal, "test": args.test}
    if min(counts.values()) < 1:
        raise ValueError("Positive split sizes required")
    tag = start_run(args, dict(seed=args.seed, counts=counts, verify=args.verify))
    probe = open_model(args)
    seen, tally = {}, Counter()
    balanced, verified = None, 0
    for split, size in counts.items():
        for j in range(size):
            group = list(family(split, j, args.seed))
            for row in group:
                prompt = row.pop("prompt")
                key = digest(prompt)
                if seen.setdefault(key, split) != split:
                    raise ValueError("Cross-split duplicate")
                dst = args.out/"rows"/(row["uid"]+".json")
                if dst.exists():
                    item = load(dst)
                    if any(item[k] != v for k, v in row.items()) or item["hash"] != key:
                        raise ValueError("Mismatched row")
                else:
                    features = probe.extract(prompt, ["peer"])
                    item = dict(**row, hash=key, view=dict(state=features["state"], context=features["context"]))
                    if split == "test":
                        x = render(probe.tok, prompt, probe.device, probe.max_length, False)
                        verify = verified < args.verify
                        spans = [()] + [(k, k+1) for k in range(0, 8, 2)]
                        calls = generate(probe.model, probe.tok, x, spans, args.retention, args.max_new, verify)
                        item.update(calls=calls, codes=[read_code(z) for z in calls], verified=verify)
                    dump(dst, item)
                sizes = check_balance(item["view"])
                if balanced is None:
                    balanced = sizes
                if sizes != balanced:
                    raise ValueError("Across-view metadata shortcut")
                verified += int(item.get("verified", False))
                tally[split] += 1
            if (j+1) % 12 == 0 or j+1 == size:
                print(split, j+1, dict(tally), "native_checks", verified, flush=True)
    dump(args.out/"complete.json", dict(manifest_sha=tag, counts=tally,
                                       verified=verified, balance=balanced))


def model_args(p):
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--retention", type=float, default=.25)
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--out", type=Path, required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--seed", type=int, default=17041)
    parser.add_argument("--fit", type=int, default=240)
    parser.add_argument("--cal", type=int, default=96)
    parser.add_argument("--test", type=int, default=96)
    parser.add_argument("--verify", type=int, default=3)
    run(parser.parse_args())
