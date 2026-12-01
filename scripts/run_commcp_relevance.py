#!/usr/bin/env python3
"""Score a frozen semantic relevance fixture with the authors' two-stage prompts."""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from collections import defaultdict
import re
import sys
import types


def fixture(path):
    rows = []
    with path.open() as stream:
        for group in csv.DictReader(stream, delimiter="\t"):
            for label in "ABCD":
                rows.append(dict(id=f"{len(rows):03d}", group=group["group"], split=group["split"],
                                 goal=group["target"], observed=group[label], gold=label))
    return rows


def author_retriever(root):
    # Only the prompt and filtering functions are used. The native Meta
    # inference driver is replaced by HF in this component experiment.
    llama = types.ModuleType("llama")
    llama.Dialog = list
    llama.Llama = object
    sys.modules.setdefault("llama", llama)
    sys.path.insert(0, str(root.resolve()))
    path = root / "retrieve/llama3_retrieve.py"
    spec = importlib.util.spec_from_file_location("commcp_author_retriever", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Retriever.__new__(module.Retriever)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_all(tokenizer, dialogs):
    return tokenizer.apply_chat_template(dialogs, tokenize=True, add_generation_prompt=True,
                                         padding=True, return_dict=True, return_tensors="pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--analysis-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    args = p.parse_args()
    rows = fixture(args.fixture)
    rows = rows[args.shard::args.shards]
    assert rows and args.shard in range(args.shards)
    args.out.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(args.model), local_files_only=True, dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()
    retriever = author_retriever(args.source)
    config = dict(model=args.model.name, seed=args.seed, shard=args.shard, shards=args.shards,
                  batch=args.batch, temperature=args.temperature, analysis_tokens=args.analysis_tokens,
                  fixture_sha256=digest(args.fixture), runner_sha256=digest(Path(__file__)),
                  source_sha256=digest(args.source/"retrieve/llama3_retrieve.py"),
                  model_config_sha256={x.name: digest(x) for x in sorted(args.model.glob("*.json"))},
                  torch=torch.__version__, transformers=transformers.__version__)
    (args.out/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    # Define the same leading variants of each letter for a forced-label
    # supplementary score; the author-like path uses only the emitted token.
    letter_ids = {x: set() for x in "ABCD"}
    for letter in letter_ids:
        for prefix in ("", " ", "\n"):
            toks = tokenizer.encode(prefix+letter, add_special_tokens=False)
            if len(toks) == 1 and tokenizer.decode(toks).strip() == letter:
                letter_ids[letter].add(toks[0])
        assert letter_ids[letter]
    eos = list(model.generation_config.eos_token_id) if isinstance(model.generation_config.eos_token_id, list) else model.generation_config.eos_token_id
    with (args.out/"scores.jsonl").open("x") as output, torch.inference_mode():
        for n in range(0, len(rows), args.batch):
            batch = rows[n:n+args.batch]
            pairs = [(row["goal"], row["observed"]) for row in batch]
            torch.manual_seed(args.seed + args.shard*100_000 + n)
            dialogs = retriever.generate_dialogs_for_analysis_detail(pairs, "at my current location")
            enc = encode_all(tokenizer, dialogs).to("cuda")
            continuation = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0,
                                          max_new_tokens=args.analysis_tokens, eos_token_id=eos,
                                          pad_token_id=tokenizer.pad_token_id)
            analysis = tokenizer.batch_decode(continuation[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            dialogs = retriever.generate_dialogs_for_option_detail(pairs, "at my current location", analysis)
            enc = encode_all(tokenizer, dialogs).to("cuda")
            pred = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0,
                                  max_new_tokens=4, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                                  return_dict_in_generate=True, output_logits=True)
            ids = pred.sequences[:, enc.input_ids.shape[1]:]
            logp = pred.logits[0].float().log_softmax(-1)
            emitted = logp.gather(-1, ids[:, :1]).flatten().tolist()
            full_label_probs = {k: logp[:, sorted(v)].logsumexp(-1).tolist() for k, v in letter_ids.items()}
            answers = tokenizer.batch_decode(ids, skip_special_tokens=True)
            for i, (row, answer, thought) in enumerate(zip(batch, answers, analysis)):
                option = answer.strip()
                first_is_option = tokenizer.decode([ids[i,0].item()]).strip() == option
                option = option if option in set("ABCD") and first_is_option else None
                d = dict(**row, option=option, emitted_logp=emitted[i], label_logp={k: v[i] for k,v in full_label_probs.items()},
                         analysis=thought, answer_raw=answer)
                output.write(json.dumps(d, ensure_ascii=False, allow_nan=False)+"\n")
            output.flush()
            print(f"{min(n+args.batch,len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
