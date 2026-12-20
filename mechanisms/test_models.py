"""CPU wiring tests. Scripted tokens must never be reported as observations."""

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
from run_mechanisms import evaluate, hashes
from pollution_run import Context, groups
from mechanisms.design import grid, donor_keys
from mechanisms.keys import key, recipient
from mechanisms.measure import Trial, donor_bank
from mechanisms.stats import compare, report, write, effects


def main(tokenizer):
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    torch.manual_seed(9021)
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        for arch, config, model in [
            ("qwen3", Qwen3Config, Qwen3ForCausalLM),
            ("llama", LlamaConfig, LlamaForCausalLM),
        ]:
            cfg = config(
                vocab_size=len(tok),
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=5,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=8192,
            )
            cfg._attn_implementation = "eager"
            net = model(cfg).eval()
            args = SimpleNamespace(
                part="track",
                style="plain",
                seed=957201,
                gap=6,
                stage="smoke",
                limit=64,
                chunk=512,
                n=1,
                doses=[0.02],
                audit=False,
            )
            ctx = Context(net, tok, args)
            rows = grid(tok, args, 0)
            # Syntactically complete calls on a scripted path. Preserve all hidden computations.
            seqs = {}
            for row in rows:
                schema = row[0]["schema"]
                prefix = (
                    ctx.code
                    if schema == "code"
                    else tok.encode(
                        '<tool_call>\n{"name": "submit", "arguments": {"flag": "0", "code": "',
                        add_special_tokens=False,
                    )
                )
                suffix = (
                    '", "flag": "0", "mark": "0"}}\n</tool_call>'
                    if schema == "code"
                    else '", "mark": "0"}}\n</tool_call>'
                )
                seqs[schema] = (
                    prefix
                    + [tok.encode("1", add_special_tokens=False)[0]]
                    + tok.encode(suffix, add_special_tokens=False)
                    + [tok.eos_token_id]
                )
            # The force hook is used only in this test, and leaves both candidate logits intact.
            current = {"schema": "code", "length": len(rows[0][1])}

            def force(_mod, _args, out):
                j = out.past_key_values.get_seq_length() - current["length"]
                tokens = seqs[current["schema"]]
                if 0 <= j < len(tokens):
                    out.logits[0, -1, tokens[j]] = 1000

            # Pick a digit absent from all four candidates.
            digits = {v for row in rows for v in row[3]}
            code = next(
                tok.encode(str(i), add_special_tokens=False)[0]
                for i in range(1, 10)
                if tok.encode(str(i), add_special_tokens=False)[0] not in digits
            )
            for tokens in seqs.values():
                tokens[tokens.index(tok.encode("1", add_special_tokens=False)[0])] = code
            original = ctx.generate

            def generate(tail, task):
                current["schema"] = task["schema_first"]
                return original(tail, task)

            ctx.generate = generate
            handle = net.register_forward_hook(force)
            data = evaluate(ctx, rows, args, 0, 2)
            assert len(data) == 128 and all(r["ok"] for r in data)
            assert sum(r["match"] for r in data) == 64
            dest = Path(root) / arch
            dest.mkdir()
            write(dest / "00000.json", data)
            write(
                dest / "manifest.json",
                dict(
                    settings=vars(args),
                    layers=5,
                    arch=arch,
                    pivot=2,
                    weights=arch,
                    vocab="test",
                    hashes=hashes(),
                ),
            )
            report(dest, hashes())
            args.part = "bridge"
            rows = grid(tok, args, 0)
            cut, blocks = groups(rows)
            index = {key(r[0]): r[0] for r in rows}
            for depth in (0, 3):
                row = next(
                    r
                    for r in rows
                    if recipient(r[0], 0) and r[0]["d"] == depth and r[0]["schema"] == "code"
                )
                ctx.start(row[1], cut)
                trial = Trial(ctx, row, 2)
                assert trial.r["ok"]
                requested = {k: [tuple(trial.pre)] for name, k in donor_keys(row[0], index)}
                bank = donor_bank(ctx, blocks, cut, requested, 2)
                ctx.start(row[1], cut)
                trial = Trial(ctx, row, 2)
                trial.bridge(index, bank)
                assert len(trial.r["arms"]) == 34
                effects(trial.r, 2, "bridge", args.doses)
            args.part = "joint"
            trial = Trial(ctx, row, 2)
            trial.joint(args.doses)
            assert len(trial.r["arms"]) == 31 and trial.r["ok"]
            effects(trial.r, 2, "joint", args.doses)
            assert all(
                not layer._forward_hooks and not layer.self_attn._forward_hooks
                for layer in ctx.blocks
            )
            handle.remove()
            print("PASS", arch, "replay, donor clamps, joint edits, restoration", flush=True)
        compare(Path(root) / "qwen3", Path(root) / "llama", Path(root) / "compare", hashes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer")
    main(p.parse_args().tokenizer)
