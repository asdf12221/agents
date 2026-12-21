"""Scripted prefixes, real attention, KV cache and MLP on tiny Qwen3 and Llama."""

import sys
from types import SimpleNamespace
import torch
from transformers import (
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)
import run_headshift
from headshift.edit import evaluate, ARMS, NATIVE, index
from headshift.report import flatten
from pollution_run import Context
from pollution_intervene import hook


@torch.inference_mode()
def test(folder):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    args = SimpleNamespace(
        study="bridge",
        part="track",
        protocol="native",
        seed=1927101,
        gap=6,
        limit=64,
        chunk=512,
    )
    sections = run_headshift.tasks(tok, args, 0, 8192)
    prefix, bundles = next(iter(sections.items()))
    item = bundles[0]
    text = '<tool_call>\n{"name": "submit", "arguments": {"code": "1", "flag": "0", "mark": "0"}}\n</tool_call>'
    digit = next(v for v in "123456789" if v not in {x[0]["gold"] for x in item[0]})
    tokens = tok.encode(
        text.replace('"1"', '"' + digit + '"'), add_special_tokens=False
    ) + [tok.eos_token_id]
    for cfg, model in (
        (Qwen3Config, Qwen3ForCausalLM),
        (LlamaConfig, LlamaForCausalLM),
    ):
        torch.manual_seed(34678)
        c = cfg(
            vocab_size=len(tok),
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=7,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=6,
            max_position_embeddings=8192,
        )
        c._attn_implementation = "eager"
        net = model(c).eval()
        ctx = Context(net, tok, args)

        def force(mod, inputs, out):
            if out.past_key_values is ctx.cache:
                i = ctx.cache.get_seq_length() - len(item[0][0][1])
                if 0 <= i < len(tokens):
                    out.logits[0, -1, tokens[i]] = 1000

        with hook(net, force):
            row = evaluate(ctx, {prefix: [item]}, 2)[0]
        assert row["eligible"] and set(row["native"]["arms"]) == set(NATIVE)
        assert set(row["S"]["arms"]) == set(ARMS)
        z = flatten(row)
        assert z["S_match_plus_dose_gap"] < 1e-5
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
        print("PASS", c.model_type, "GQA reconstruction and all head arms", flush=True)


if __name__ == "__main__":
    for h, g in [(32, 8), (16, 8), (4, 2)]:
        for kind in run_headshift.KINDS:
            p = index(h, g, kind)
            assert torch.equal(p.sort().values, torch.arange(h))
            if kind == "within":
                assert (p // (h // g) == torch.arange(h) // (h // g)).all()
            if kind == "across":
                assert (p // (h // g) != torch.arange(h) // (h // g)).all()
    test(sys.argv[1])
