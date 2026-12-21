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
import run_writepaths  # noqa: F401
from competition.design import tasks, causal
from competition import natural, source
from competition.metrics import flatten
from retention.plan import windows
from pollution_intervene import hook
from pollution_run import Context


@torch.inference_mode()
def test(folder):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    args = SimpleNamespace(
        study="natural",
        part="track",
        protocol="native",
        seed=1815101,
        gap=6,
        limit=64,
        chunk=512,
    )
    cut, items = tasks(tok, args, 0, 8192)
    items = {
        k: t
        for k, t in items.items()
        if causal(t[0][0]) and t[0][0]["schema"] == "code" and t[0][0]["v"] == 1
    }
    item = [next(iter(items.values()))]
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
            a = natural.evaluate(ctx, cut, items, 2)
            b = source.evaluate(ctx, cut, dict([next(iter(items.items()))]), 2)
        assert len(a) == 2 and set(a[0]["arms"]) == set(natural.ARMS)
        assert set(b[0]["arms"]) == set(source.ARMS)
        for study, row, field in (
            ("natural", a[0], "s_adjusted_net"),
            ("source", b[0], "specific_R"),
        ):
            z = flatten(
                row,
                dict(
                    settings=dict(study=study), layers=7, pivot=2, windows=windows(2, 7)
                ),
            )
            assert field in z and z["treated"] == 1
        assert all(
            x["tokens"] == tokens[:-1]
            for rec in a + b
            for rows in rec["arms"].values()
            for x in rows
        )
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
        print(
            "PASS",
            c.model_type,
            "all causal paths, identity and phase restoration",
            flush=True,
        )


if __name__ == "__main__":
    test(sys.argv[1])
