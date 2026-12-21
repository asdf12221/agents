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
from run_writepaths import tasks, evaluate
from pollution_intervene import hook
from pollution_run import Context
from writepaths.basis import fit, readout
from writepaths.plan import DIRECTIONS, PATHS, SWAP
from writepaths.report import flatten


@torch.inference_mode()
def test(folder):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    args = SimpleNamespace(
        study="bridge",
        part="track",
        protocol="native",
        seed=1476101,
        gap=6,
        limit=64,
        chunk=512,
    )
    data = tasks(tok, args, 0, 8192)
    ids, items = next(iter(data.items()))
    item = items[0]
    one = {(ids[0],): [[item[0]]]}
    text = '<tool_call>\n{"name": "submit", "arguments": {"code": "1", "flag": "0", "mark": "0"}}\n</tool_call>'
    tokens = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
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
            _, samples = evaluate(ctx, one, 2, {}, True, True)
            arrays, info = fit([samples], readout(ctx), True)
            assert info["available"]
            b = {k: torch.as_tensor(v) for k, v in arrays.items()}
            (row,), _ = evaluate(ctx, one, 2, b)
        (cross,), _ = evaluate(ctx, {ids: [item]}, 2, {})
        assert set(row["arms"]) == set(PATHS + DIRECTIONS)
        assert all(set(v) == set(SWAP) for v in cross["cells"].values())
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
        assert "natural_drop" in flatten(row, "writes")
        assert "S_sign" in flatten(cross, "reversal")
        print(
            "PASS",
            c.model_type,
            "discovery, all arms, cache identity, exact replay, reports",
        )


if __name__ == "__main__":
    test(sys.argv[1])
