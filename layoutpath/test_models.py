"""Exercise real tiny model blocks and KV caches with scripted calls. No downloads."""

import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import (
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)
import run_competition  # noqa: F401
from pollution_intervene import hook
from pollution_run import Context
from . import study as protocol, report


@torch.inference_mode()
def test(folder, studies=(protocol,)):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    a = SimpleNamespace(
        part="track", protocol="native", seed=2377101, gap=6, limit=80, chunk=512
    )
    for study in studies:
        a.study = study.__name__.split(".")[-1]
        bundle = study.prepare(tok, a, 0, 8192)
        rows = bundle[1]["wide", "code", 1, 1]
        digit = next(x for x in "123456789" if x not in {r[0]["gold"] for r in rows})
        text = (
            '<tool_call>\n{"name":"submit","arguments":{"flag":"0","mark":"0","code":"'
            + digit
            + '"}}\n</tool_call>'
        )
        tokens = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        for cls, model in (
            (Qwen3Config, Qwen3ForCausalLM),
            (LlamaConfig, LlamaForCausalLM),
        ):
            torch.manual_seed(1234)
            cfg = cls(
                vocab_size=len(tok),
                hidden_size=24,
                initializer_range=0.12,
                intermediate_size=32,
                num_hidden_layers=7,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=6,
                max_position_embeddings=8192,
            )
            cfg._attn_implementation = "eager"
            net = model(cfg).eval()
            if cfg.model_type == "llama":
                net = net.to(torch.bfloat16)
            ctx = Context(net, tok, a)

            def force(module, args, out):
                if out.past_key_values is not None:
                    i = out.past_key_values.get_seq_length() - len(rows[0][1])
                    if 0 <= i < len(tokens):
                        out.logits[0, -1, tokens[i]] = 1000

            cells = (("code", 1, 1),)
            with (
                hook(net, force),
                patch.object(study, "CELLS", cells),
                patch.object(report, "CELLS", cells),
            ):
                records = study.evaluate(ctx, bundle, 2)
                meta = dict(layers=7, settings=dict(audit=False))
                report.validate(records, 0, meta)
                result = report.metrics(*records)
                assert (
                    result["supported"]
                    and "two_repair" in result
                    and result["loss"] == 0
                )
                for r in records:
                    assert r["matched"] and r["supported"], (
                        r["matched"],
                        r["geometry"],
                    )
                    assert all(
                        x["tokens"] == tokens[:-1]
                        for ends in r["arms"].values()
                        for x in ends
                    )
                assert len(records) == 2
                records[1]["arms"]["two_pulse_b"][1]["delivery"][0] *= 2
                try:
                    report.validate(records, 0, meta)
                except ValueError as exc:
                    assert "Dose changed" in str(exc)
                else:
                    raise AssertionError("Mismatched dose accepted")
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in net.modules()
            )
            print(
                "PASS",
                cfg.model_type,
                len(records[0]["arms"]),
                len(records[0]["fixed"]),
                flush=True,
            )


if __name__ == "__main__":
    test(sys.argv[1])
