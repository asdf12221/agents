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
from .design import prepare
from . import gain, layout, separate
from . import report
from retention.plan import windows


@torch.inference_mode()
def test(folder, studies=(gain, layout, separate)):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    a = SimpleNamespace(
        part="track", protocol="native", seed=2041101, gap=6, limit=80, chunk=512
    )
    for study in studies:
        a.study = study.__name__.split(".")[-1]
        bundle = prepare(tok, a, 0, 8192)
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
                intermediate_size=32,
                num_hidden_layers=7,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=6,
                max_position_embeddings=8192,
            )
            cfg._attn_implementation = "eager"
            net = model(cfg).eval()
            ctx = Context(net, tok, a)

            def force(module, args, out):
                if out.past_key_values is ctx.cache:
                    i = ctx.cache.get_seq_length() - len(rows[0][1])
                    if 0 <= i < len(tokens):
                        out.logits[0, -1, tokens[i]] = 1000

            cells = (
                (("code", 1, 1), ("flag", 1, 1))
                if a.study == "heads"
                else (("code", 1, 1),)
            )
            with hook(net, force), patch.object(study, "CELLS", cells):
                records = study.evaluate(ctx, bundle, 2)
                inventory = (
                    cells
                    if a.study != "separate"
                    else (("code", 1, 1), ("code", 1, -1))
                )
                with patch.object(report, "CELLS", inventory):
                    report.validate(
                        records,
                        0,
                        dict(
                            settings=dict(study=a.study, audit=False),
                            windows=windows(2, 7),
                        ),
                        study,
                    )
                table = {}
                for r in records:
                    assert set(r["arms"]) == set(study.ARMS)
                    assert all(
                        x["tokens"] == tokens[:-1]
                        for ends in r["arms"].values()
                        for x in ends
                    )
                    m = r["meta"]
                    table[m["layout"], m["schema"], m["v"], m["o"]] = study.metrics(r)
                if hasattr(study, "combine"):
                    study.combine(table)
                z = table["wide", "code", 1, 1]
                assert all(k in z for k in study.PRIMARY)
                if a.study == "gain":
                    assert z["direct_remainder"] < 1e-4 and z["gain_gap"] < 0.001
                if a.study == "separate":
                    assert z["max_leak"] < 0.001 and z["matched_gap"] < 0.001
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in net.modules()
            )
            print("PASS", a.study, cfg.model_type, len(records), flush=True)


if __name__ == "__main__":
    test(sys.argv[1])
