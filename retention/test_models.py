"""CPU integration checks on synthetic weights, one shared tokenizer and scripted suffixes."""

import sys
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
import run_retention  # noqa: F401  Set up the archived experiment imports.
from pollution_run import Context, groups
from retention.observe import prepare
from retention.edit import run_pair, shift, transport
from retention.plan import ARMS, selected
from mechanisms.design import grid
from mechanisms.keys import key, pairs
from pollution_intervene import hook


def algebra():
    a = torch.rand(1, 4, 1, 7)
    b = torch.rand_like(a)
    d = torch.randn(1, 4, 1, 1)
    u, v = transport(a, b, d)
    torch.testing.assert_close((u + v).sum(-1), torch.zeros(1, 4, 1), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        ((a + u).sum(-1) / (b + v).sum(-1)).log(), (a.sum(-1) / b.sum(-1)).log() + d.squeeze(-1)
    )
    for x in transport(a, b, torch.zeros_like(d)):
        assert torch.count_nonzero(x) == 0
    torch.testing.assert_close(shift([d], [2 * d], "center"), shift([2 * d], [d], "center"))
    torch.testing.assert_close(
        shift([d], [2 * d], "difference"), -shift([2 * d], [d], "difference")
    )


@torch.inference_mode()
def main(folder):
    torch.manual_seed(91)
    algebra()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    for config, model in [(Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)]:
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
        for protocol in ("shared", "native", "legacy"):
            args = SimpleNamespace(
                protocol=protocol,
                part="track",
                style="native" if protocol == "native" else "plain",
                seed=1064101,
                gap=6,
                limit=60,
                chunk=512,
            )
            rows = grid(tok, args, 0)
            cut, _ = groups(rows)
            index = {key(r[0]): r for r in rows}
            ab = next((x, y) for x, y in pairs([r[0] for r in rows]) if selected(x))
            selected_rows = [index[key(m)] for m in ab]
            for row in selected_rows:
                prepare(tok, row, protocol)
            ctx = Context(net, tok, args)
            ids = selected_rows[0][1]
            ctx.start(ids, cut)
            digit = next(
                str(i) for i in range(1, 10) if str(i) not in (ab[0]["gold"], ab[0]["foil"])
            )
            text = (
                '<tool_call>\n{"name": "submit", "arguments": {"code": "'
                + digit
                + '", "flag": "0", "mark": "0"}}\n</tool_call>'
            )
            tokens = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]

            def force(mod, args, out):
                j = out.past_key_values.get_seq_length() - len(ids)
                if 0 <= j < len(tokens) and protocol != "shared":
                    out.logits[0, -1, tokens[j]] = 1000

            with hook(net, force):
                results = run_pair(ctx, selected_rows, 2)
            for r in results:
                if protocol == "legacy":
                    assert not r["arms"] and r["reason"] == "legacy"
                    continue
                assert set(r["arms"]) == set(ARMS) and r["sham"] and "swap" in r
                if protocol == "native":
                    assert r["choice"] == "other" and r["tokens"] == tokens[:-1]
                    assert all(z["text"] == text for z in r["arms"].values())
                for name in ("center", "near_attn", "far_mlp"):
                    ref = "noise" if name == "center" else name + "_noise"
                    torch.testing.assert_close(
                        torch.tensor(r["arms"][name]["edit_norms"]),
                        torch.tensor(r["arms"][ref]["edit_norms"]),
                    )
            assert not any(mod._forward_hooks or mod._forward_pre_hooks for mod in net.modules())
            print("PASS", cfg.model_type, protocol, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
