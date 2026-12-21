"""CPU tests with scripted calls and real transformer blocks. No empirical results."""

import sys
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
import run_retention  # noqa: F401
from mechanisms.design import grid
from mechanisms.keys import key, pairs
from pollution_run import Context, groups
from pollution_intervene import hook
from retention.plan import selected
from retention.observe import prepare
from .intervene import natural
from .bridge import bridge
from .plan import NATURAL, primary
from .metrics import record
from .report import accumulate, Estimates


@torch.inference_mode()
def main(folder):
    torch.manual_seed(107)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    a = SimpleNamespace(
        part="track", protocol="native", style="native", seed=1217401, gap=6, limit=64, chunk=512
    )
    rows = grid(tok, a, 0)
    plain = grid(tok, SimpleNamespace(**{**vars(a), "style": "plain"}), 0)
    native_cut = groups(rows)[0]
    plain_cut = groups(plain)[0]
    tables = [{key(r[0]): r for r in batch} for batch in (rows, plain)]
    for config, model in [(Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)]:
        cfg = config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=7,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=8192,
        )
        cfg._attn_implementation = "eager"
        net = model(cfg).eval()
        for select in (True, False):
            ab = next(
                (x, y)
                for x, y in pairs([r[0] for r in rows])
                if primary(x) and selected(x) == select and x["schema"] == "code"
            )
            nr, sr = [[table[key(m)] for m in ab] for table in tables]
            for row in sr:
                prepare(tok, row, "shared")
            ctx, sc = Context(net, tok, a), Context(net, tok, a)
            ctx.start(nr[0][1], native_cut)
            sc.start(sr[0][1], plain_cut)
            digit = next(
                str(i) for i in range(1, 10) if str(i) not in (ab[0]["gold"], ab[0]["foil"])
            )
            text = (
                '<tool_call>\n{"name": "submit", "arguments": {"code": "'
                + digit
                + '", "flag": "0", "mark": "0"}}\n</tool_call>'
            )
            if not select:
                text = text.replace('": "', '":"')
            tokens = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]

            def force(mod, args, out):
                if out.past_key_values is ctx.cache:
                    j = ctx.cache.get_seq_length() - len(nr[0][1])
                    if 0 <= j < len(tokens):
                        out.logits[0, -1, tokens[j]] = 1000

            with hook(net, force):
                x = natural(ctx, nr, 2)
                z = bridge(ctx, sc, nr, sr, 2)
            assert x["eligible"] and z["eligible"] and z["same_prefix"] == select
            assert set(x["base"][0]["arms"]) == set(NATURAL)
            assert all(q["tokens"] == tokens[:-1] and q["choice"] == "other" for q in x["base"])
            assert len(z["cells"]) == 4
            for part, sample in (("natural", x), ("bridge", z)):
                meta = dict(pivot=2, layers=7, windows=dict(near=[3, 4]), settings=dict(study=part))
                flat = record(dict(sample, meta=ab[0]), meta)
                est = Estimates(1)
                accumulate(est, flat, part)
                metrics = est.finish()
                assert "main/eligible" in metrics
                if part == "bridge":
                    assert abs(flat["route_C_total"] - flat["frozen_C_total"]) < 1e-6
                    if select:
                        assert abs(flat["route_C_prefix"]) < 1e-6
                else:
                    assert flat["far_need_call"] == 0
                    assert ("erase_first_net" in flat) == select
            assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
            print(
                "PASS",
                cfg.model_type,
                "all arms, schedule, identity, donor transfer, equal prefix",
                select,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
