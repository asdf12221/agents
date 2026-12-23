"""CPU integration test with a local chat tokenizer and two random tiny GQA models."""

import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import (AutoTokenizer, Qwen3Config, Qwen3ForCausalLM,
                          LlamaConfig, LlamaForCausalLM)

from . import study, intervene
from .tasks import examples, STAGES
from discovery_carry import kv
from pollution_intervene import hook
from pollution_run import Context
from retention.plan import windows


class NoEdit:
    def predict(self, x):
        return torch.zeros(len(x)//3)


@torch.inference_mode()
def run(folder):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    seed = STAGES["smoke"][3]
    samples = list(examples(tok, seed, 0, "smoke", False, 80, 8192))
    meta, ids, events, tasks = samples[1]
    tokens = tok.encode('<tool_call>{"name":"submit","arguments":{"flag":"0","mark":"0","code":"4"}}'
                        '</tool_call>', add_special_tokens=False) + [tok.eos_token_id]
    for conf, cls in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
        torch.manual_seed(125)
        cfg = conf(vocab_size=len(tok), hidden_size=24, intermediate_size=32, num_hidden_layers=7,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=6,
                   initializer_range=0.12, max_position_embeddings=8192)
        cfg._attn_implementation = "eager"
        net = cls(cfg).eval()
        ctx = Context(net, tok, SimpleNamespace(chunk=512, limit=80, part="track"))
        ctx.p = 3

        def force(mod, args, out):
            i = out.past_key_values.get_seq_length() - len(ids[0])
            if 0 <= i < len(tokens):
                out.logits[0, -1, tokens[i]] = 1000

        with hook(net, force):
            row, _ = study.one(ctx, samples[1], ["3", "4", "5"], {"noop": NoEdit()}, False, 32, 4)
            assert row["eligible"] and all(x == row["arms"]["base"] for x in row["arms"].values())
            assert row["phase_cost"][0] > 0 and row["writes_cost"][0] > 0
            cut = meta["cut"]
            tail = ids[0][cut:]
            ctx.start(ids[0], cut)
            _, state = intervene.natural(ctx, tail, events, tasks[0])
        pos = intervene.position(ctx, tail, state.pre)
        key = kv(ctx.cache, 2)[0].clone()
        try:
            with intervene.rotated(ctx, events, [2], 32):
                assert not torch.equal(key, kv(ctx.cache, 2)[0])
                raise RuntimeError("intentional")
        except RuntimeError as exc:
            assert str(exc) == "intentional"
        assert torch.equal(key, kv(ctx.cache, 2)[0])
        # Isolate a single edit at the last layer, before the final norm. The
        # residual difference must be exactly the selected direct increment.
        d = torch.linspace(-0.5, 0.5, 24).view(1, 1, -1)
        rules = {j: j for j in windows(ctx.p, 7)["all"]}
        final = {}

        def add(mod, weights, values, spans, j):
            return d if j == 6 else torch.zeros_like(d)

        with patch.object(intervene, "delta", add):
            for op in ("baseline", "direct", "private", "full"):
                def capture(mod, args):
                    final[op] = args[0].clone()
                handle = net.model.norm.register_forward_pre_hook(capture)
                try:
                    intervene.decision(ctx, pos, state.pre, events, op, rule=rules)
                finally:
                    handle.remove()
        torch.testing.assert_close(final["direct"] - final["baseline"], d)
        torch.testing.assert_close(final["full"] - final["private"], d)
        assert (final["baseline"] - final["private"]).norm() > 1e-5
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in net.modules())
        print("PASS", cfg.model_type, "stream separation, replay, phase restoration, greedy calls")


if __name__ == "__main__":
    run(sys.argv[1])
