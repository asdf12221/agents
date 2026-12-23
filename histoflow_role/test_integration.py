"""Offline path test with a supplied chat tokenizer. No accuracy interpretation."""
import json
import sys
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM

from action_control.tasks import examples, STAGES
from histoflow_role.eval_role import collect_role_records_one
from histoflow_role.methods import perturb
from discovery_carry import kv
from io import BytesIO
from pollution_run import Context


def run(folder):
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    sample = list(examples(tok, STAGES["smoke"][1], 0, "smoke", True, 80, 8192))[1]
    meta, ids, events, tasks = sample
    seq = []
    for task in tasks:
        text = "<tool_call>" + json.dumps(dict(name="submit", arguments=task["gold"]["arguments"]), separators=(",", ":")) + "</tool_call>"
        seq.append(tok.encode(text, add_special_tokens=False) + [tok.eos_token_id])

    for config, cls in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
        torch.manual_seed(27)
        cfg = config(vocab_size=len(tok), hidden_size=24, intermediate_size=32,
                     num_hidden_layers=7, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=6, max_position_embeddings=8192)
        cfg._attn_implementation = "eager"
        net = cls(cfg).eval()
        ctx = Context(net, tok, SimpleNamespace(chunk=512, limit=80, part="track"))
        ctx.p = 3
        side = 0

        def force(mod, args, kwargs, out):
            nonlocal side
            i = out.past_key_values.get_seq_length() - len(ids[0])
            if i == 0:
                side = int((args[0] if args else kwargs["input_ids"])[0, 0]) == ids[1][meta["cut"]]
            if 0 <= i < len(seq[side]):
                out.logits[0, -1, seq[side][i]] = 1000

        with net.register_forward_hook(force, with_kwargs=True):
            with torch.inference_mode():
                reference = collect_role_records_one(ctx, sample)
                row = collect_role_records_one(ctx, sample, with_intervention=True)
                assert ctx.cache.get_seq_length() == ctx.cut
                for channel, step in ((0, 4), (1, .05)):
                    saved_cache = kv(ctx.cache, 2)[channel].clone()
                    try:
                        with perturb(ctx, [2], list(events[0]), channel, step):
                            assert not torch.equal(saved_cache, kv(ctx.cache, 2)[channel])
                            ctx.forward([ids[0][ctx.cut]])
                            raise InterruptedError
                    except InterruptedError:
                        ctx.cache.crop(ctx.cut)
                    assert torch.equal(saved_cache, kv(ctx.cache, 2)[channel])
                for a, b in zip(reference["sides"], row["sides"]):
                    for x, y in zip(a["events"], b["events"]):
                        assert torch.equal(x["scalar_delta"], y["scalar_delta"])
                        assert y["response"].shape == (36,)
                        assert torch.isfinite(y["response"]).all() and y["response"].norm() > 0
            assert row["prefix_aligned"] and row["both_correct_same_order"]
            buf = BytesIO()
            torch.save(row, buf)
            buf.seek(0)
            saved = torch.load(buf, weights_only=True)
            for side in saved["sides"]:
                assert len(side["events"]) == 2
                for ev in side["events"]:
                    assert ev["dir_s0_null"].shape == (24,)
                    assert ev["dir_s1_null"].norm() > 0
                    assert torch.isfinite(ev["scalar_delta"]).all()
            print(cls.__name__, "OK")


if __name__ == "__main__":
    run(sys.argv[1])
