"""Offline path test with a supplied chat tokenizer. No accuracy interpretation."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM

from action_control.tasks import examples, STAGES
from action_methods import ALL_METHODS, TRAINED_METHODS
from action_methods import runner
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
                bag = runner.collect_train_features_one(ctx, sample, ALL_METHODS, 32, 4)
            # Repetition only to exercise the minimum-size fitting paths.
            states, info = runner.fit_all_models([bag] * 4, ALL_METHODS, 27, 1)
            assert set(states) == set(TRAINED_METHODS), info
            with torch.inference_mode(), patch.object(
                    runner, "run_m2_flow_gated_rope", wraps=runner.run_m2_flow_gated_rope) as gate:
                row = runner.evaluate_one(ctx, sample, ALL_METHODS, runner.load_models(states), 32, 4)
                assert gate.called and row["eligible"]
                assert set(row["arms"]) == set(runner.arm_names(ALL_METHODS))
                assert all(v == row["arms"]["base"] for v in row["arms"].values())
                json.dumps(row, allow_nan=False)
        print(cls.__name__, "OK")


if __name__ == "__main__":
    run(sys.argv[1])
