"""CPU contracts and a small random-model integration test, no pretrained weights."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..c8_d5.fork_audit import Draft
from ..c8_d5.run_thermoloop import get_atomic_candidate_turns
from ..c8_d5.test_loop import synthetic, feat
from ..d5_replay.test_d5 import Metrics, Tokenizer, tiny
from . import run, probe
from .flow import Scorer, examples
from .report import pool
from .stages import boundaries, checkpoints


def setUpModule():
    torch.set_num_threads(1)


def stages(*_):
    return [
        dict(kind=k, step=i, field=0 if i > 1 else -1, parent=i - 1 if i else None)
        for i, k in enumerate(("prompt", "tool", "key", "value"))
    ]


def fake(seed):
    rng = np.random.default_rng(seed)
    return dict(
        stages=[
            dict(
                s,
                x=rng.normal(size=(4, 3, 15)).tolist(),
                q=rng.normal(size=16).tolist(),
            )
            for s in stages()
        ]
    )


class Contracts(unittest.TestCase):
    def test_echo_uses_only_unique_history_matches(self):
        from .echo import echo

        def msg(args):
            return {
                "tool_calls": [
                    {"function": {"name": "city", "arguments": json.dumps(args)}}
                ]
            }

        a = msg({"city": "Paris", "extra": 7})
        base = msg({"city": "Rome"})
        ref = {
            "gold_action": {"tool_name": "city", "arguments": {"city": "Rome"}},
            "polluted_context": [base, a, {}],
        }
        text = '{"name":"city","arguments":{"city":"Paris","extra":8}}'
        obs = echo(ref, [1], [[0], [1]], text)
        self.assertEqual(
            obs["matches"],
            [
                dict(kind="value", field=0, sources=[1]),
                dict(kind="key", field=1, sources=[1]),
            ],
        )
        ref["polluted_context"][0] = a
        self.assertEqual(echo(ref, [1], [[0], [1]], text)["matches"], [])
        self.assertFalse(echo(ref, [1], [[0], [1]], "no call")["supported"])

    def test_stages(self):
        class Characters:
            def decode(self, seq, **kwargs):
                return "".join(seq)

        text = '<tool_call>\n{"name":"visit","arguments":{"city":"Paris","days":2,"meta":{"ignored":"stuff"}}}\n</tool_call>'
        marks = checkpoints(Characters(), list(text), 4)
        self.assertEqual([s["parent"] for s in marks], [None, 0, 1, 2, 1, 4, 1, 6])
        self.assertEqual([text[s["step"]] for s in marks[1:]], list("vcPd2m{"))
        self.assertEqual(boundaries('{"name":"x","arguments":{', 4), [])
        self.assertEqual(boundaries("I cannot do that.", 4), [])
        self.assertEqual(len(boundaries(text.replace("arguments", "parameters"), 1)), 3)
        parts = ['{"name":"', "visit", '","arguments":{"ci', 'ty":"', "Paris", '"}}']
        marks = checkpoints(Characters(), parts, 4)
        self.assertEqual([s["step"] for s in marks], [0, 1, 2, 4])

        class Bytes:
            def decode(self, seq, **kwargs):
                return bytes(seq).decode("utf-8", errors="replace")

        raw = text.replace("Paris", "巴黎").encode()
        self.assertEqual(
            checkpoints(Bytes(), raw)[3]["step"], raw.index("巴黎".encode())
        )

    def test_transitions(self):
        z = fake(1)
        _, _, target, ctx = next(examples(z, "inherit"))
        _, _, other, shift = next(examples(z, "shift"))
        np.testing.assert_array_equal(target, other)
        np.testing.assert_array_equal(ctx[:, :19], shift[:, :19])
        np.testing.assert_array_equal(np.roll(ctx[:, 19:], 1, axis=0), shift[:, 19:])
        self.assertFalse(next(examples(z, "static"))[3][:, 19:].any())
        rows = [fake(i) for i in range(10)]
        net = Scorer(rows[:5], rows[5:8], "both", 42, 2)
        out = net.score(z)
        self.assertEqual(out, net.score(z))
        self.assertIs(net.models["shift"], net.models["inherit"])
        self.assertEqual(len(out), 6)
        self.assertEqual(net.score(dict(stages=[])), {})
        self.assertRaises(ValueError, Scorer, rows[:5], [], "both", 42, 2)

    @torch.inference_mode()
    def test_probe(self):
        prompt = synthetic()[1]["polluted"]
        turns = get_atomic_candidate_turns(prompt)
        for arch in ["qwen3", "llama"]:
            m = tiny(arch, "sdpa")
            d = Draft(m, Tokenizer(), prompt, set(), budget=6)
            layers = probe.layers_for(len(m.model.layers))
            a, h, total, axis, bad = probe.capture(d, turns, stages(), layers)
            self.assertIsNone(bad)
            for j in layers:
                block = m.model.layers[j]
                norm = block.post_attention_layernorm
                torch.testing.assert_close(
                    probe._mlp32(block, h[j]), block.mlp(norm(h[j]))
                )
                w = a[j][0]
                actual, half, random = probe.response(block, h[j], w, axis, 0.1, 1)
                full = block.mlp(norm(h[j]))
                alt = block.mlp(norm(h[j] - 0.1 * w[:, 0]))
                gain = (full - alt).norm(dim=-1) / (0.1 * w[:, 0].norm(dim=-1))
                torch.testing.assert_close(
                    actual[:, 0, 0].expm1(), gain, rtol=0.0004, atol=1e-5
                )
                self.assertEqual(actual.shape, random.shape)
                self.assertTrue(torch.isfinite(half).all())
                self.assertEqual(block.self_attn.config._attn_implementation, "sdpa")
            with patch.object(probe, "checkpoints", stages):
                tr = probe.trace(d, prompt, turns)
                self.assertEqual(np.shape(tr["stages"][0]["x"]), (2, len(layers), 15))
                d.draft[2] = (d.draft[2] + 1) % 48
                tr = probe.trace(d, prompt, turns)
                self.assertEqual(tr["mismatch"], 2)
                self.assertEqual(len(tr["stages"]), 2)

    def test_cli_and_resume(self):
        from tokenizers import Tokenizer as Fast, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from ..agentflow_traj.data_native import (
            build_event_metadata,
            build_split_plan,
            render_native_spans,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            md = root / "models/Qwen3-1.7B"
            tiny(impl="sdpa").save_pretrained(md)
            t = Fast(
                models.WordLevel({"<unk>": 0, "<eos>": 1, "q": 2}, unk_token="<unk>")
            )
            t.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(
                tokenizer_object=t, unk_token="<unk>", eos_token="<eos>"
            )
            tok.chat_template = (
                "{% for m in messages %}{{ '<|im_start|>'+m.content+'<|im_end|>\\n' }}"
                "{% endfor %}{% if add_generation_prompt %}{{ '?' }}{% endif %}"
            )
            tok.save_pretrained(md)
            out = root / "results/probe"
            argv = [
                "--root",
                str(root),
                "--out",
                str(out),
                "--device",
                "cpu",
                "--epochs",
                "1",
            ]
            files, *_ = run.config(run.cli(argv))
            for path in files.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            files["metrics"].touch()
            test = synthetic()[0]
            files["data"].write_text(json.dumps(test) + "\n")
            train = files["data"].with_name("val.jsonl")
            with train.open("w") as f:
                for i in range(18):
                    r = synthetic()[0]
                    r.update(id=f"T{i}", provenance={"seed_id": str(i)})
                    r["original_context"][0]["content"] = str(101 + i)
                    f.write(json.dumps(r) + "\n")
            records, plan = build_split_plan(train, files["data"])
            rng = np.random.default_rng(42)
            for item in records:
                for side, key in [("clean", "clean"), ("polluted", "poll")]:
                    if side == "polluted" and item["split"] != "test":
                        continue
                    msgs, cand = item[key + "_msgs"], item[key + "_cand"]
                    tokens, bounds = render_native_spans(tok, msgs)
                    item[side] = dict(
                        n_tokens=len(tokens),
                        traj=feat(rng, len(cand))["traj"],
                        **build_event_metadata(msgs, cand, bounds),
                    )
            torch.save(
                dict(
                    records=records,
                    meta=dict(model=str(md), plan=plan, checkpoints=list(range(8))),
                ),
                files["cp"],
            )
            train_c8 = run.train_c8
            # Synthetic stage indices exercise the real attention pipeline on
            # random tokens. The separate parser test covers real JSON strings.
            with (
                patch.object(run, "select", return_value=[0]),
                patch.object(run, "load_metrics", return_value=Metrics),
                patch.object(
                    run,
                    "Draft",
                    side_effect=lambda m, t, p, e: Draft(m, t, p, set(), budget=7),
                ),
                patch.object(probe, "checkpoints", stages),
                patch.object(
                    run, "train_c8", side_effect=lambda *a: train_c8(*a[:-1], 1)
                ),
            ):
                run.main(argv)
                before = (out / "rows/000000.json").read_bytes()
                run.main(argv + ["--resume"])
                self.assertEqual(before, (out / "rows/000000.json").read_bytes())
                with self.assertRaisesRegex(ValueError, "resume refused"):
                    run.main(argv + ["--resume", "--delta", ".2"])
            view = json.loads(before)["views"]["polluted"]
            self.assertEqual(len(view["signals"]), 6)
            self.assertTrue(all("text" not in arm for arm in view["arms"].values()))
            self.assertLessEqual(len(view["audits"]), 2)
            self.assertEqual(
                set(view["arms"]), {"vanilla", "strict", "c8", *view["signals"]}
            )
            with (out / "behavior.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 9)
            pool([out], root / "pool")
            self.assertRaises(ValueError, pool, [out, out], root / "bad")
