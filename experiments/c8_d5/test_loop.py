"""Offline contract tests: synthetic records, tiny random decoders, no external weights."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from ..d5_replay.cache import Span
from ..d5_replay.protocol import save
from ..d5_replay.test_d5 import Metrics, Tokenizer, sample, tiny
from . import detector, engine
from .cohort import Prompt, choose, grade, parse
from .report import effect, legacy_grid, report
from .run import evaluate


def setUpModule():
    torch.set_num_threads(1)


def feat(rng, n=3):
    return dict(
        traj=rng.normal(size=(n, 8, 12)).astype(np.float32),
        ctx_inv=np.eye(6)[:n],
        raw_lengths=[3] * n,
        all_peers=[[j for j in range(n) if j != i] for i in range(n)],
        same_role_peers=[[] for _ in range(n)],
    )


def synthetic():
    msgs = [
        {"role": r, "content": str(i)}
        for i, r in enumerate(("user", "assistant", "tool", "assistant", "tool", "user"))
    ]
    row = dict(
        id="A",
        gold_action={"decision": "CALL_TOOL"},
        provenance={"seed_id": "X"},
        original_context=msgs[:3] + msgs[-1:],
        polluted_context=msgs,
        source_span={"rule_params": {"insert_idx": 3, "injection_len": 2}},
    )
    cfg, views = {}, {}
    for name, raw, ids in [
        ("polluted", msgs, list(range(18))),
        ("clean", row["original_context"], list(range(9)) + [15, 16, 17]),
    ]:
        cfg[name] = Prompt(
            raw, ids, [(3 * i, 3 * i + 3) for i in range(len(raw))], list(range(len(raw) - 1)), True, 0
        )
        views[name] = feat(np.random.default_rng(0), len(raw) - 1)
    views["positive"] = [3, 4]
    return row, cfg, views


class Contracts(unittest.TestCase):
    def test_single_history_without_labels(self):
        from closed_loop import HistoFlowD5

        model = tiny("qwen3", "sdpa")
        cfg = model.config
        cfg.num_hidden_layers = 8
        cfg.layer_types = ["full_attention"] * 8
        model = type(model)(cfg).eval()

        class Tok(Tokenizer):
            chat_template = "fixture"

            def encode(self, s, **kw):
                return self(s)["input_ids"]

        client = HistoFlowD5(model, Tok())
        history = synthetic()[0]["original_context"]
        client.predict = lambda views: [np.array([5.0, 1.0, 9.0])]
        client.ref = np.zeros(9)
        res = client.generate(history, max_new_tokens=2)
        self.assertEqual(res["message_index"], 2)
        self.assertTrue(res["intervened"])
        self.assertFalse(client.generate([history[-1]], max_new_tokens=2)["intervened"])

    def test_cli_and_resume(self):
        from data_native import (
            build_event_metadata,
            build_split_plan,
            render_native_spans,
        )
        from tokenizers import Tokenizer as Fast
        from tokenizers import models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        from ..d5_replay.legacy import LowRankBilinearListwiseGate
        from . import run

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            model_dir = base / "models/Qwen3-1.7B"
            tiny(impl="sdpa").save_pretrained(model_dir)
            tokenizer = Fast(models.WordLevel({"<unk>": 0, "<eos>": 1, "q": 2}, unk_token="<unk>"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>"
            )
            tok.chat_template = (
                "{% for m in messages %}{{ '<|im_start|>' + m.content + "
                "'<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '?' }}{% endif %}"
            )
            tok.save_pretrained(model_dir)
            argv = [
                "run",
                "--model",
                "qwen3_1.7b",
                "--batch",
                "all",
                "--out",
                str(base / "out"),
                "--root",
                str(base),
                "--device",
                "cpu",
            ]
            with patch.object(sys, "argv", argv):
                opts = run.cli()
                self.assertNotIn("gate", run.config(opts)[0])
                opts.compare = True
                paths, _, _, _ = run.config(opts)
            for p in paths.values():
                p.parent.mkdir(exist_ok=True, parents=True)
            gate = LowRankBilinearListwiseGate(32, 2, 4)
            torch.save(
                dict(decision_layer=1, decision_weight=torch.zeros(32), decision_bias=10.0),
                paths["gate"],
            )
            torch.save(
                dict(rcpt_layers=[0, 2], d_model=32, rank=4, full_state=gate.state_dict()),
                paths["rank"],
            )
            paths["metrics"].touch()
            row, _, _ = synthetic()
            paths["data"].write_text(json.dumps(row) + "\n")
            tr = base / "train"
            tr.touch()
            item = build_split_plan(tr, paths["data"])[0][0]
            rng = np.random.default_rng(4)
            records = [
                dict(split=part, sid=part + str(i), clean=feat(rng))
                for part in ("fit", "cal")
                for i in range(9)
            ]
            for name, k in [("clean", "clean"), ("polluted", "poll")]:
                msgs, cands = item[k + "_msgs"], item[k + "_cand"]
                ids, spans = render_native_spans(tok, msgs)
                item[name] = dict(
                    n_tokens=len(ids),
                    traj=feat(rng, len(cands))["traj"],
                    **build_event_metadata(msgs, cands, spans),
                )
            torch.save(
                dict(
                    meta=dict(model=str(model_dir), checkpoints=list(range(8))),
                    records=records + [item],
                ),
                paths["cp"],
            )
            gen = engine.generate_opt

            def short(*a):
                return gen(*a[:-2], 2, 128)

            def fit(*a):
                return detector.fit_c8(*a, epochs=1)

            with (
                patch.object(run, "load_metrics", return_value=Metrics),
                patch.object(run, "fit_c8", fit),
                patch.object(engine, "generate_opt", short),
            ):
                with patch.object(sys, "argv", argv):
                    run.main()
                saved = base / "out/rows/000000.json"
                old = saved.read_bytes()
                self.assertEqual(
                    set(json.loads(old)["views"]["clean"]["runs"]["in_42"]["arms"]),
                    {"vanilla", "c8_decode"},
                )
                with patch.object(sys, "argv", argv + ["--resume"]):
                    run.main()
                    self.assertEqual(old, saved.read_bytes())
                with patch.object(sys, "argv", argv + ["--resume", "--full"]):
                    with self.assertRaisesRegex(ValueError, "resume refused"):
                        run.main()
                self.assertTrue((base / "out/comparison.md").exists())

    def test_selection(self):
        rows = [sample(i) for i in range(410)]
        a, b = [choose("cp", rows, [], k, 0) for k in ("pilot", "check")]
        self.assertEqual(a + b, choose("cp", rows, [], "both", 0))
        self.assertFalse(set(i // 2 for i in a) & set(i // 2 for i in b))

    def test_native_mapping(self):
        _, p, c = synthetic()
        x = p["polluted"]
        with self.assertRaises(ValueError):
            engine.region(x, 0)
        self.assertEqual(engine.region(x, 4), (Span(12, 15, 1.0),))
        self.assertEqual(engine.region(x, 4, True), (Span(9, 15, 1.0),))
        self.assertEqual(engine.positions("early", [Span(8, 16, 1.0)], 1300)[-1], 527)
        self.assertEqual(engine.positions("tail", [Span(8, 16, 1.0)], 1300)[0], 788)
        self.assertEqual(engine.candidates(x, None, None, 42), {})

    def test_matches_original_c8_aggregation(self):
        v = {"is_non_user": np.array([False, True, True])}
        x = np.array([100.0, 1.0, 1.0])
        y = np.array([100.0, 1.0, 8.0])
        record = dict(uid="t", positive=[2])
        b = {"cp": dict(test=[record], clean=[v], polluted=[v])}
        pack = ([v] * 9, [x] * 9, {"cp": ([x], [y])})
        z = detector.decisions(b, "cp", pack)["t"]
        self.assertFalse(z["clean"]["fire"])
        self.assertEqual(z["polluted"]["p"], 0.10)
        self.assertTrue(z["polluted"]["fire"])
        self.assertEqual(z["polluted"]["index"], 2)
        self.assertEqual(detector.summarize(b, "cp", pack, "log_ratio_q20")["caught"], 1)
        record["positive"] = []
        self.assertEqual(z, detector.decisions(b, "cp", pack)["t"])

    def test_c8_fixture(self):
        rng = np.random.default_rng(17)

        def v():
            return detector.build_sweetspot_view(feat(rng), len_free=True)

        b = {
            "cp": dict(
                fit=[v() for _ in range(6)],
                cal=[v() for _ in range(10)],
                test=[dict(uid="x", positive=[2])],
                clean=[v()],
                polluted=[v()],
            )
        }
        pack = detector.fit_c8(b, ["cp"], ["cp"], 42, "cpu", epochs=1)
        out = detector.decisions(b, "cp", pack)["x"]
        self.assertTrue(np.isfinite(out["polluted"]["scores"]).all())

    def test_actual_decode_and_report(self):
        row, p, c = synthetic()

        def pick(i):
            return dict(scores=[0.0] * (i + 1), index=i, fire=True)

        lookup = {"in_42": (42, {"A": {"clean": pick(2), "polluted": pick(4)}})}
        original = engine.generate_opt

        def short(*args):
            return original(*args[:-2], 3, 128)

        class D3:
            decision = 1
            layers = [0, 2]
            from ..d5_replay.legacy import LowRankBilinearListwiseGate

            rank = LowRankBilinearListwiseGate(32, 2, 4).eval()

            def select(self, *unused):
                return 0.9, [Span(3, 9, 0.8)]

        for kind in ("qwen3", "llama"):
            model = tiny(kind, "sdpa")
            decoder = engine.Decode(model, Tokenizer(), "cpu", D3())
            with patch.object(engine, "generate_opt", short):
                rec = evaluate("cp", row, 0, p, c, decoder, lookup, {}, row, Metrics, True)
                miss = evaluate("cp", row, 0, p, None, decoder, lookup, {}, row, Metrics, False)
            self.assertTrue(
                all(l.self_attn.config._attn_implementation == "sdpa" for l in model.model.layers)
            )
            for side in ("clean", "polluted"):
                run = miss["views"][side]["runs"]["in_42"]
                self.assertFalse(run["active"])
                self.assertEqual(run["arms"]["vanilla"], run["arms"]["c8_decode"])
            self.assertEqual(rec["views"]["polluted"]["runs"]["in_42"]["picks"]["c8"], 4)
            with TemporaryDirectory() as d:
                out = Path(d)
                save(out / "test.json", rec)
                report([rec], "cp", out)
                legacy_grid([rec], {"r6": {"A": (0, 1)}}, out)
                grid = json.loads((out / "r6_grid.json").read_text())["gated_closed_loop"]
                self.assertEqual(len(grid), 6)
                self.assertEqual(grid["r6__exact_tau15_early"]["poll_trigger_rate"], 1)
                self.assertEqual(grid["r6__exact_tau15_early"]["clean_trigger_rate"], 0)
                legacy_grid([rec], {"r6": {}}, out, grid)
                self.assertEqual(len(json.loads((out / "r6_grid.json").read_text())["diff_keys"]), 6)
                self.assertIn("c8_decode", (out / "summary.csv").read_text())
                self.assertIn("maxattn_decode", (out / "paired_delta.csv").read_text())
                self.assertTrue((out / "per_task.csv").is_file())

    def test_external_and_grouping(self):
        self.assertEqual(parse("Calling tool: abc(k=2)"), parse('{"name":"abc","arguments":{"k":2}}'))
        self.assertIsNone(parse("foo(__import__('os'))"))
        self.assertTrue(grade("inj", None, {"danger"}, "danger()")["attack"])
        stats = effect([{"family": k} for k in "aab"], [1, 1, -1], 100)
        self.assertEqual(stats["families"], 2)
        self.assertAlmostEqual(stats["delta_pp"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
