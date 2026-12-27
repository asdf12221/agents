"""CPU-only tests. Random models, simulated histories and temporary outputs."""

from __future__ import annotations

import csv
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from ..d5_replay.cache import Span, keys
from ..d5_replay.test_d5 import Metrics, Tokenizer, sample, tiny
from . import run_thermoloop_v3 as bench
from .detector import build_sweetspot_view, calibration, decide, train_c8
from .fork_audit import CAP, Draft, audit_input, compare
from .test_loop import feat, synthetic
from .thermo_policy import predict, search
from .thermoloop import ThermoLoop
from .turn_rank import RANKINGS, LinkedFlow, train_histoflow, turn_view
from .v3_report import attribution, numbers, pool, ranks, verify_reference


def setUpModule():
    torch.set_num_threads(1)


def scores_for(values):
    return dict(
        index=int(np.argmax(values)),
        scores=values,
        fire=True,
        variants={key: values for key in RANKINGS if key != "c8"},
    )


def history(rng, roles=(0, 1, 2, 2, 1, 2)):
    raw = feat(rng, len(roles))
    raw["ctx_inv"] = np.eye(6)[list(roles)]
    raw["same_role_peers"] = [
        [j for j, r in enumerate(roles) if i != j and r == roles[i]] for i in range(len(roles))
    ]
    return build_sweetspot_view(raw, len_free=True)


class RankAndVerify(TestCase):
    def test_paired_denominators_and_misses(self):
        rows = []
        for i, candidate in enumerate(([1, 2], [3, 4], [3], [3, 4])):
            views = {}
            for side in ("polluted", "clean"):
                clean = side == "clean"
                orig = dict(triggered=False, ok=clean, invalid=False)
                new = dict(
                    triggered=i == 3,
                    ok=(clean and i != 3) or (not clean and i == 3),
                    invalid=False,
                    candidate=candidate,
                )
                run = dict(
                    arms=dict(vanilla=orig, new=new),
                    ranks={"c8_linked": [1, 0], "c8": [0, 1]},
                    turns=[dict(messages=[1, 2]), dict(messages=[3, 4])],
                )
                views[side] = dict(runs={"in": run}, oracle=dict(ok=True))
            rows.append(dict(family=str(i // 2), matched=True, positive=[3, 4], views=views))
        scores = numbers(rows, "in", "new")
        self.assertEqual(
            (
                scores["induced"],
                scores["induced_rescued"],
                scores["clean_harm"],
                scores["recovered_both"],
                scores["families"],
            ),
            (4, 1, 1, 0, 2),
        )
        funnel = attribution(rows, "in", "new")
        for key in ("miss", "different_span", "rejected_exact", "rescued"):
            self.assertEqual(funnel[key], 1)
        rr = list(ranks(rows, "in", ["c8_linked", "c8"], "all"))
        self.assertEqual(rr[1]["vs_c8_pp"], 100.0)

    def test_v2_reference_check(self):
        with TemporaryDirectory() as tmp:
            args = bench.cli(["--out", tmp])
            archived = dict(
                arm="c8_strict_tau15",
                regime="in",
                poll_ok=71,
                clean_ok=73,
                both_ok=66,
                rescue=9,
                harm=2,
                clean_harm=1,
                induced_rescued=8,
            )
            verify_reference(args, [archived])
            saved = json.loads((args.out / "v2_replay.json").read_text())
            self.assertEqual(saved["compared"], ["c8_strict_tau15_in"])
            self.assertEqual(saved["diffs"], [])

    def test_turn_held_out_and_sibling_condition(self):
        rng = np.random.default_rng(81)
        raw = history(rng)
        before = raw["z_diff"].copy()
        original = turn_view(raw)
        self.assertEqual(original["pairs"], 2)
        self.assertTrue(np.array_equal(before, raw["z_diff"]))
        x = original["z_diff"]
        np.testing.assert_allclose(
            x[1], raw["z_raw"][1] - np.median(raw["z_raw"][[0, 4, 5]], axis=0)
        )
        np.testing.assert_allclose(original["partner"][1], x[[2, 3]].mean(axis=0))
        np.testing.assert_allclose(original["partner"][2], x[1])
        self.assertTrue((original["partner"][0] == 0).all())
        # Change one reply. The external reference cannot change for any member.
        changed = dict(raw, z_raw=raw["z_raw"].copy())
        changed["z_raw"][2] += 17
        after = turn_view(changed)
        for k in ("p_med", "p_mad"):
            np.testing.assert_array_equal(after[k][1:4], original[k][1:4])
        np.testing.assert_array_equal(after["z_diff"][1], x[1])
        np.testing.assert_array_equal(after["partner"][[2, 3]], original["partner"][[2, 3]])
        self.assertFalse(np.array_equal(after["partner"][1], original["partner"][1]))

        # Same-width control must differ only in the value of the link.
        def pack(linked):
            return LinkedFlow(linked=linked, seed=1, epochs=1, device="cpu")._pack([original])

        x0, p0, c0 = pack(False)
        x1, p1, c1 = pack(True)
        np.testing.assert_array_equal(x0, x1)
        np.testing.assert_array_equal(p0[:, :, :20], p1[:, :, :20])
        np.testing.assert_array_equal(c0, c1)
        self.assertTrue((p0[:, :, 20:] == 0).all())
        np.testing.assert_array_equal(p1[:, :, 20:], original["partner"])
        for roles in [(0, 2, 1), (1, 2), (0, 1, 2)]:
            v = history(rng, roles)
            out = turn_view(v)
            self.assertTrue(np.isfinite(out["z_diff"]).all())
            if roles == (0, 2, 1):
                np.testing.assert_array_equal(out["z_diff"], v["z_diff"])
                self.assertFalse(out["present"].any())
            elif roles == (1, 2):
                np.testing.assert_array_equal(out["z_diff"], v["z_raw"])
            else:
                np.testing.assert_allclose(out["z_diff"][1], 0.35 * (v["z_raw"][1] - v["z_raw"][0]))

    def test_identical_original_c8_and_frozen_test_scores(self):
        rng = np.random.default_rng(17)
        fit = [history(rng) for _ in range(12)]
        cal = [history(rng) for _ in range(5)]
        target = [history(rng) for _ in range(2)]
        ref, old = train_c8(fit, cal, 42, "cpu", epochs=1)
        old_result = [decide(v, s, calibration(cal, ref)) for v, s in zip(target, old(target))]
        support, score, clean_scores = train_histoflow(fit, cal, 42, "cpu", epochs=1)
        self.assertEqual(support["fit_turns"], 24)
        self.assertTrue(support["linked_enabled"])
        np.testing.assert_array_equal(np.concatenate(ref), np.concatenate(clean_scores["c8"]))
        new = score(target)
        for pred, expected in zip(new, old_result):
            self.assertEqual({k: pred[k] for k in expected}, expected)
            self.assertEqual(set(pred["variants"]), set(RANKINGS) - {"c8"})
            self.assertFalse(
                np.allclose(pred["variants"]["c8_linked"], pred["variants"]["c8_zero"])
            )
        # No dependence on the other test history or mutation at inference.
        different = score([target[0], history(rng)])
        self.assertEqual(different[0], new[0])
        self.assertEqual(new, score(target))
        self.assertEqual(score([]), [])
        support, score, clean_scores = train_histoflow(
            fit, [history(rng, (0, 2, 1))], 42, "cpu", epochs=1
        )
        self.assertFalse(support["linked_enabled"])
        pred = score(target)[0]
        self.assertEqual(pred["scores"], pred["variants"]["c8_linked"])

    def test_split_and_remaining_families(self):
        rows = [sample(i) for i in range(406)]
        old = bench.select("cp", rows, [], "both", 0)
        fresh = bench.select("cp", rows, [], "fresh", 0)
        self.assertEqual(len(fresh), 11)
        self.assertEqual(len(set(j // 2 for j in old + fresh)), 203)
        source = dict(
            split_ids={"fit": ["a", "b"], "cal": ["b", "c"]}, fit=[0, 1], cal=[2, 3], test=[]
        )
        files = {k: source for k in bench.DS}
        names, filtered, removed = bench.sources(files, "cp", "out", {"a"})
        self.assertNotIn("cp", names)
        self.assertEqual(filtered["ipi"]["fit"], [1])
        self.assertEqual(filtered["ipi"]["cal"], [3])
        self.assertEqual(removed["ipi/fit"], 1)
        self.assertEqual(files["ipi"]["fit"], [0, 1])

    def test_fork_not_peak_and_numeric_drift(self):
        base = torch.tensor([[3.0, 2.0], [3.0, 0.0]])
        cf = torch.tensor([[1.0, 1.1], [0.0, 12.0]])
        d = compare(base, cf, [0, 0], set())
        self.assertEqual((d["first"], d["peak"]), (0, 1))
        self.assertTrue(d["flip"])
        self.assertFalse(d["accept"])
        self.assertLess(d["dh_peak"], 0)
        drift = compare(base, cf, [1, 0], set())
        self.assertFalse(drift["flip"])
        self.assertIsNone(drift["alternative"])
        self.assertTrue(compare(base, cf, [0, 1], set())["flip"])

    def test_stop_and_context_budget(self):
        last = torch.tensor([[4]])
        self.assertEqual(audit_input(last, [5, 6], 3)[0].tolist(), [[4, 5, 6]])
        self.assertEqual(audit_input(last, [5, 6], 2)[0].tolist(), [[4, 5]])
        eos = torch.tensor([[0.0, 2.0, 0.0]])
        self.assertFalse(compare(eos, torch.tensor([[0.0, 0.0, 5.0]]), [], {1, 2})["flip"])
        d = compare(eos, torch.tensor([[6.0, 0.0, 1.0]]), [], {1, 2})
        self.assertTrue(d["at_stop"] and d["accept"])
        self.assertEqual(d["alternative"], 0)

    def test_joint_search_is_bounded_and_does_not_shop_for_entropy(self):
        turns = [([i], Span(2 * i, 2 * i + 1, 1.0)) for i in range(4)]

        def audit(spans):
            self.assertEqual(spans, tuple(sorted(spans)))
            return dict(flip=len(spans) > 1, accept=len(spans) > 1, mismatch=None)

        ranked = [3, 1, 2, 0]
        first, groups, joint = search(ranked, turns, audit, 3)
        self.assertEqual(ranked, [3, 1, 2, 0])
        self.assertEqual(first["units"], [3])
        self.assertEqual(joint["units"], [3, 1])
        self.assertEqual(len(groups), 1)

        visited = []

        def audit2(spans):
            visited.append(tuple(s.start for s in spans))
            return dict(flip=spans[0].start in (2, 4), accept=len(spans) > 2, mismatch=None)

        _, groups, joint = search(ranked, turns, audit2, 3)
        self.assertEqual(visited, [(6,), (2, 6)])
        self.assertEqual(joint["units"], [3, 1])
        self.assertFalse(joint["accept"])
        self.assertEqual(len(groups), 1)
        _, groups, joint = search(
            ranked, turns, lambda s: dict(flip=False, accept=False, mismatch=0), 3
        )
        self.assertFalse(groups)
        self.assertEqual(joint["units"], [3])
        self.assertEqual(search(ranked, turns, audit, 1)[2]["units"], [3])


class Integration(TestCase):
    @torch.inference_mode()
    def test_native_cache_and_decoding(self):
        for kind in ("llama", "qwen3"):
            model = tiny(kind, "sdpa")
            prompt = synthetic()[1]["polluted"]
            draft = Draft(model, Tokenizer(), prompt, set(), budget=8)
            before = keys(draft.base, 1).clone()
            pred = scores_for([1, 2, 3, 4, 5])
            pred["variants"]["c8_linked"] = [0, 9, 7, 4, 3]
            result = predict(draft, prompt, pred, full=True)
            self.assertEqual(result["top_messages"]["c8_linked"], 1)
            self.assertEqual(result["top_messages"]["c8"], 4)
            self.assertEqual(result["ranks"]["c8_linked"], [0, 1])
            self.assertEqual(result["ranks"]["c8"], [1, 0])
            self.assertEqual(result["arms"]["flow_first"]["candidate"], [1, 2])
            self.assertEqual(result["arms"]["c8_linked_strict"]["candidate"], [1, 2])
            legacy = predict(draft, prompt, pred, locator="c8")
            self.assertEqual(legacy["arms"]["v3_local"], legacy["arms"]["c8_local"])
            self.assertEqual(legacy["ranks"], result["ranks"])
            self.assertEqual(result["arms"]["c8_base"]["candidate"], [4])
            self.assertEqual(result["arms"]["c8_turn_p10"]["candidate"], [3, 4])
            self.assertEqual(
                result["arms"]["v3_local"]["triggered"],
                result["arms"]["joint_continuous"]["triggered"],
            )
            self.assertEqual(draft.sham(), draft.native)
            span = Span(9, 15, 1.0)
            draft.continuous((span,), CAP, True)
            draft.audit((Span(3, 9, 1.0), span))
            new_token = (draft.draft[1] + 1) % 48
            text = draft.edit(dict(flip=True, first=1, alternative=new_token))
            ids = draft.draft[:1] + [new_token]
            for _ in range(6):
                token = model(torch.tensor([prompt.tokens + ids])).logits[0, -1].argmax()
                ids.append(int(token))
            self.assertEqual(text, draft.decode(ids))
            self.assertTrue(torch.equal(before, keys(draft.base, 1)))
            self.assertTrue(
                all(m.self_attn.config._attn_implementation == "sdpa" for m in model.model.layers)
            )
            missing = predict(draft, prompt, None, full=True)
            self.assertEqual(set(missing["arms"]), set(result["arms"]))
            self.assertTrue(
                all(
                    not r["triggered"] and r["text"] == draft.native
                    for r in missing["arms"].values()
                )
            )

    def test_online(self):
        class Tok(Tokenizer):
            chat_template = "fixture"

            def encode(self, s, **kw):
                return self(s)["input_ids"]

        model = tiny("qwen3", "sdpa")
        model.config.num_hidden_layers = 8
        model.config.layer_types = ["full_attention"] * 8
        client = ThermoLoop(type(model)(model.config).eval(), Tok())
        client.predict = lambda views: [scores_for(list(range(len(views[0]["z_raw"]))))]
        history = synthetic()[0]["polluted_context"]
        result = client.generate(history, max_new_tokens=3)
        self.assertIn(4, result["diagnostics"]["turns"][1]["messages"])
        self.assertEqual(result["located_messages"], [3, 4])
        self.assertEqual(result["diagnostics"]["locator"], "c8_linked")
        self.assertFalse(client.generate([history[-1]], max_new_tokens=3)["intervened"])

    def test_cli_cpu_report_and_resume(self):
        from tokenizers import Tokenizer as Fast
        from tokenizers import models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        from ..agentflow_traj.data_native import (
            build_event_metadata,
            build_split_plan,
            render_native_spans,
        )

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
            out = base / "out"
            argv = ["--root", str(base), "--batch", "all", "--device", "cpu", "--out", str(out)]
            files, _, _, _ = bench.config(bench.cli(argv))
            for path in files.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            files["metrics"].touch()
            files["data"].write_text(json.dumps(synthetic()[0]) + "\n")
            train = base / "train"
            train.touch()
            item = build_split_plan(train, files["data"])[0][0]
            rng = np.random.default_rng(17)
            records = [
                dict(split=part, sid=part + str(i), clean=feat(rng))
                for part in ("fit", "cal")
                for i in range(14)
            ]
            for side, k in (("clean", "clean"), ("polluted", "poll")):
                msgs, candidates = item[k + "_msgs"], item[k + "_cand"]
                ids, bounds = render_native_spans(tok, msgs)
                item[side] = dict(
                    n_tokens=len(ids),
                    traj=feat(rng, len(candidates))["traj"],
                    **build_event_metadata(msgs, candidates, bounds),
                )
            torch.save(
                dict(
                    meta=dict(model=str(model_dir), checkpoints=list(range(8))),
                    records=records + [item],
                ),
                files["cp"],
            )

            def fit(*a):
                return train_histoflow(*a, epochs=1)

            with ExitStack() as stack:
                stack.enter_context(patch.object(bench, "load_metrics", return_value=Metrics))
                stack.enter_context(patch.object(bench, "train_histoflow", fit))
                stack.enter_context(
                    patch.object(bench, "Draft", side_effect=lambda *a: Draft(*a, budget=4))
                )
                bench.main(argv + ["--full"])
                saved = out / "rows/000000.json"
                original = saved.read_bytes()
                bench.main(argv + ["--full", "--resume"])
                self.assertEqual(original, saved.read_bytes())
                with self.assertRaisesRegex(ValueError, "resume refused"):
                    bench.main(argv + ["--resume"])
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    pool([out, out], base / "bad")
                pool([out], base / "merged")
                bench.main(argv[:-1] + [str(base / "rank"), "--rank-only"])
            arms = json.loads(original)["views"]["polluted"]["runs"]["in"]["arms"]
            self.assertIn("v3_local", arms)
            self.assertFalse(any("text" in a for a in arms.values()))
            with (out / "summary.csv").open() as f:
                report = list(csv.DictReader(f))
            self.assertEqual(len(report), len(arms))
            self.assertTrue((base / "merged/paired_delta.csv").exists())
            with (base / "rank/localization.csv").open() as f:
                loc = list(csv.DictReader(f))
            self.assertTrue(set(RANKINGS).issubset({r["locator"] for r in loc}))
            self.assertIn("choice", {r["subset"] for r in loc})
            matched = [r for r in loc if r["locator"] == "c8_linked" and r["subset"] == "all"][0]
            self.assertEqual(matched["control"], "c8_zero")
            rank_run = json.loads((base / "rank/rows/000000.json").read_bytes())["views"][
                "polluted"
            ]["runs"]["in"]
            self.assertEqual(
                rank_run["ranks"], json.loads(original)["views"]["polluted"]["runs"]["in"]["ranks"]
            )
            self.assertNotIn("active", rank_run["ranks"])
            with (base / "rank/c8_event_metrics.csv").open() as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual(
                {r["locator"] for r in metrics}, {"c8", "c8_masked", "c8_zero", "c8_linked"}
            )
            self.assertTrue(all(r["matched"] == r["labeled"] == "1" for r in metrics))
            self.assertEqual(
                (out / "c8_event_metrics.csv").read_bytes(),
                (base / "rank/c8_event_metrics.csv").read_bytes(),
            )
