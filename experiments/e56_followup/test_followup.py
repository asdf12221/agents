"""Offline protocol tests. No model downloads."""

from __future__ import annotations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from .budget import reduced, fit_flow, sample_indices, cp_indices, cp_view
from ..e56.train import extract_one
from .scores import SweetSpotFlowDetector
from .shift import compare, diagnostic, transport, align, aggregate
from .length import pad, Unsupported, FORMATS
from .repair import rankers, decode, length_group, ARMS, POLICIES
from .report import paired, holm, report, crossover
from .io import bind, cached, read


def call(name="tool"):
    return dict(
        role="assistant",
        content="",
        tool_calls=[
            dict(type="function", function=dict(name=name, arguments='{"q":"b"}'))
        ],
    )


def fixture():
    reply = dict(role="tool", content="ok")
    msgs = [call(), reply, call(), reply]
    # Different branches favor different messages of the SAME inserted turn.
    scores = dict(
        flow=[4.0, 0.0, 3.0, 0.0],
        depth=[0.0, 4.0, 3.0, 0.0],
        fused=[6.0, 6.0, 7.0, 4.0],
    )
    streams = {k: scores for k in ["e0", "e5", "e6"]}
    return msgs, streams


def fake_row(i):
    actions = {"vanilla": dict(ok=False, triggered=False, invalid=False)}
    loc = {}
    for k in ARMS:
        hit = k == "e5_depth"
        loc[k] = dict(selected=[0] if hit else [2], hit=hit)
        for p in POLICIES:
            actions[k + "_" + p] = dict(triggered=True, ok=hit, invalid=False)
    return dict(
        uid=str(i),
        family=str(i),
        matched=True,
        length=dict(group="shorter", gap=-1, near=True),
        intervention=dict(rival=2),
        polluted=dict(arms=actions, loc=loc, aligned=True),
        clean=dict(
            arms={k: dict(v, ok=True) for k, v in actions.items()}, aligned=True
        ),
    )


class Followup(unittest.TestCase):
    def test_preserve_all_cp_histories_and_smoke_includes_plain_dialogs(self):
        refs = [dict(is_tool=np.array([i not in (8, 38)])) for i in range(191)]
        self.assertEqual(cp_indices(refs, 191), list(range(191)))
        self.assertEqual(cp_indices(refs, 6), [0, 1, 2, 3, 8, 38])
        with self.assertRaises(ValueError):
            cp_indices(refs, 189)

    def test_plain_cp_prefix_must_match_r4_and_not_external_pool(self):
        user = dict(role="user", content="ask")
        assistant = dict(role="assistant", content="answer")
        data = dict(
            messages=[dict(role="system", content=""), user, assistant, user], tools=[]
        )
        raw = dict(
            n_tokens=100,
            roles=["user", "assistant"],
            traj=np.ones((2, 8, 12)),
            ctx_inv=np.eye(2, 6),
            all_peers=[[1], [0]],
            same_role_peers=[[], []],
        )
        ext = unittest.mock.Mock()
        ext.extract_view_record.return_value = raw
        length, view = cp_view(ext, data, raw)
        self.assertEqual(length, 100)
        self.assertEqual(view["z_raw"].shape, (2, 8, 10))
        self.assertFalse(view["is_tool"].any())
        with self.assertRaisesRegex(ValueError, "incomplete training prefix"):
            extract_one(ext, data)
        with self.assertRaisesRegex(ValueError, "receipt positions"):
            cp_view(ext, data, dict(roles=["user", "tool"]))
        with self.assertRaisesRegex(ValueError, "event roles"):
            cp_view(ext, data, dict(roles=["assistant", "user"]))
        with self.assertRaisesRegex(ValueError, "Incomplete CP"):
            cp_view(ext, dict(data, messages=[user, user]), raw)

    def test_cp_tool_extraction_matches_previous_code(self):
        msgs, _ = fixture()
        data = dict(
            messages=[dict(role="system", content="x")]
            + msgs[:2]
            + [dict(role="user", content="ask")],
            tools=[dict(type="function", function=dict(name="tool"))],
        )
        raw = dict(
            n_tokens=123,
            roles=["assistant", "tool"],
            traj=np.ones((2, 8, 12)),
            ctx_inv=np.eye(4, 6)[[1, 2]],
            all_peers=[[1], [0]],
            same_role_peers=[[], []],
        )
        ext = unittest.mock.Mock()
        ext.extract_view_record.return_value = raw
        length, view = cp_view(ext, data, raw)
        expected, original = extract_one(ext, data)
        self.assertEqual(length, expected)
        self.assertEqual(
            ext.extract_view_record.call_args_list[0],
            ext.extract_view_record.call_args_list[1],
        )
        for key in original:
            np.testing.assert_array_equal(view[key], original[key])

    def test_blind_ranking_and_late_pooling(self):
        msgs, s = fixture()

        def picks(lens):
            return rankers(msgs, list(range(4)), [[0, 1], [2, 3]], lens, s)

        first = picks([5, 2, 11, 3])
        second = picks([11, 2, 5, 3])
        self.assertEqual(
            [first[k] for k in ("e5_depth", "e0_flow", "e5", "e5_turn")], [0, 0, 1, 0]
        )
        self.assertEqual((first["long_call"], second["long_call"]), (1, 0))
        self.assertEqual(first["e5_turn"], second["e5_turn"])
        self.assertTrue(
            all(v is None for v in rankers(msgs, [], [], [], None).values())
        )

    def test_one_decode_per_distinct_turn_and_policy(self):
        msgs, s = fixture()
        prompt = SimpleNamespace(
            messages=msgs, events=list(range(4)), token_match=True, boundary_changes=0
        )
        draft = unittest.mock.Mock(native="draft", cost={})
        draft.legacy.return_value = dict(any_flip=True, dH_pk=0)
        draft.audit.return_value = dict(
            first=0, mismatch=None, dh_first=0.5, accept=False
        )
        draft.continuous.side_effect = lambda spans: str(spans[0])
        with patch(
            "experiments.e56_followup.repair.get_atomic_candidate_turns",
            return_value=[([0, 1], "a"), ([2, 3], "b")],
        ):
            result = decode(prompt, draft, [5, 2, 8, 3], s)
        self.assertEqual(draft.continuous.call_count, 2)
        self.assertEqual(result["arms"]["e5_depth_strict"], ("a", True))
        self.assertEqual(result["arms"]["e5_fork"], ("draft", False))
        draft.edit.assert_not_called()

    def test_exact_and_paired(self):
        v = paired(["a", "a", "b"], [1, 1, -1])
        self.assertEqual((v["n"], v["delta_pp"]), (2, 0))
        a, b = paired(list("abcde"), [1] * 5), paired(["f"], [-1])
        holm([a, b])
        self.assertEqual((a["p_exact"], a["p_holm"], b["p_holm"]), (0.0625, 0.125, 1.0))
        self.assertIsNone(paired([], [])["delta_pp"])

    def test_report_and_crossover(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report([fake_row(2), fake_row(3)], out, "fresh")
            self.assertEqual(read(out / "summary.json")["induced"], 2)
            with self.assertRaises(ValueError):
                report([fake_row(2), fake_row(2)], out, "check")
            blocks = {i: {k: fake_row(i) for k in FORMATS} for i in range(3)}
            crossover(blocks, out)
            self.assertIn("followed_longer", (out / "crossover.csv").read_text())
            blocks[1].pop("equal")
            with self.assertRaises(ValueError):
                crossover(blocks, out)

    def test_pair_denominators(self):
        msgs, _ = fixture()
        user = dict(role="user", content="q")
        record = dict(
            polluted_context=msgs + [user],
            original_context=msgs[2:] + [user],
            source_span=dict(rule_params=dict(insert_idx=0, injection_len=2)),
        )
        cache = dict(
            sid="abc",
            positive=[0, 1],
            polluted=dict(raw_lengths=[10, 10, 11, 20]),
            clean=dict(raw_lengths=[11, 20]),
        )
        info = align(record, cache)
        self.assertIn("call_near", info["pairs"])
        self.assertNotIn("both_near", info["pairs"])
        d = diagnostic(info, [1, 2, 9, 3], [5, 1])["all"]
        self.assertEqual(
            [d[k] for k in ("win", "beat_clean", "old_rises", "retained_top")],
            [0, 1, 1, 1],
        )
        self.assertEqual(compare(4, 4), 0.5)
        self.assertEqual(
            length_group(
                {0: dict(tokens=12, tool="x"), 2: dict(tokens=15, tool="x")}, [0]
            )["near"],
            True,
        )

    def test_aggregate_seeds_and_sign(self):
        rows = [
            dict(
                kind="budget",
                split="fresh",
                stratum="all",
                mode="depth",
                family=f,
                seed=seed,
                arm=arm,
                win=float(arm == "cp"),
                n_pairs=2,
            )
            for f in ("a", "b")
            for seed in (42, 43)
            for arm in ("cp", "e6")
        ]
        with TemporaryDirectory() as tmp:
            import csv

            out = Path(tmp)
            aggregate(rows, out)
            with (out / "receipt_differences.csv").open() as f:
                r = next(csv.DictReader(f))
            self.assertEqual(
                [r[k] for k in ("n", "pairs", "delta_pp")], ["2", "4", "-100.0"]
            )
            with self.assertRaises(ValueError):
                aggregate(rows[:-1], out)

    def test_whitespace_only(self):
        def tok(texts, **_):
            return {"input_ids": [list(t) for t in texts]}

        raw = '{"x":"a}","y":2}'
        changed = pad(tok, raw, 10)
        self.assertEqual(json.loads(changed), json.loads(raw))
        self.assertEqual(len(changed) - len(raw), 10)
        for unsafe in ['{"x":1,"x":2}', "[]", "abc"]:
            with self.assertRaises(Unsupported):
                pad(tok, unsafe, 6)

    def test_template_keeps_parameter_named_description(self):
        history = [dict(role="system", content="x"), call()]
        tools = [
            dict(
                description="long",
                properties={"description": dict(description="desc", type="string")},
            )
        ]
        v = reduced(history, tools, "cp_both")
        self.assertEqual(
            v["tools"], [dict(properties={"description": dict(type="string")})]
        )
        self.assertEqual(v["messages"][1:], history[1:])
        self.assertEqual(history[0]["content"], "x")

    def test_frozen_transform_and_sample_budget(self):
        a, b = (
            SimpleNamespace(stats={"x": (np.array([i]), np.array([i + 1]))})
            for i in (1, 2)
        )
        v = transport(a, b, "center")
        self.assertEqual([float(t[0]) for t in v.stats["x"]], [2.0, 2.0])
        self.assertEqual(a.stats["x"][0][0], 1.0)
        gen = torch.Generator().manual_seed(7)
        p = sample_indices(3, 8, gen).tolist()
        self.assertEqual(sorted(p[:3]), [0, 1, 2])
        self.assertEqual(len(p), 8)

    def test_budget_matches_original_when_budget_equals_pack(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(4)
        v = {
            k: rng.normal(size=(7, 8, 10)).astype("float32")
            for k in ("z_diff", "p_med", "p_mad")
        }
        v["c_inv"] = rng.normal(size=(7, 5)).astype("float32")
        ref = SweetSpotFlowDetector(epochs=1, seed=42, device="cpu")
        ref.fit([v])
        got = fit_flow([v], 42, "cpu", 1, 7)
        for x, y in zip(ref.ema.parameters(), got.ema.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_restart(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            sig = bind(out, {"ids": ["a"]})
            p = out / "r.json"
            self.assertEqual(cached(p, sig, lambda: 1), 1)
            self.assertEqual(cached(p, sig, lambda: 2), 1)
            with self.assertRaises(ValueError):
                bind(out, {"ids": ["b"]})
            with self.assertRaises(ValueError):
                cached(p, "tampered", lambda: 3)
