"""Run python -m unittest dynamics.test_dynamics. Optional tiny integration via --tiny."""

import argparse
import itertools
import unittest

import numpy as np

from dynamics.probes import evaluate, history_features
from dynamics.report import check, coordinates, edit_stats, summarize, trace_stats


def fake(i, part="trace"):
    rows = []
    for d, s, a, o, v, q in itertools.product((0, 3), (1, 2), (0, 1), (1, -1), (1, -1), (1, -1)):
        if part == "edit" and (a != i // 2 % 2 or v != (1, -1)[i // 4 % 2]):
            continue
        for c in ("none", "rewire") if d and part == "trace" else ("none",):
            g, f = ("1", "2") if v * q > 0 else ("2", "1")
            correct = o * q < 0
            rows.append(
                dict(
                    family=i,
                    d=d,
                    slot=s,
                    alt=a,
                    o=o,
                    v=v,
                    q=q,
                    cue=c,
                    history=str((i, s, a, o, v)),
                    gold=g,
                    foil=f,
                    source="A" if q > 0 else "B",
                    prompt_sha=str((i, len(rows))),
                    choice="correct" if correct else "foil",
                    prefix_match=True,
                    emitted=g if correct else f,
                    margin=[-q * o] * 3 + [1 if d == 0 and s == 1 else -q * o] * 3,
                )
            )
    return rows


class Dynamics(unittest.TestCase):
    def test_control(self):
        x, y = np.arange(-3, 4), np.arange(3, -4, -1) + 1
        b, r, c = coordinates(x, y)
        np.testing.assert_array_equal(c, np.minimum(x, y))
        np.testing.assert_array_equal(b - r, x)
        np.testing.assert_array_equal(b + r, y)
        rows = fake(0)
        check(rows, 0, "trace")
        self.assertEqual(trace_stats(rows, dict(pivot=3, layers=6))["H1/control_change"], 1)
        with self.assertRaises(ValueError):
            check(rows[:-1] + rows[:1], 0, "trace")
        rows[0]["gold"] = "7"
        with self.assertRaises(ValueError):
            check(rows, 0, "trace")

    def test_edit_sign_and_damage(self):
        rows = fake(0, "edit")
        check(rows, 0, "edit")
        for r in rows:
            r.update(base=1, eligible=True, replay_mismatch=False, edits={})
            for j, k, t in itertools.product((2, 3, 4, 5), ("target", "other", "random"), (1, -1)):
                flip = j == 3 and k == "target"
                r["edits"][f"{j}/{k}/{t}"] = dict(
                    active=True,
                    kl=0.0,
                    margin=-1 if flip else 1,
                    choice=("foil" if r["choice"] == "correct" else "correct")
                    if flip
                    else r["choice"],
                )
        z = edit_stats(rows, dict(pivot=3, edits=[2, 3, 4, 5]))
        self.assertEqual(z["H3/sensitivity_drop"], 1)
        self.assertEqual(z["H3/random/rescue_drop"], 0.5)
        self.assertEqual(z["H3/random/damage_drop"], 0.5)

    def test_held_out_and_no_future(self):
        rows = sum([fake(i) for i in range(8)], [])
        h = np.random.default_rng(6).normal(size=(len(rows), 6, 8))
        f = [{} for _ in range(8)]
        pred = evaluate(rows, h, 3, f)
        self.assertEqual(set(r["family"] for r in pred), set(range(4, 8)))
        self.assertTrue(all(not r for r in f[:4]))
        self.assertEqual(summarize(f)["H2/divergence"]["families"], 4)
        h[:, 3:] += 1000
        for r in rows:
            r["margin"][3:] = [-1000] * 3
            if r["family"] >= 4:
                r["choice"] = "invalid"
        other = evaluate(rows, h, 3, [{} for _ in range(8)])
        for a, b in zip(pred, other):
            for k in ("static", "dynamic", "unordered", "pooled", "shifted"):
                self.assertEqual(a.get(k), b.get(k))
        self.assertEqual(len(pred), 384)

    def test_order(self):
        h = np.array([[[1], [4], [2], [7], [0]]])
        now, vel, _ = history_features(h, h[:, :, 0], 3)
        np.testing.assert_array_equal(now[0], [[7]])
        np.testing.assert_array_equal(vel[0], [[3, -2, 5]])


def tiny(model_path):
    """Force a syntactically valid prefix/suffix on tiny random weights to exercise replay."""
    import run_dynamics  # noqa: F401
    import torch
    from transformers import AutoTokenizer
    from binding_screen import model_for
    from pollution_run import Context, groups
    from dynamics.collect import edit, inputs

    tok = AutoTokenizer.from_pretrained(model_path)
    args = argparse.Namespace(part="edit", seed=843100, style="native", gap=6, limit=80, chunk=512)
    rows = inputs(tok, args, 0)
    cut, blocks = groups(rows)
    row = blocks[0][0]
    model = model_for(model_path, "cpu")
    ctx = Context(model, tok, args)
    tokens = ctx.code + tok.encode(
        row[0]["gold"] + '", "flag": "0", "mark": "0"}}\n</tool_call>', add_special_tokens=False
    )
    tokens.append(tok.eos_token_id)

    def force(_module, _args, out):
        idx = out.past_key_values.get_seq_length() - len(row[1])
        if 0 <= idx < len(tokens):
            out.logits[0, -1, tokens[idx]] = 1000

    with torch.inference_mode():
        ctx.start(row[1], cut)
        handle = model.register_forward_hook(force)
        try:
            r = edit(ctx, row, [2], 0.01)
        finally:
            handle.remove()
        assert r["eligible"] and r["choice"] == "correct"
        assert len(r["edits"]) == 6
        for arm in r["edits"].values():
            assert arm["tokens"] == tokens[:-1] and arm["active"]
        assert not ctx.blocks[2].self_attn._forward_hooks
    print("PASS scripted greedy replay and six perturbations, tiny model only")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", required=True)
    tiny(p.parse_args().tiny)
