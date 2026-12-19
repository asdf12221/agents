"""Offline falsification / smoke tests. Uses a random tiny Qwen3 when --tiny is set."""

import tempfile
from argparse import ArgumentParser, Namespace
from itertools import product
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from binding_screen import greedy
from discovery_carry import kv
from pollution_design import batch, family, receipt
from pollution_external import correct
from pollution_intervene import donor_index, phase_swap, write_delta
from pollution_probe import folds
from pollution_probe import run as probes
from pollution_report import behavior, estimates, intervention, report
from pollution_run import Context, checkpoint, groups, run_family, settings
from pollution_transfer import cases, predict, scores

PARTS = "core cue rival order trace patch write rope".split()


def test_design():
    for i in range(6):
        for part in PARTS:
            rows = []
            history = {}
            for m, r in family(130901, i, 6, part):
                d, q, o = m["d"], m["q"], m["o"]
                key = (m["v"], o, m["layout"], m["mode"], q if part == "rival" else 0)
                h = r["messages"][:-1]
                assert history.setdefault(key, h) == h
                if part == "rival":
                    assert (
                        m["rival"]
                        == dict(conflict=m["foil"], agree=m["gold"], swap=r["third"], missing="0")[
                            m["mode"]
                        ]
                    )
                for j in range(3, len(h) - 1, 3):
                    assert h[j - 1]["tool_calls"][0]["id"] == h[j]["tool_call_id"]
                    args = h[j - 1]["tool_calls"][0]["function"]["arguments"]
                    assert all(receipt(r, j)[k] == v for k, v in args.items())
                s = 5 if d == 0 or m["cue"] == "truth" else 1
                rows.append(
                    dict(
                        m,
                        margin=s - 2 * q * o,
                        choice="correct" if s > 2 * q * o else "foil",
                        gold_lp=0,
                        foil_lp=2 * q * o - s,
                        third_lp=0,
                    )
                )
            if part in ("core", "cue", "order", "rival"):
                b = behavior(rows, part)
                if part == "core":
                    assert b["binding_0_minus_3"] == 4 and b["recency_0_minus_3"] == 0
                    assert b["transition/both_to_late"] == 1 and b["transition/early_lost"] == 1
                if part == "cue":
                    assert b["d3/truth_minus_neutral/binding"] == 4 and b["d3/paired/repair"] == 0.5
                if part == "order":
                    assert b["d0/back_minus_front/recency"] == 0
                    assert b["d0/first_minus_second/early"] == 0
                    for q, o in product((1, -1), repeat=2):
                        f, bk = [history[1, o, k, "base", 0] for k in ("front", "back")]
                        assert f[1:-10] == bk[10:-1]
                if part == "rival":
                    for r in rows:
                        r["choice"] = "foil" if r["mode"] == "conflict" else "correct"
                    v = behavior(rows, part)
                    for metric in ("exact_loss", "induced_foil", "net_foil_path", "damage"):
                        assert v["d0/conflict_vs_agree/" + metric] == 1
    assert predict("K-1234\nMore", ["K-1234"]) == dict(pred=-1, leading=0)
    assert predict("K-12345", ["K-1234"]) == dict(pred=-1, leading=-1)
    for sources in (3, 5):
        transfer = list(cases(441, 7, sources))
        assert len({r["text"] for r in transfer}) == 4 * sources * sources
        for r in transfer:
            r.update(predict(r["choices"][-1], r["choices"]))
        metrics = scores(transfer, sources)
        assert metrics["records/d0/exact"] == 1 / sources
        assert metrics["prose/d3/last_minus_first"] == 1
        assert metrics["records/d0/all_requests"] == 0
    for a, b in folds(np.repeat(np.arange(9), 4)):
        assert not set(np.flatnonzero(a) // 4) & set(np.flatnonzero(b) // 4)
    assert estimates([{"t": 0}, {"t": 2}])["t"]["mean"] == 1
    assert correct(
        '<tool_call>{"name":"t","arguments":{}}</tool_call>', dict(tool_name="t", arguments={})
    )
    assert not correct(
        '<tool_call>{"name":"t","name":"t","arguments":{}}</tool_call>',
        dict(tool_name="t", arguments={}),
    )
    for q, v, o in product((1, -1), repeat=3):
        edits = {}
        for a, b, c in product((1, -1), repeat=3):
            x, y, z = donor_index(q, v, o, a, b, c)
            assert (x * q, (x * y) * (q * v), (x * z) * (q * o)) == (a, b, c)
            key = "".join("+" if t == 1 else "-" for t in (a, b, c))
            edits["L1/key/" + key] = dict(delta=2 * a + 3 * b + 5 * c, norm=1)
        edits["L1/key/noise"] = dict(delta=0.1, norm=1)
        effect = intervention([dict(d=3, edits=edits)], "patch")
        assert [effect["d3/L1/key/" + k + "_contrast"] for k in ("source", "digit", "slot")] == [2, 3, 5]
    print("PASS design, triplets, margins, paired contrasts, probes, parse, donor attribution")


@torch.inference_mode()
def tiny(tok, style):
    torch.manual_seed(41)
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=8192,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    with tempfile.TemporaryDirectory() as root:
        for part in PARTS:
            args = settings(
                Namespace(
                    part=part,
                    n=4 if part == "trace" else 1,
                    style=style,
                    heads="0",
                    layers="",
                    head_layers="",
                    limit=2,
                    chunk=512,
                    free_layer=None,
                    width=16,
                    gap=2,
                    factor=2.0,
                ),
                cfg,
            )
            path = Path(root) / part
            path.mkdir()
            checkpoint(path / "manifest.json", dict(settings=dict(vars(args), audit=False)))
            ctx = Context(model, tok, args)
            for i in range(args.n):
                rows = batch(tok, 130901, i, 2, part, style)
                if part == "core":
                    cut, _ = groups(rows)
                    ids = rows[0][1]
                    ctx.start(ids, cut)
                    tail = ids[cut:]
                    logits = ctx.forward(tail).logits[0, -1]
                    full = model(torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1]
                    torch.testing.assert_close(logits, full, atol=2e-5, rtol=1e-4)
                    assert ctx.generate(tail, rows[0][-1])["tokens"] == greedy(
                        model, ids, 2, ctx.eos, 512
                    )
                    old = kv(ctx.cache, 0)[0][..., :cut, :].clone()
                    events = rows[0][2]
                    with phase_swap(ctx, events[:2], [0]):
                        assert not torch.equal(old, kv(ctx.cache, 0)[0][..., :cut, :])
                        ctx.forward(tail)
                    assert torch.equal(old, kv(ctx.cache, 0)[0][..., :cut, :])
                    out = ctx.forward(tail, output_attentions=True)
                    mod = ctx.blocks[0].self_attn
                    x = (mod, out.attentions[0], kv(ctx.cache, 0)[1], events[:2], 0.5)
                    torch.testing.assert_close(write_delta(*x), write_delta(*x, 0) + write_delta(*x, 1))
                records, features = run_family(ctx, rows)
                checkpoint(path / f"{i:05d}.json", records)
                if features:
                    np.save(path / f"{i:05d}.npy", np.stack(features))
            report(path)
            if part == "trace":
                probes(path)
            if part == "patch":
                assert all(not m._forward_hooks for m in ctx.blocks)
                for r in records:
                    assert len(r["edits"]) == len(args.layers) * 4 * 9 * (1 + int(r["d"] == 3))
                    if r["d"] == 3:
                        for site in ("selector", "prompt", "key", "value"):
                            for j in args.layers:
                                assert abs(r["edits"][f"from3/L{j}/{site}/+++"]["delta"]) < 1e-5
    print("PASS all arms, shared cache, greedy replay, RoPE restoration, head additivity, reports")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("model", nargs="?")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--style", choices=["native", "plain"], default="native")
    a = p.parse_args()
    test_design()
    if a.model:
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        if a.tiny:
            tiny(tok, a.style)
        else:
            for part in ("core", "cue", "order", "rival", "trace"):
                batch(tok, 130901, 0, 6, part, a.style)
            print("PASS matched token lengths and inventories", a.style)
