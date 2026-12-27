"""Offline invariants, including an end-to-end CPU test on a random 8-layer model."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..c8_d5.test_loop import feat, synthetic
from ..d5_replay.test_d5 import Metrics, tiny
from ..agentflow_traj.data_native import (
    build_split_plan,
    render_native_spans,
    build_event_metadata,
)
from . import run, evaluate
from .build import choose, summary
from .history import example, behavior, exclusions, TAGS
from .report import paired
from .sources import stable, sha, read, write


def setUpModule():
    torch.set_num_threads(1)


def call(args, tool="lookup"):
    return dict(
        role="assistant",
        reasoning_content="never_include_thought",
        tool_calls=[dict(id="same_id", function=dict(name=tool, arguments=args))],
    )


def sample(i):
    return dict(
        tools=[dict(function=dict(name="lookup"))],
        messages=[
            dict(role="user", content=f"request {i}"),
            call(dict(id=i, qty=1)),
            dict(role="tool", content={"ok": True}),
            dict(role="assistant", content="ok"),
            dict(role="user", content="again"),
            call(dict(id=i, qty="do_not_copy_future")),
            dict(role="tool", content="secret_future_reply"),
        ],
    )


class Experiments(unittest.TestCase):
    def test_prefix_and_pairing(self):
        row = sample(3)
        x = example(row, "sid")
        text = json.dumps(x)
        for term in (
            "do_not_copy_future",
            "secret_future_reply",
            "same_id",
            "never_include_thought",
        ):
            self.assertNotIn(term, text)
        self.assertEqual(x["tag"], "partial")
        msgs = x["messages"]
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], msgs[2]["tool_call_id"])
        row["messages"][2]["tool_call_id"] = "wrong"
        self.assertIsNone(example(row, "sid"))
        row = sample(4)
        row["messages"][1]["tool_calls"] *= 2
        self.assertIsNone(example(row, "sid"))
        row = sample(5)
        row["messages"][-2] = call({}, "get_product_details")
        row["tools"].append(dict(name="get_product_details"))
        self.assertIsNone(example(row, "sid"))

    def test_apigen_exclude_even_if_reconstruction_disagrees(self):
        data = [
            dict(
                system="sys",
                tools='[{"name":"lookup"}]',
                conversations=[
                    {"from": "human", "value": "Question"},
                    {
                        "from": "function_call",
                        "value": '{"name":"lookup","arguments":{"num":2}}',
                    },
                    {"from": "observation", "value": "ok"},
                    {
                        "from": "function_call",
                        "value": '{"name":"think","arguments":{"thought":"secret"}}',
                    },
                    {"from": "observation", "value": ""},
                    {"from": "gpt", "value": "Yes"},
                    {"from": "human", "value": "Repeat"},
                    {
                        "from": "function_call",
                        "value": '{"name":"lookup","arguments":{"num":2}}',
                    },
                ],
            )
        ]
        x = example(data[0], "apigen_0000", True)
        self.assertEqual(x["tag"], "inherit")
        self.assertNotIn("secret", json.dumps(x))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "val.jsonl"
            path.write_text(
                json.dumps(
                    dict(
                        provenance=dict(seed_id=x["sid"]),
                        original_context=x["messages"],
                    )
                )
            )
            args = ({"val": path}, data, {x["sid"]: "train"})
            blocked, dialogs, _, rep = exclusions(*args)
            self.assertIn(x["sid"], blocked)
            self.assertIn(stable(["question", "repeat"]), dialogs)
            self.assertEqual(rep["val"]["reconstructed"]["train"], 1)
            data[0]["conversations"][0]["value"] = "different user"
            with self.assertRaisesRegex(ValueError, "drift"):
                exclusions(*args)

    def test_tags(self):
        d = {"a": 1, "key_id": "one"}
        for v, r, tag in [
            (d, "ok", "inherit"),
            ({"a": 2}, "ok", "overwrite"),
            (dict(d, a=2), "ok", "partial"),
            (d, '{"error":"fail"}', "retry"),
            (dict(d, key_id="two"), "ok", "entity_switch"),
        ]:
            self.assertEqual(behavior([("f", d, r)], "f", v), tag)
        self.assertEqual(behavior([("f", d, "ok")], "g", d), "other")

    def test_scarcity_and_shared_controls(self):
        records = [
            dict(
                sid=str(i),
                source="nv",
                tag="retry" if i == 0 else "partial" if i < 16 else "other",
            )
            for i in range(18)
        ]
        records.extend(
            dict(sid=str(i), source="ap", tag="other") for i in range(18, 22)
        )
        a = choose(records, 10, 2)
        self.assertEqual(a, choose(list(reversed(records)), 10, 2))
        self.assertEqual(a["e3"], a["e5"][:10])
        self.assertEqual(a["e3"], a["e3plus"][:10])
        self.assertFalse(set(a["e3plus"]) & set(a["e5"][10:]))
        self.assertIn("0", a["e6"])
        self.assertEqual(len(set(a["e6"])), 10)
        self.assertNotIn("0", choose(records, 10, 2, excluded=["0"])["e6"])
        with self.assertRaisesRegex(ValueError, "tagged"):
            choose(records, 15, 1, excluded=["0", "1"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            choose(records + [records[0]], 10, 2)

    def test_paired_denominator_and_one_family(self):
        r = paired([dict(family="a"), dict(family="a")], [1, 1], [0, 1])
        self.assertEqual(
            (r["n"], r["families"], r["delta_pp"], r["lo95"]), (2, 1, 50, None)
        )

    def test_repair_gates_no_oracle(self):
        class Stub:
            native = "native"
            cost = {}

            def legacy(self, span):
                return dict(any_flip=True, dH_pk=-0.01)

            def audit(self, spans):
                return dict(accept=False, first=1, mismatch=0, dh_first=-1.0)

            def continuous(self, spans):
                return "fixed"

        p = synthetic()[1]["polluted"]
        d = dict(index=2, fire=False, p=0.3, scores=[1, 2, 9, 5, 6])
        record = evaluate.predict(p, Stub(), {"e0": d, "e5": None})
        arms = record["arms"]
        self.assertEqual(arms["e0_strict"]["text"], "fixed")
        self.assertFalse(arms["e0_message"]["triggered"])
        self.assertFalse(arms["e0_fork"]["triggered"])
        self.assertFalse(arms["e5_strict"]["triggered"])
        self.assertEqual(record["loc"]["e0"]["selected"], [1, 2])

    def test_cli_real_c8_cpu_and_resume(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            work = root / "work"
            pool = root / "pool"
            out = root / "out"
            pool.mkdir()
            argv = [
                "--root",
                str(root),
                "--pool",
                str(pool),
                "--work",
                str(work),
                "--out",
                str(out),
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--batch",
                "all",
                "--resume",
            ]
            files, weights, _, _ = run.config(run.cli(argv))
            for p in files.values():
                p.parent.mkdir(parents=True, exist_ok=True)
            files["metrics"].touch()
            cfg = tiny(impl="sdpa").config
            cfg.num_hidden_layers = 8
            cfg.layer_types = ["full_attention"] * 8
            type(tiny())(cfg).eval().save_pretrained(weights)
            t = Tokenizer(
                models.WordLevel(
                    {"<u>": 0, "<e>": 1, "request": 2, "ok": 3}, unk_token="<u>"
                )
            )
            t.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(
                tokenizer_object=t, unk_token="<u>", eos_token="<e>"
            )
            tok.chat_template = "{% for m in messages %}{{ '<|im_start|>' + m.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '?' }}{% endif %}"
            tok.save_pretrained(weights)
            row = synthetic()[0]
            val = files["data"].with_name("val.jsonl")
            with val.open("w") as f:
                for i in range(24):
                    x = synthetic()[0]
                    x["id"] = x["provenance"]["seed_id"] = str(i)
                    x["original_context"][0]["content"] = f"uid {i}"
                    f.write(json.dumps(x) + "\n")
            files["data"].write_text(json.dumps(row) + "\n")
            items, plan = build_split_plan(val, files["data"])
            rng = np.random.default_rng(3)
            for item in items:
                for side, k in [("clean", "clean"), ("polluted", "poll")]:
                    if k + "_msgs" not in item:
                        continue
                    msgs, cands = item[k + "_msgs"], item[k + "_cand"]
                    ids, spans = render_native_spans(tok, msgs)
                    item[side] = dict(
                        n_tokens=len(ids),
                        traj=feat(rng, len(cands))["traj"],
                        **build_event_metadata(msgs, cands, spans),
                    )
            torch.save(
                dict(
                    meta=dict(
                        model=str(weights), checkpoints=list(range(8)), plan=plan
                    ),
                    records=items,
                ),
                files["cp"],
            )
            ix = []
            with (pool / "pool.jsonl").open("wb") as f:
                for i in range(20):
                    r = example(sample(i), "external_" + str(i))
                    r.update(tag=TAGS[i % 5], source="nv" if i < 16 else "ap")
                    ix.append(
                        dict(
                            sid=r["sid"],
                            tag=r["tag"],
                            source=r["source"],
                            offset=f.tell(),
                            events=4,
                            chars=120,
                            record_hash=stable(r),
                        )
                    )
                    f.write(json.dumps(r).encode() + b"\n")
            write(pool / "index.json", ix)
            write(
                pool / "manifest.json",
                dict(
                    n=10,
                    extra=2,
                    seed=1,
                    code={},
                    plan=summary(choose(ix, 10, 2, 1), ix),
                    cp=dict(val=sha(val), ood=sha(files["data"])),
                    files={p.name: sha(p) for p in pool.iterdir()},
                ),
            )
            real = evaluate.Draft

            def short(*a):
                return real(*a, budget=2)

            with (
                patch.object(run, "load_metrics", return_value=Metrics),
                patch.object(evaluate, "Draft", short),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run.main(argv + ["--audit"])
                self.assertFalse(out.exists())
                run.main(argv + ["--fit-only"])
                self.assertFalse((out / "complete.json").exists())
                run.main(argv)
                self.assertEqual(len(read(out / "detection.json")["r4"]), 6)
                self.assertEqual(len(read(out / "summary.json")["generation"]), 19)
                self.assertEqual(len(list(work.rglob("*.pt"))), 6)
                state = torch.load(
                    next(work.rglob("e5.pt")), map_location="cpu", weights_only=True
                )
                self.assertIn("flow_ema", state)
                original = sha(out / "rows" / "000000.json")
                with patch.object(run, "evaluate", side_effect=AssertionError("reran")):
                    run.main(argv)
                self.assertEqual(original, sha(out / "rows" / "000000.json"))
                with self.assertRaisesRegex(ValueError, "resume refused"):
                    run.main(argv + ["--seed", "43"])
                val.write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed CP"):
                    run.main(argv)


if __name__ == "__main__":
    unittest.main()
