"""Offline physics and protocol checks, including the actual Qwen3 and Llama attention code."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer as Fast, models, pre_tokenizers

from ..d5_replay.cache import keys
from ..d5_gt_audit import analyze, check_scores, contrast
from ..d5_replay.protocol import fingerprint
from ..d5_replay.test_d5 import Metrics, Tokenizer, sample, tiny
from .design import AGE, ALL, Prompt, prepare_input
from .engine import Repair
from .mass import Bank, attend, log_shift, observe, offset, values
from .report import load_rows, report
from .run import arguments, main
from .window import causal_mask, replay, schedules, write_change


def setUpModule():
    torch.set_num_threads(1)


def example():
    return Prompt(tuple(range(19)), 3, 7)


def explicit(q, k, v, scale, mask):
    repeat = q.shape[1] // k.shape[1]
    z = (q @ k.repeat_interleave(repeat, 1).transpose(-1, -2)) * scale + mask
    return (z.softmax(-1) @ v.repeat_interleave(repeat, 1)).transpose(1, 2)


class Physics(unittest.TestCase):
    @torch.inference_mode()
    def test_mass_factorization_and_live_operator(self):
        model = tiny("qwen3", "sdpa")
        prompt = example()
        base = model(torch.arange(18)[None], use_cache=True).past_key_values
        bank = Bank(base, prompt, 1, model.config.rope_theta)
        attn = model.model.layers[2].self_attn
        q = torch.randn(1, 4, 5, 8)
        k, v = keys(base, 2), values(base, 2)
        rotated = k.clone()
        rotated[:, :, bank.span] = bank.fixed[2]
        mask = causal_mask(torch.arange(13, 18), 18, q.dtype)
        def logits(key):
            return q @ key.repeat_interleave(2, 1).transpose(-1, -2) * attn.scaling + mask
        a, b = logits(k), logits(rotated)
        old, aged = [t.softmax(-1)[..., bank.span] for t in (a, b)]
        delta = log_shift(q, bank.source(2), bank.fixed[2], attn.scaling)
        self.assertTrue(bool((delta > 0).any() and (delta < 0).any()))
        for mode in ("mass", "shape", "guard", "phase_guard", "mean_guard"):
            use_phase = mode in ("shape", "phase_guard")
            z = (b if use_phase else a).clone()
            z[..., bank.span] += offset(mode, delta)
            block = z.softmax(-1)[..., bank.span]
            target = aged if use_phase else old
            torch.testing.assert_close(block/block.sum(-1, True), target/target.sum(-1, True))
            if mode != "mean_guard":
                ref = {"mass": aged.sum(-1), "shape": old.sum(-1)}.get(
                    mode, torch.minimum(aged.sum(-1), old.sum(-1)))
                torch.testing.assert_close(block.sum(-1), ref, atol=1e-6, rtol=1e-5)
            else:
                self.assertTrue(bool((block.sum(-1) <= old.sum(-1)+1e-6).all()))
            # Check the actual chunked operator, including unmodified background and causality.
            got = attend(attn, q, rotated if use_phase else k, v, mask, bank, mode, 2,
                         {"scaling": attn.scaling})[0]
            expected = (z.softmax(-1) @ v.repeat_interleave(2, 1)).transpose(1, 2)
            torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
        got = attend(attn, q, k, v, mask, bank, "hard", 3, {"scaling": attn.scaling})[0]
        mask = mask.clone()
        mask[..., bank.span] = -torch.inf
        torch.testing.assert_close(got, explicit(q, k, v, attn.scaling, mask))

    @torch.inference_mode()
    def test_write_change_matches_counterfactual_attention(self):
        model = tiny("llama", "sdpa")
        prompt = example()
        base = model(torch.arange(18)[None], use_cache=True).past_key_values
        bank = Bank(base, prompt, 1, model.config.rope_theta)
        m = model.model.layers[1].self_attn
        q = torch.randn(1, 4, 18, 8)
        k, v = keys(base, 1), values(base, 1)
        alt = k.clone()
        alt[:, :, bank.span] = bank.fixed[1]
        mask = causal_mask(torch.arange(18), 18, q.dtype)
        expected = [m.o_proj(explicit(q, key, v, m.scaling, mask).flatten(2)) for key in (k, alt)]
        target = (expected[0] - expected[1]).norm(dim=-1)[0, prompt.end:]
        measured = write_change(m, q, k, v, prompt, model.config.rope_theta, 3)
        torch.testing.assert_close(target, measured, atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_sparse_vs_native_and_cache_isolation(self):
        for kind in ("qwen3", "llama"):
            model = tiny(kind, "sdpa")
            prefix, prompt = torch.arange(18)[None], example()
            base = model(prefix, use_cache=True).past_key_values
            snapshot = deepcopy(base)
            bank = Bank(base, prompt, 1, model.config.rope_theta)
            phase = ("phase", AGE)
            work, native, sham = deepcopy(base), deepcopy(base), deepcopy(base)
            bank.apply(work, phase)
            bank.apply(native, phase)
            native.crop(10)
            native = model(prefix[:, 10:], past_key_values=native, use_cache=True).past_key_values
            replay(model, prefix, work, bank, tuple(range(10, 18)), "phase", 7)
            replay(model, prefix, sham, bank, (8, 9, 15, 17), "zero", 7)
            for i in range(3):
                for accessor in (keys, values):
                    torch.testing.assert_close(accessor(work, i), accessor(native, i), atol=3e-6, rtol=1e-4)
                    torch.testing.assert_close(accessor(sham, i), accessor(base, i), atol=3e-6, rtol=1e-4)
                    self.assertTrue(torch.equal(accessor(base, i), accessor(snapshot, i)))
            bank.apply(work, ("zero", 0))
            for i in range(3):
                self.assertTrue(torch.equal(keys(work, i)[:, :, :10], keys(base, i)[:, :, :10]))
                for accessor in (keys, values):
                    torch.testing.assert_close(accessor(work, i)[:, :, 10:], accessor(native, i)[:, :, 10:],
                                               atol=3e-6, rtol=1e-4)
            self.assertFalse(torch.equal(keys(work, 2)[:, :, 10:], keys(base, 2)[:, :, 10:]))

    @torch.inference_mode()
    def test_sparse_no_future_and_untouched_gap(self):
        model = tiny(impl="sdpa")
        prefix, prompt = torch.arange(18)[None], example()
        base = model(prefix, use_cache=True).past_key_values
        bank = Bank(base, prompt, 1, model.config.rope_theta)
        for mode in ("phase", "guard"):
            left, right = deepcopy(base), deepcopy(base)
            bank.apply(left, (mode, AGE))
            bank.apply(right, (mode, AGE))
            # A changed, skipped token at 13 must not affect earlier positions 8 and 10.
            for i in range(3):
                values(right, i)[:, :, 13].add_(10.)
            for work in (left, right):
                replay(model, prefix, work, bank, (8, 10, 16), mode, 2)
            for i in range(3):
                for access in (keys, values):
                    self.assertTrue(torch.equal(access(left, i)[:, :, 8:11], access(right, i)[:, :, 8:11]))
                    self.assertTrue(torch.equal(access(left, i)[:, :, 11:16], access(base, i)[:, :, 11:16]))
            self.assertFalse(torch.equal(keys(left, 2)[:, :, 16], keys(right, 2)[:, :, 16]))
            with self.assertRaises(ValueError):
                replay(model, prefix, left, bank, (6, 8), mode, 2)

    def test_dispatch_cleanup(self):
        layers = tiny(impl="sdpa").model.layers
        cfg = layers[0].self_attn.config
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            with observe(layers, lambda *a, **kw: None):
                self.assertEqual(cfg._attn_implementation, "sdpa")
                raise RuntimeError("test exception")
        self.assertTrue(all(layer.self_attn.config is cfg for layer in layers))


class Protocol(unittest.TestCase):
    def test_exact_discordance_counts_repeated_tasks(self):
        def row(i):
            return dict(family=str(i), arms={name: {"eval": {"behavior_correct": correct}}
                                            for name, correct in (("a", i < 4), ("b", i == 4))})
        rows = [row(i) for i in range(6)]
        c = contrast(rows, "a", "b")
        self.assertEqual((c["wins"], c["losses"], c["ties"]), (4, 1, 1))
        self.assertEqual(c["delta_pp"], 50)
        self.assertEqual(c["two_sided_exact_unadjusted"], 0.375)
        rows[0]["family"] = rows[1]["family"]
        self.assertIsNone(contrast(rows, "a", "b")["two_sided_exact_unadjusted"])

    def test_schedule_budget_and_score_independence(self):
        prompt = example()
        w = torch.tensor([3., 0., 2., 0., 0., 0., 1., 0., 0., 0., 0.])
        r = torch.tensor([0., 4., 1., 3., 0., 0., 4., 0., 0., 0., 0.])
        s = schedules(prompt, 4, w, r)
        for name, indices in s.items():
            self.assertEqual(len(set(indices)), {"none": 0, "full": 11}.get(name, 4))
            self.assertEqual(indices, tuple(sorted(indices)))
        self.assertEqual(s["path"], (9, 13, 16, 17))
        self.assertEqual(s["write"], (7, 9, 16, 17))
        self.assertEqual(s["read"], (8, 13, 16, 17))
        self.assertEqual(schedules(prompt, 4, w * 0, r)["path"], s["tail"])
        self.assertEqual(schedules(prompt, 20)["path"], s["full"])
        self.assertEqual(schedules(replace(prompt, end=18), 2)["split"], ())

    def test_gt_is_only_intervention_input(self):
        row = sample(0)
        tok = Tokenizer()
        row["polluted_context"][1:1] = row["polluted_context"][1:3]
        row["source_span"]["rule_params"]["injection_len"] = 4
        p, removed = prepare_input(tok, row)
        self.assertEqual(p.tokens[:p.start]+p.tokens[p.end:], removed)
        other = dict(row, gold_action={"decision": "ANSWER"}, id="changed", pollution_type="changed")
        self.assertEqual((p, removed), prepare_input(tok, other))
        with self.assertRaisesRegex(ValueError, "clean pair"):
            prepare_input(tok, dict(other, original_context=[]))
        with self.assertRaisesRegex(ValueError, "invalid event"):
            prepare_input(tok, dict(row, source_span={}))
        with self.assertRaises(ValueError):
            replace(p, end=len(p.tokens)).validate()

    @torch.inference_mode()
    def test_greedy_matches_native_and_short_tail_collapse(self):
        args = arguments(["--out", ".", "--suite", "all", "--max-new-tokens", "4"])
        model = tiny(impl="sdpa")
        prompt = example()
        engine = Repair(model, Tokenizer(), args)
        outputs, probe = engine.run(prompt)
        h = (len(engine.layers)-engine.first)*model.config.num_attention_heads
        self.assertEqual(probe["guard"]["replay"]["head_queries"], prompt.suffix*h)
        self.assertEqual(probe["guard"]["last_prompt"]["head_queries"], h)
        inp = torch.tensor([prompt.tokens])
        seq = model.generate(inp, attention_mask=torch.ones_like(inp), do_sample=False, max_new_tokens=4,
                             eos_token_id=47, pad_token_id=47)
        generated = seq[0, len(prompt.tokens):].tolist()
        self.assertEqual(outputs["vanilla"]["token_hash"], fingerprint([t for t in generated if t != 47]))
        self.assertEqual(outputs["path"]["reused"], "tail")
        self.assertEqual(outputs["path_sham"]["reused"], "sham")
        self.assertEqual(outputs["full"]["reused"], "tail")
        self.assertEqual(outputs["tail"]["token_hash"], outputs["native_tail"]["token_hash"])

    def test_cli_resume_and_merge(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            model_dir, root = base / "model", base / "out"
            tiny(impl="sdpa").save_pretrained(model_dir)
            tokenizer = Fast(models.WordLevel({"<unk>": 0, "<eos>": 1, "q": 2}, unk_token="<unk>"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
            tok.chat_template = ("{% for m in messages %}{{ '<|im_start|>' + m.content + "
                                 "'<|im_end|>\\n' }}{% endfor %}{{ '?' }}")
            tok.save_pretrained(model_dir)
            fixture = base / "training/eval/lib_pollute_metrics.py"
            fixture.parent.mkdir(parents=True)
            fixture.touch()
            data = base / "test.jsonl"
            data.write_text("".join(json.dumps(sample(i))+"\n" for i in range(4)), encoding="utf8")
            argv = ["--model", str(model_dir), "--out", str(root), "--repo-root", str(base),
                    "--data", str(data), "--pilot", "0", "--shards", "2", "--suite", "all",
                    "--dtype", "float32", "--device", "cpu", "--max-new-tokens", "2", "--budget", "3"]
            with patch("experiments.d5_gt.run.load_metrics", return_value=Metrics):
                main(argv)
                with self.assertRaisesRegex(ValueError, "missing shards"):
                    load_rows(root)
                record = root / "shard-000/row-000000.json"
                old = record.read_bytes()
                (root / "shard-000/row-000002.json").unlink()
                main(argv + ["--resume"])
                self.assertEqual(old, record.read_bytes())
                with self.assertRaisesRegex(ValueError, "changed inputs"):
                    main(argv + ["--resume", "--tau", "0.89"])
                main(argv + ["--rank", "1"])
            out = report(root)
            self.assertEqual((out["overall"]["n"], out["overall"]["families"]), (4, 2))
            self.assertEqual(len(out["overall"]["arms"]), len(ALL))
            self.assertEqual(out["overall"]["induced"], 0)
            self.assertIsNone(out["overall"]["arms"]["guard"]["induced_recovery"])
            self.assertNotIn("bundle", out["config"])
            _, checked = load_rows(root)
            truth = [sample(i) for i in range(4)]
            n = check_scores(checked, truth, tok, Metrics, out["config"])
            self.assertEqual(n, len(ALL)*4)
            self.assertEqual(analyze(checked, 3)["baseline_split"]["both_wrong"]["n"], 4)
            checked[0]["arms"]["guard"]["eval"]["behavior_correct"] = True
            with self.assertRaisesRegex(ValueError, "action score mismatch"):
                check_scores(checked, truth, tok, Metrics, out["config"])
            bad = json.loads(record.read_text(encoding="utf8"))
            bad["arms"]["guard"]["eval"]["behavior_correct"] = True
            record.write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "invalid row"):
                load_rows(root)


if __name__ == "__main__":
    unittest.main()
