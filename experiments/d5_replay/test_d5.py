"""No network, pretrained model, dataset or GPU required."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM

from .cache import ARMS, Span, age_plans, cut_for, keys, prepare, set_ages
from .engine import Detector, Engine
from .legacy import LowRankBilinearListwiseGate
from .protocol import fingerprint, plan, save
from .qk import capture_queries, choose, partitions
from .report import load_rows, paired_effects, report
from .run import arguments, evaluate, main


def tiny(kind="qwen3", impl="eager"):
    torch.manual_seed(17)
    cls, config = ((Qwen3ForCausalLM, Qwen3Config) if kind == "qwen3"
                   else (LlamaForCausalLM, LlamaConfig))
    cfg = config(vocab_size=48, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=8, intermediate_size=48, num_hidden_layers=3, max_position_embeddings=256,
                 rope_theta=1000000.0, attention_dropout=0.0)
    cfg._attn_implementation = impl
    return cls(cfg).eval()


SPANS = [Span(1, 3, 0.75), Span(4, 6, 1.0)]
ARMS_BY_NAME = {a.name: a for a in ARMS}


def setUpModule():
    torch.set_num_threads(1)


class Intervention(unittest.TestCase):
    @torch.inference_mode()
    def test_replay_restore_and_control(self):
        for kind in ("llama", "qwen3"):
            m = tiny(kind, "sdpa")
            prefix = torch.arange(12)[None]
            base = m(prefix, use_cache=True).past_key_values
            snap = deepcopy(base)
            c = {}
            for a in ARMS:
                c[a.name], n = prepare(m, base, prefix, SPANS, age_plans([0, 256]), a,
                                       1, m.config.rope_theta, 4)
                self.assertEqual(n, 4 if a.replay else 0)
                self.assertEqual(c[a.name].get_seq_length(), 12)
            # Compare the entire cache before decode, not just a top-1 token.
            for i in range(3):
                k, v = base[i]
                self.assertTrue(torch.equal(k, snap[i][0]) and torch.equal(v, snap[i][1]))
                for name in ("fixed_restore", "qk_restore"):
                    self.assertTrue(torch.equal(k[:, :, :8], keys(c[name], i)[:, :, :8]))
                    both = c[name.replace("restore", "both")]
                    for x, y in zip(c[name][i], both[i]):
                        self.assertTrue(torch.equal(x[:, :, 8:], y[:, :, 8:]))
                self.assertTrue(torch.equal(c["fixed_decode"][i][1], v))
                self.assertTrue(torch.equal(c["fixed_decode"][i][0][:, :, 6:], k[:, :, 6:]))
                self.assertTrue(torch.equal(c["qk_both"][i][0][:, :, :4], k[:, :, :4]))
                for r, s in zip(base[i], c["sham"][i]):
                    torch.testing.assert_close(r, s, rtol=1e-4, atol=2e-6)
            self.assertTrue(torch.equal(keys(base, 0), keys(c["fixed_both"], 0)))
            self.assertFalse(torch.equal(keys(base, 1), keys(c["fixed_both"], 1)))
            self.assertFalse(torch.equal(keys(c["fixed_restore"], 2)[:, :, 8:],
                                         keys(c["sham"], 2)[:, :, 8:]))
            for span in SPANS:
                k0, k1 = [keys(t, 1)[:, :, span.start:span.end] for t in (base, c["fixed_both"])]
                torch.testing.assert_close(k0.norm(dim=-1), k1.norm(dim=-1))
            # No tail available. Restore must reduce exactly to vanilla.
            no_tail, n = prepare(m, base, prefix, [Span(10, 12, 1.0)], age_plans([128]),
                                 ARMS_BY_NAME["fixed_restore"], 0, m.config.rope_theta, 512)
            self.assertEqual(n, 0)
            self.assertTrue(torch.equal(keys(no_tail, 2), keys(base, 2)))

    @torch.inference_mode()
    def test_qk_matches_attention_and_explicit_key_rotation(self):
        for kind in ("llama", "qwen3"):
            m = tiny(kind)
            prefix = torch.arange(11)[None]
            base = m(prefix, use_cache=True).past_key_values
            with capture_queries(m.model.layers, 1) as qs:
                out = m(torch.tensor([[16]]), past_key_values=deepcopy(base),
                        use_cache=True, output_attentions=True)
            grid = (0, 256, 4096)
            bg, ev = partitions(qs, out.past_key_values, SPANS, grid, m.config.rope_theta)
            info = choose(bg, ev, grid, tau=0.99)
            for j, (start, end, _) in enumerate(SPANS):
                # Compare to actual eager attention using the original query.
                true = torch.stack([x[0, :, -1, start:end].sum(-1) for x in out.attentions[1:]])
                self.assertAlmostEqual(info[j]["curve"][0], true.mean().item(), places=6)
                for age, prob in zip(grid, info[j]["curve"]):
                    alt = deepcopy(out.past_key_values)
                    set_ages(alt, out.past_key_values, [SPANS[j]], [age], 1, m.config.rope_theta)
                    ref = []
                    for layer, (q, scale) in qs.items():
                        k = keys(alt, layer)[0].repeat_interleave(2, dim=0)
                        logits = torch.einsum("hd,hsd->hs", q, k) * scale
                        ref.append(logits.softmax(-1)[:, start:end].sum(-1))
                    self.assertAlmostEqual(prob, torch.stack(ref).mean().item(), places=6)

    def test_nonmonotone_abstention_and_joint_interference(self):
        bg = torch.zeros(1)
        blocks = torch.log(torch.tensor([[[1., .2, .8], [1., .2, .8]]]))
        info = choose(bg, blocks, (0, 1, 2), tau=.35)
        self.assertEqual([i["age"] for i in info], [1, 1])
        self.assertFalse(info[0]["met_joint"])
        self.assertEqual(choose(bg, blocks, (0, 1, 2), tau=.01)[0]["status"], "unreachable")
        self.assertEqual(choose(bg, blocks, (0, 1, 2), floor=.5)[0]["status"], "tiny")
        with self.assertRaises(ValueError):
            cut_for([Span(1, 4, .5), Span(3, 6, 1.)], 10, 2)
        self.assertEqual(cut_for([], 10, 2), 10)
        # Large logits must not turn a saturated event into a NaN.
        self.assertEqual(choose(bg, torch.tensor([[[1e3, -1e3]]]), (0, 4))[0]["age"], 4)


class Tokenizer:
    eos_token_id = 47

    def apply_chat_template(self, messages, **kw):
        return "".join("<|im_start|>" + x["content"] + "<|im_end|>\n" for x in messages) + "?"

    def __call__(self, text, **kw):
        return dict(input_ids=[ord(c) % 47 for c in text],
                    offset_mapping=[(i, i + 1) for i in range(len(text))])

    def convert_tokens_to_ids(self, text):
        return None

    def decode(self, ids, **kw):
        return str(ids)


class Metrics:
    @staticmethod
    def parse_action_from_text(text):
        return {"decision": "ANSWER"}

    @staticmethod
    def evaluate_sample(row, prediction):
        return dict(behavior_correct=False, decision_correct=False, tool_name_correct=False,
                    arg_exact_match=False)


def sample(n):
    msgs = [{"role": r, "content": t} for r, t in zip(
        ["user", "assistant", "tool", "user"], ["q", "lookup", "answer", "new request"])]
    return dict(id=f"row{n}", provenance=dict(seed_id=str(n // 2)),
                original_context=[msgs[0], msgs[-1]], polluted_context=msgs,
                gold_action=dict(decision="CALL_TOOL"), source_span=dict(rule_params=dict(insert_idx=1, injection_len=2)))


class Pipeline(unittest.TestCase):
    def test_two_shard_cli_resume(self):
        from tokenizers import Tokenizer as Fast, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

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
            gate = LowRankBilinearListwiseGate(32, 2, 4)
            with torch.no_grad():
                gate.scalar_head.weight.zero_()
                gate.scalar_head.bias.fill_(8.)
            torch.save(dict(decision_layer=1, decision_weight=torch.zeros(32), decision_bias=10.),
                       base / "bundle.pt")
            torch.save(dict(rcpt_layers=[0, 2], d_model=32, rank=4, full_state=gate.state_dict()),
                       base / "d3.pt")
            fixture = base / "training/eval/lib_pollute_metrics.py"
            fixture.parent.mkdir(parents=True)
            fixture.touch()
            data = base / "test.jsonl"
            data.write_text("".join(json.dumps(sample(i)) + "\n" for i in range(4)), encoding="utf8")
            argv = ["--model", str(model_dir), "--out", str(root), "--repo-root", str(base),
                    "--data", str(data), "--bundle", str(base / "bundle.pt"),
                    "--d3-ckpt", str(base / "d3.pt"), "--pilot", "0", "--shards", "2",
                    "--dtype", "float32", "--device", "cpu", "--max-new-tokens", "2"]
            with patch("experiments.d5_replay.run.load_metrics", return_value=Metrics):
                main(argv)
                with self.assertRaisesRegex(ValueError, "expected 2 shards"):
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
            self.assertEqual((out["n"], out["families"]), (4, 2))
            self.assertEqual(out["polluted"]["diagnostics"]["selected_events"], 4)

    def test_stratification_and_paired_ci(self):
        rows = [sample(i) for i in range(8)]
        first, second = [plan(rows, 2, offset, 9) for offset in (0, 2)]
        self.assertEqual(len(set(i // 2 for i in first + second)), 4)
        self.assertEqual(len(plan(rows, 0, 0, 9)), 8)
        out = paired_effects(["a", "a", "b"], {"d": np.array([1, 1, -1])})
        self.assertAlmostEqual(out["d"]["delta_pp"], 33.3333)
        self.assertEqual(out["d"]["group_equal_pp"], 0)

    def test_complete_run_and_merge_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = arguments(["--out", str(root), "--max-new-tokens", "3", "--tau", "0.99"])
            gate = LowRankBilinearListwiseGate(32, 2, 4)
            torch.save(dict(decision_layer=1, decision_weight=torch.zeros(32), decision_bias=10.),
                       root / "bundle.pt")
            with torch.no_grad():
                gate.scalar_head.weight.zero_()
                gate.scalar_head.bias.fill_(8.)
            torch.save(dict(rcpt_layers=[0, 2], d_model=32, rank=4, full_state=gate.state_dict()),
                       root / "d3.pt")
            det = Detector(root / "bundle.pt", root / "d3.pt")
            engine = Engine(tiny(impl="sdpa"), Tokenizer(), det, args)
            sample0 = sample(0)
            item = evaluate(engine, Metrics, sample0)
            self.assertEqual(len(item["views"]["polluted"]["spans"]), 1)
            self.assertEqual(len(item["views"]["clean"]["spans"]), 0)
            self.assertEqual(item["views"]["clean"]["arms"]["qk_both"]["reused"], "vanilla")
            protocol = dict(model="tiny", git="test", config=dict(tau="0.99"), selection=[[0, "row0", "0"]])
            sig = fingerprint(protocol)
            shard = root / "shard-000"
            shard.mkdir()
            save(shard / "manifest.json", dict(rank=0, shards=1, signature=sig, protocol=protocol))
            with self.assertRaises(ValueError):
                load_rows(root)
            save(shard / "row-000000.json", dict(item, index=0, signature=sig))
            self.assertEqual(report(root)["n"], 1)
            self.assertTrue((root / "REPORT.md").exists())
            save(shard / "row-000000.json", dict(item, index=0, signature="bad"))
            with self.assertRaises(ValueError):
                load_rows(root)


if __name__ == "__main__":
    unittest.main()
