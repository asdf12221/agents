"""CPU-only numerical checks. No pretrained weights, credentials or network needed."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from transformers import (Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

from .arms import HYPOTHESES, fit_score, matrices
from .data import controlled, record
from .metrics import auc, compare, evaluate, pvalue, summarize
from .probe import Probe, render, writes
from .score import features

torch.set_num_threads(1)


class CharTokenizer:
    chat_template = None
    bos_token = ""

    def encode(self, text, **kwargs):
        return [ord(c) % 128 for c in text]

    def __call__(self, text, **kwargs):
        return dict(input_ids=self.encode(text), offset_mapping=[(i, i+1) for i in range(len(text))])


def tiny(model=Qwen3ForCausalLM, config=Qwen3Config):
    torch.manual_seed(19)
    c = config(vocab_size=128, num_hidden_layers=5, head_dim=8, hidden_size=32,
               intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
               max_position_embeddings=1024, sliding_window=512)
    c._attn_implementation = "eager"
    return Probe(model(c), CharTokenizer(), prefill=41)


def example(i=0):
    return record(controlled(1, "train", 90)[i], True)[0]


class FourMethods(unittest.TestCase):
    @torch.inference_mode()
    def test_split_replay_and_attribution_vs_full(self):
        for cls, cfg in ((Qwen3ForCausalLM, Qwen3Config), (LlamaForCausalLM, LlamaConfig),
                         (Gemma2ForCausalLM, Gemma2Config)):
            with self.subTest(cls=cls):
                probe = tiny(cls, cfg)
                model = probe.model
                x = render(probe.tok, example(), "cpu", 1024)
                state, response, last = probe.observe(x.ids, x.events, True)
                self.assertTrue(torch.isfinite(state).all() and torch.isfinite(response).all())
                self.assertGreater(response.abs().sum().item(), 0.)
                full = model.model(x.ids, use_cache=True, output_attentions=True)
                torch.testing.assert_close(last, full.last_hidden_state[:, -1], atol=3e-5, rtol=3e-5)
                prefix = model.model(x.ids[:, :-1], use_cache=True).past_key_values
                clean, _ = probe.replay(x.ids, prefix, torch.zeros_like(last))
                torch.testing.assert_close(last, clean.last_hidden_state[:, -1], atol=3e-5, rtol=3e-5)
                self.assertEqual(prefix.get_seq_length(), x.ids.size(1) - 1)
                layer = probe.pivot
                module = probe.blocks[layer].self_attn
                weights = full.attentions[layer][0, :, -1]
                vals = full.past_key_values[layer][1][0]
                selected, _ = writes(module, vals, weights, x.events)
                combined, _ = writes(module, vals, weights, x.events.any(0, keepdim=True))
                torch.testing.assert_close(selected.sum(0), combined[0], atol=2e-6, rtol=1e-4)
                offset = selected[1:2] * .25
                changed, _ = probe.replay(x.ids, prefix, offset)

                def edit(_m, _inputs, output):
                    out = output.clone()
                    out[:, -1] -= offset
                    return out

                h = module.o_proj.register_forward_hook(edit)
                try:
                    expected = model.model(x.ids, use_cache=False).last_hidden_state[:, -1]
                finally:
                    h.remove()
                torch.testing.assert_close(changed.last_hidden_state[:, -1], expected, atol=3e-5, rtol=3e-5)
                self.assertFalse(torch.allclose(expected, last))
                self.assertFalse(module.o_proj._forward_hooks)
                self.assertTrue(all(not block.mlp._forward_hooks for block in probe.blocks))

    def test_binding_and_peer_control(self):
        probe = tiny()
        p = example()
        a, b = (probe.extract(example(i), HYPOTHESES) for i in (0, 1))
        np.testing.assert_allclose(a["change"], -np.array(b["change"]), atol=1e-6)
        x = render(probe.tok, dict(p, alternate=None), "cpu", 1024)
        self.assertEqual(x.ids.shape, x.alt_ids.shape)
        self.assertFalse(torch.any((x.ids != x.alt_ids) & x.events.any(0)))
        b = deepcopy(a)
        b["state"][0][0][0] += 10
        np.testing.assert_allclose(matrices(a, "peer").condition[0], matrices(b, "peer").condition[0])
        prev = matrices(a, "transition")
        control = matrices(a, "no_previous")
        np.testing.assert_allclose(prev.target, control.target)
        np.testing.assert_allclose(prev.condition[:, :, -7:], np.array(a["state"])[:, :-1])
        self.assertFalse(control.condition[:, :, -7:].any())
        self.assertEqual(matrices(a, "response").target.shape, (4, 1, 7))

    def test_flow_on_all_arms_with_no_oracle_in_design(self):
        probe = tiny()
        train = [probe.extract(example(i), HYPOTHESES) for i in (0, 1)]
        held = probe.extract(example(3), HYPOTHESES, digits=True)
        args = SimpleNamespace(device="cpu", k_t=2, k_z=4, epochs=2)
        original = features({"clean": held}, "clean")
        self.assertNotIn("audit", original)
        for name in ("static", *HYPOTHESES, "no_previous"):
            with self.subTest(arm=name):
                scores, info = fit_score(train, [original, original], name, 42, args)
                self.assertEqual(len(scores), 2)
                np.testing.assert_allclose(*scores, rtol=1e-5, atol=1e-6)
                self.assertGreater(info["parameters"], 0)
                self.assertEqual(scores[0].shape, (4, 3 if name in ("transition", "no_previous") else 1))

    def test_controlled_audit_preserves_prefix(self):
        probe = tiny()
        prompt = example()
        fit = probe.extract(prompt, HYPOTHESES, digits=True, audit=False)
        held = probe.extract(prompt, HYPOTHESES, digits=True, audit=True)
        self.assertNotIn("audit", fit)
        self.assertIn("audit", held)
        held.pop("audit")
        self.assertEqual(fit, held)
        self.assertGreater(fit["tokens"], probe.extract(prompt, HYPOTHESES)["tokens"])

    def test_detection_and_independent_repair(self):
        self.assertEqual(auc([0, 1], [1, 1]), .5)
        self.assertIsNone(auc([0], [2]))
        self.assertEqual(pvalue(np.array([0., .2, .4]), .2), .75)
        row = dict(uid="a", sid="f", kind="wrong", digit=1, positive=[1],
                   clean_pos=[1, 2], polluted_pos=[1, 2],
                   clean=dict(audit={"base": [0, 2], "removed": [[2, 0], [2, 0]]}),
                   polluted=dict(audit={"base": [2, 0], "removed": [[2, 0], [0, 2]]}))
        args = SimpleNamespace(aggregation="raw_max", alpha=.1)
        a, b = np.array([[0.], [1.]]), np.array([[1.], [3.]])
        out = evaluate([a] * 9, [row], [(a, b)], args)
        stats = summarize(out)
        self.assertEqual(stats["n_caught"], 1)
        self.assertEqual(stats["clean_fpr"], 0)
        self.assertEqual(stats["digit_audit"]["net"], 1)
        self.assertEqual(stats["digit_audit"]["n_rescued"], 1)
        args.alpha = .05
        muted = evaluate([a] * 9, [row], [(a, b)], args)
        self.assertEqual(muted[0]["hit1"], 1)
        self.assertEqual(muted[0]["caught"], 0)
        self.assertEqual(muted[0]["net"], 0)
        contrast = compare([out, out], [muted, muted], 30, 19)
        self.assertIsNone(contrast["net"]["ci95"])
        self.assertEqual(contrast["net"]["delta"], 1)


if __name__ == "__main__":
    unittest.main()
