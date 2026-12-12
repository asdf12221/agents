"""Offline numerical checks. No downloaded weights or tokenizer required."""
import copy
from pathlib import Path
import sys
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from intervene import Arm, Probe, audit, geometry, make_phase, offsets, rotate
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contextpollute_v9_d3_rope"))
from d3_rope_unified import apply_d5_rope_time_shift_inplace

SPANS = [((1, 4), .5), ((6, 8), .8)]
T = 10
D5 = Arm("D5", "rot", -4096.)
PLAN = offsets(SPANS, T, D5, True)
FREQ = 1e6 ** (-torch.arange(8).float()/8)


class Physics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_native_parity(self):
        for cfg, lm in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
            model = lm(cfg(vocab_size=99, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                           rope_theta=1e6, attn_implementation="sdpa")).eval()
            ids = torch.randint(0,99,(1,T+5))
            base = model(ids[:,:T],use_cache=True).past_key_values
            pristine = copy.deepcopy(base)
            for arm in (Arm("base"), D5):
                with self.subTest(model=cfg.__name__, arm=arm.name):
                    physical = copy.deepcopy(pristine)
                    if arm.mode == "rot":
                        apply_d5_rope_time_shift_inplace(physical, SPANS, delta_pos=arm.delta,
                                                         rope_theta=1e6, start_layer_frac=.34)
                    ref = model(ids[:,T:],past_key_values=physical).logits
                    if arm.mode == "base":
                        vanilla = ref
                    else:
                        self.assertGreater((ref-vanilla).abs().max().item(),1e-5)
                    p = Probe(model.model.rotary_emb.inv_freq,PLAN,arm,3,4,skip=.34)
                    p.capture = True
                    with audit(model,p):
                        actual = model(ids[:,T:],past_key_values=base).logits
                        base.crop(T)
                        single = model(ids[:,T:T+1],past_key_values=base).logits
                        base.crop(T)
                    self.assertEqual(model.config._attn_implementation,"sdpa")
                    self.assertEqual(p.calls,6)
                    self.assertEqual(base.get_seq_length(),T)
                    for layer,orig in zip(base.layers,pristine.layers):
                        self.assertTrue(torch.equal(layer.keys,orig.keys))
                        self.assertTrue(torch.equal(layer.values,orig.values))
                    torch.testing.assert_close(actual,ref,atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(single,ref[:,:1],atol=2e-6,rtol=1e-5)

    def test_mass(self):
        q,k = torch.randn(1,4,3,16), torch.randn(1,2,T+3,16)
        # Identity V exposes probabilities directly in attention output.
        v = torch.eye(16)[:T+3].expand(1,2,-1,-1)
        def weights(mode):
            p = Probe(FREQ,PLAN,Arm(mode,mode,-4096.),1,4)
            p.capture = True
            y,_ = p.attention(0,q,k,v,.25,None)
            if mode in ("match","restore"):
                self.assertLess(p.max_error(),1e-6)
            s = y.index_select(-1,p.idx)
            m = s.sum(-1,keepdim=True)
            return m,s/m
        b,x = weights("base")
        r,z = weights("rot")
        self.assertGreater((b-r).abs().max().item(),.01)
        self.assertGreater((x-z).abs().max().item(),.01)
        torch.testing.assert_close(weights("match"),(r,x),atol=1e-6,rtol=0)
        torch.testing.assert_close(weights("restore"),(b,z),atol=1e-6,rtol=0)

    def test_prior_and_head_mask(self):
        q = torch.zeros(1,4,1,16)
        k = torch.zeros(1,2,T+1,16)
        v = torch.eye(16)[:T+1].expand(1,2,-1,-1)
        p = Probe(FREQ,PLAN,Arm("prior","d2"),2,4,layers=[1],heads=[0,3])
        expected = torch.ones(4,T+1)
        for li in range(2):
            if li == 1:
                expected[[0,3],1:4] = .5
                expected[[0,3],6:8] = .2
            out,_ = p.attention(li,q,k,v,.25,None)
            torch.testing.assert_close(out[0,0,:,:T+1],expected/expected.sum(-1,keepdim=True))

    def test_bands(self):
        k = torch.randn(2,5,16)
        def apply(keys,arm):
            return rotate(keys,*make_phase(FREQ,PLAN,arm,4))
        part = apply(k,Arm("only",band=1))
        other = apply(part,Arm("omit",band=1,omit=True))
        torch.testing.assert_close(part.norm(dim=-1),k.norm(dim=-1))
        torch.testing.assert_close(other,apply(k,D5))
        self.assertTrue(torch.equal(part[...,4:10],k[...,4:10]))
        self.assertFalse(torch.equal(part[...,2:4],k[...,2:4]))

    def test_geometry(self):
        rel = offsets(SPANS,T,Arm("alpha","rot",1.,True),False)
        self.assertEqual(geometry(rel,T)["equal_frac"],2/5)
        self.assertEqual(geometry(rel,T)["future_frac"],0)
        self.assertEqual(geometry(rel,T,1)["min_signed_distance"],1)
        self.assertEqual(geometry([(1,4,1.,9.5)],T)["future_frac"],1)
        self.assertEqual(geometry(PLAN,T)["future_frac"],0)
        with self.assertRaises(ValueError):
            offsets(SPANS+[((3,5),1.)],T,D5,False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
