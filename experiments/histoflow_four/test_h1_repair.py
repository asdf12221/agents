"""Small offline checks. No pretrained weights, data or network needed."""
import unittest
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .data import context
from .h1 import Histories
from .h1_cp_actions import choose, grade, subset
from .h1_impact import effect, movement, order_effect, selection_audit
from .h1_rank import text_rule
from .h1_residual import Adjusted, by_slot, predict
from .h1_trials import family, check_balance, mask4d, generate, read_code


def make_view(prompt, k=0):
    x = np.random.default_rng(k).normal(size=(8,4,7))
    return dict(context=context(prompt,[14,17]*4)[0],state=x.tolist())


class RepairTests(unittest.TestCase):
    def test_slots_and_relevance(self):
        tally = Counter()
        for i in range(12):
            g = list(family("test",i,17041))
            self.assertEqual(len(g),12)
            self.assertEqual(g[0]["rival"] + g[6]["rival"],3)
            tally[g[0]["target"],g[0]["rival"]] += 1
            for r in g:
                check_balance(make_view(r["prompt"]))
                p = text_rule(r["prompt"], r["sid"])
                self.assertEqual(r["kind"] in ("call","return","irrelevant"),p["alarm"])
                if p["alarm"]:
                    self.assertEqual(p["pair"],r["rival"])
        self.assertEqual(len(tally),12)

    def test_mismatched_features_stop(self):
        v = make_view(next(family("fit",0,3))["prompt"])
        v["context"][0][4] += 1
        with self.assertRaises(ValueError):
            check_balance(v)

    def test_clean_only_adjustment(self):
        views = [make_view(next(family("fit",j,4))["prompt"],j) for j in range(18)]
        a = Adjusted(Histories(views[:16],views[16:]))
        b = Adjusted(Histories(views[:16],views[16:17]))
        for name in ("rotated","residual","alone"):
            t,c = a.design(a.views,name)
            self.assertEqual((t.shape,c.shape),((16,24),(16,29)))
            t2,c2 = b.design(b.views,name)
            np.testing.assert_allclose(t[:8],t2)
            np.testing.assert_allclose(c[:8],c2)
            if name == "alone":
                self.assertTrue(np.all(c[:,5:]==0))
        v = np.random.default_rng(8).normal(size=(20,8))
        np.testing.assert_allclose(by_slot(v[:17],16)[0],by_slot(v,16)[0])
        with self.assertRaises(ValueError):
            by_slot(v[:,1:],16)

    def test_position_mask(self):
        keys = torch.tensor([[False]*4,[False,True,False,False]])
        a = mask4d(keys,3,0,4,torch.float32,.25)[:,0]
        self.assertTrue(a[:,1,2].lt(-1e8).all())
        self.assertTrue(torch.equal(a[0,:3],a[1,:3]))
        prob = a.softmax(-1)
        self.assertAlmostEqual((prob[1,3,1]/prob[1,3,2]).item(),.25,places=6)
        b = mask4d(keys,3,4,5,torch.float32,.25)
        self.assertEqual(b.shape,(2,1,1,5))
        self.assertAlmostEqual(b[1,0,0,1].exp().item(),.25,places=6)
        self.assertEqual(b[1,0,0,4].item(),0)
        with self.assertRaises(ValueError):
            mask4d(keys,1,1,4,torch.float32,.25)

    def test_actual_qwen_mask_and_decode(self):
        torch.manual_seed(33)
        cfg = Qwen3Config(vocab_size=61, hidden_size=32, num_attention_heads=2,
                          num_key_value_heads=1, intermediate_size=48, head_dim=16,
                          num_hidden_layers=4, eos_token_id=60)
        cfg._attn_implementation = "eager"
        model = Qwen3ForCausalLM(cfg).eval()
        tok = NS(eos_token_id=60,decode=lambda z,**kw:str(z))
        ids = torch.randint(2,59,(1,20))
        x = NS(ids=ids,events=torch.eye(8,20,dtype=torch.bool))
        z = generate(model,tok,x,[(),(0,1)],1.,6,True)
        self.assertEqual(z[0],z[1])
        key = torch.stack([x.events[0] & False,x.events[0]])
        with torch.no_grad():
            qa = model.model(input_ids=ids.expand(2,-1),output_attentions=True,
                             attention_mask=mask4d(key,8,0,20,torch.float32,.25))
        prob = qa.attentions[0][:,0,-1]
        odds = prob[:,0]/prob[:,2]
        self.assertAlmostEqual((odds[1]/odds[0]).item(),.25,places=5)
        self.assertTrue(torch.allclose(qa.attentions[0][0,:,:8],qa.attentions[0][1,:,:8]))

    def test_strict_call(self):
        ok = dict(text='{"name":"submit","arguments":{"code":0}}',stopped=True)
        self.assertEqual(read_code(ok),0)
        self.assertIsNone(read_code(dict(ok,stopped=False)))
        for v in ('true','"0"','0,"code":0','0,"x":0','-1','11'):
            self.assertIsNone(read_code(dict(ok,text=ok["text"].replace("0",v))))
        self.assertIsNone(read_code(dict(ok,text=ok["text"]+" extra")))
        self.assertEqual(grade(ok,{"tool_name":"submit","arguments":{"code":False}})["correct"],0)

    def test_paired_net_and_uncertainty(self):
        m = movement(["a","a","b"],[0,1,1],[1,0,1],[True,True,False],[1,0,0])
        self.assertEqual((m["lost"],m["rescued"],m["induced_rescued"]),(1,1,1))
        self.assertEqual(m["effect"]["groups"],2)
        self.assertEqual(m["effect"]["delta"],0)
        self.assertIsNone(m["sign_p"])
        self.assertEqual(movement(["a","b","c","d"],[0]*4,[1]*4,[1]*4,[0]*4)["sign_p"],.125)
        self.assertIsNone(effect([],[]))
        self.assertIsNone(effect(["one"],[1])["ci95"])

    def test_reverse_matched_within_task(self):
        g = list(family("test",0,42))
        preds = {}
        for r in g:
            r["codes"] = [r["gold"]]*5
            choice = max(r["rival"],r["target"])
            preds[r["uid"]] = {"later":dict(pair=choice,alarm=True)}
        v = order_effect(g,preds)
        self.assertEqual(v["later_pair_hit"]["delta"],1)
        self.assertEqual(v["later_target"]["delta"],-1)
        self.assertEqual(v["later_pair_hit"]["groups"],1)
        with self.assertRaises(ValueError):
            order_effect(g[:-2],preds)

    def test_control_and_predict(self):
        v = make_view(next(family("test",0,2))["prompt"])
        obj = Histories([v], [v]*11)
        rec = predict(obj.views,[np.zeros(8)]*10+[np.arange(8)],10,["x"])[0]
        self.assertTrue(rec["alarm"])
        self.assertEqual(rec["pair"],3)
        ranked = dict(sid="x", clean_pairs=[[i,i+1] for i in range(0,8,2)],
                      clean={name:rec for name in ("residual","link","longest")})
        spans, index = choose("clean",ranked,v,[])
        self.assertEqual(spans[index["residual"]],(6,7))
        self.assertNotEqual(index["matched"],index["residual"])
        self.assertEqual(index["known_edit"],0)

    def test_cp_group_subsets_disjoint(self):
        rows = [dict(sid=str(i//2), uid=str(i)) for i in range(12)]
        self.assertEqual(subset(rows,0),rows)
        self.assertEqual(subset(rows,2)+subset(rows,4,2),subset(rows[::-1],6))
        self.assertEqual(len({r["sid"] for r in subset(rows,6)}),6)
        with self.assertRaises(ValueError):
            subset(rows,6,1)

    def test_join_only_edited_rescue(self):
        a = dict(spans=[[],[1,2],[3,4]], index=dict(policy=2,longest_force=1),
                 outcomes=[{"correct":0},{"correct":0},{"correct":1}])
        b = dict(a, index=dict(policy=0,longest_force=2))
        joined = selection_audit([a,b],[[3,4],[3,4]],"policy",["g1","g2"])
        self.assertEqual(joined["selected_edited"],1)
        self.assertEqual(joined["rescued_on_edit"],1)
        self.assertEqual(joined["wins_vs_longest"],1)
        self.assertEqual(joined["losses_vs_longest"],1)


if __name__ == "__main__":
    unittest.main()
