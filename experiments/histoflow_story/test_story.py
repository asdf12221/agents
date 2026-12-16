"""Smoke tests use no research labels, downloads, or pretrained weights."""
import tempfile,unittest,json
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
from test_icml_suite_cpu import _make_synthetic_v3_cache
from evidence import run,semantic_pairs,inputs
from make_controls import examples,validate
from mechanism import trial,variants,summarize,layer_features


class Story(unittest.TestCase):
    def test_m2_m3_m5(self):
        c=_make_synthetic_v3_cache()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"eval.jsonl"
            with path.open("w") as f:
                for sid,g in sorted(set(zip(c["te_sample_ids"],c["te_seed_ids"]))):
                    m=[dict(role="assistant",content="Record")]*5
                    print(json.dumps(dict(id=sid,seed_id=g,original_context=m,polluted_context=m)),file=f)
            args=NS(cache=Path(d)/"missing",data=path,out=Path(d),seeds=[42],mode="36d",
                   reps=50,device="cpu",steps=1,epochs=1,pairs=None,no_match=False,
                   arms=["none","origin","current","dual","joint_residual","ridge"])
            out=run(c,args)
            self.assertEqual(out["M2"]["matched"],12)
            self.assertEqual(len(out["M3_M5"]["42"]),6)
            self.assertEqual(inputs(c,"tr","internal")[0].shape[1],22)
            rows=list(examples(3))
            validate(rows)
            c["te_sample_ids"]=c["te_sample_ids"].astype(object)
            for i,row in enumerate(rows):
                row["original_context"]+= [dict(role="user",content="end")]*2
                c["te_sample_ids"][10*i:10*i+10]=row["id"]
            r=semantic_pairs(lambda t:t[0][:,0],c,"36d",rows,50)
            self.assertEqual(r["near"]["n"],3)

    def test_audit(self):
        from audit import audit
        from report import fresh
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            files=[]
            for run in [0,1]:
                rows={"vanilla":[],"dual":[]}
                for n,g in enumerate(["a","a","b"]):
                    for view in ("clean","polluted"):
                        row=dict(sample_id=n,seed_id=g,view=view,beh_acc=0)
                        rows["vanilla"].append(row)
                        rows["dual"].append(dict(row,beh_acc=int(run==0 and n==0 and view=="polluted")))
                files.append(root/f"{run}.json")
                files[-1].write_text(json.dumps(rows))
            a=audit(files,50)
            self.assertAlmostEqual(a["arms"]["dual"]["polluted"]["delta"]["mean_diff"],1/6)
            (root/"main_paired.json").write_text(json.dumps(a))
            self.assertIn("16.67",fresh(root,root))

    @torch.inference_mode()
    def test_m1_m6(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        model=LlamaForCausalLM(LlamaConfig(vocab_size=48,hidden_size=32,intermediate_size=48,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,attn_implementation="eager")).eval()
        tok=NS(eos_token_id=2,decode=lambda ids,**kw:str(ids))
        result={"seed":"g","arms":{}}
        y=list(range(12))
        for name,ids,sp,op,w in variants(y,y,[(2,5)],[4],[4],True,y):
            if name=="equal_length_neutral": self.assertEqual(len(ids),len(y))
            _,mass=trial(model,tok,ids,sp,op,w,2)
            if sp: self.assertEqual(len(mass),4)
            result["arms"][name]=dict(mass=mass,correct=1,tool=1,arg=1,decision=None)
        self.assertEqual(len(summarize([result],50)),9)
        out=model(input_ids=torch.tensor([y]),output_hidden_states=True)
        self.assertEqual(len(layer_features(out.hidden_states,[(2,5)])[0]),2)


if __name__=="__main__": unittest.main()
