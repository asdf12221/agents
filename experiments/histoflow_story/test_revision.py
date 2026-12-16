import tempfile, json, os, unittest, io
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch
import numpy as np
from core_common import load_v3_cache, conformal_threshold_from_clean_units
from exp_e_closed_loop import apply_kv_operator_inplace, compute_e3_dual_view_metrics, ALL_E2_OPERATORS
from flow_v4_models import _CausalSeqContextNet


class RevisionTests(unittest.TestCase):
    def test_group_pairs(self):
        vanilla,method=[],[]
        for i,g in enumerate(["a","a","b"]):
            for v in ("clean","polluted"):
                r=dict(sample_id=str(i),seed_id=g,view=v,beh_acc=0,triggered=0)
                vanilla.append(r)
                method.append(dict(r,beh_acc=int(i==0),triggered=1))
        m=compute_e3_dual_view_metrics(method,vanilla,n_resamples=100)
        self.assertEqual((m["n_paired_samples"],m["n_paired_seeds"]),(3,2))
        self.assertAlmostEqual(m["polluted_bootstrap"]["mean_diff"],1/3)
        for bad in [method[:-1],method+[method[0]]]:
            with self.assertRaises(ValueError):
                compute_e3_dual_view_metrics(bad,vanilla)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"tiny.npz"
            rows=[]
            fields={}
            for s in ("fit","cal","test"):
                fields[s+"_base_v2"]=np.zeros((2,42))
                fields[s+"_sample_ids"]=[s+"1",s+"2"]
                fields[s+"_views"]=["clean","clean"]
                rows.extend(dict(id=s+str(i),provenance={"seed_id":s}) for i in (1,2))
            np.savez(path,**fields)
            source=Path(d)/"rows.jsonl"
            with patch.dict(os.environ,TRAIN_JSONL=str(source),TEST_JSONL=str(source)):
                for overlap in (False,True):
                    if overlap: rows[2]["provenance"]["seed_id"]="fit"
                    source.write_text("\n".join(map(json.dumps,rows)))
                    if overlap:
                        with self.assertRaises(ValueError): load_v3_cache(path)
                    else:
                        c=load_v3_cache(path)
                        self.assertEqual(c["tr_seed_ids"].tolist(),["fit","fit"])
        self.assertFalse(conformal_threshold_from_clean_units(range(98),.01)["feasible"])
        self.assertTrue(conformal_threshold_from_clean_units(range(99),.01)["feasible"])

    def test_strict_prefix(self):
        model=_CausalSeqContextNet(5).eval()
        x=torch.randn(2,6,5)
        for mode in ("orig","reversed","shuffled","prev_only","no_history"):
            fn=lambda a:model.forward_trajectories(a,torch.ones(2,6),history_mode=mode)
            for t in range(6):
                y=x.clone()
                y[:,t:]+=torch.randn_like(y[:,t:])*10
                torch.testing.assert_close(fn(x)[:,:t+1],fn(y)[:,:t+1])

    def test_sign_band_inverse(self):
        x=torch.randn(1,2,10,16)
        freq=torch.linspace(.0001,.8,8)
        for op in ["orig_d5","adaptive","nyquist","nyq_adapt"]:
            k=x.clone()
            def shift(w):
                return apply_kv_operator_inplace(k,x,(2,7),operator=op,inv_freq=freq,query_pos=5000,
                        layer_idx=10,num_layers=20,strength=w)
            delta=-10000 if op in ("adaptive","nyq_adapt") else -4096
            self.assertEqual(shift(1)["delta"],delta)
            ang=freq*delta
            if op in ("nyquist","nyq_adapt"):
                ang=ang*torch.sigmoid(3*(torch.log(2*torch.pi/freq)-np.log(-2*delta)))
            torch.testing.assert_close(k[:,:,2:7,:8],x[:,:,2:7,:8]*ang.cos()-x[:,:,2:7,8:]*ang.sin(),atol=1e-5,rtol=1e-5)
            shift(-1)
            torch.testing.assert_close(k,x)

    @torch.inference_mode()
    def test_transformer(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from run_rollouts import rollout,run_g
        cfg=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,attn_implementation="eager")
        model=LlamaForCausalLM(cfg).eval()
        tok=SimpleNamespace(eos_token_id=2,decode=lambda tokens,**kw:str(tokens))
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(strength=1.,max_new_tokens=3,out=Path(d),limit=1,ops=["orig_d5","delete_reprefill"],log=io.StringIO())
            for op in ALL_E2_OPERATORS:
                _,meta=rollout(model,tok,list(range(10)),[(2,5)],op,args)
                self.assertGreater(meta["latency_ms"],0)
            def spans(tok,msgs,tools,**kw):
                return list(range(3*len(msgs))),[(3*i,3*i+3) for i in range(len(msgs))]
            from profile_model import measure
            for op in ["vanilla","orig_d5","delete_reprefill"]:
                self.assertGreater(measure(model,2,16,op,3)["ttft_ms"],0)
            run_g(args,model,tok,spans)
            from run_rollouts import run_e
            from core_common import sha256_file
            from transfer import evaluate
            from test_icml_suite_cpu import _make_synthetic_v3_cache
            import sys
            cache=_make_synthetic_v3_cache()
            args.cache=args.out/"v3.npz"
            np.savez(args.cache,**cache)
            args.data=args.out/"tiny.jsonl"
            rows=[]
            for sid,seed in sorted(set(zip(cache["te_sample_ids"],cache["te_seed_ids"]))):
                msgs=[{"role":"user","content":"dummy"}]*5
                rows.append(dict(id=sid,seed_id=seed,original_context=msgs,polluted_context=msgs))
            args.data.write_text("\n".join(map(json.dumps,rows)))
            args.limit=0
            args.alpha=10
            args.mode="36d"
            args.repo_root="."
            args.seed=42
            args.scores=args.out
            args.ops=["orig_d5"]
            args.locators=["A11_DualFlow","simple"]
            args.fixed_gate=args.locators[0]
            score=np.arange(len(cache["te_views"]),dtype=float)
            np.savez(args.out/"module_a_36d_seed42.npz",A11_DualFlow=score,simple=-score,
                **{k:cache["te_"+k].astype(str) for k in ("sample_ids","views","traj_keys","seed_ids")})
            source={"alpha_10":{"threshold":5.,"feasible":True}}
            manifest=dict(manifest={"cache_sha256":sha256_file(args.cache)},
                per_seed={"42":{k:{"conformal":source} for k in args.locators}})
            (args.out/"module_a_36d_summary.json").write_text(json.dumps(manifest))
            t=evaluate(cache,score,source,.3)
            self.assertFalse(set(t["calibration_groups"])&set(t["evaluation_groups"]))
            fake=SimpleNamespace(parse_action_compat=lambda m,x:x,load_official_metrics=lambda path:
                SimpleNamespace(evaluate_sample=lambda r,x:dict(behavior_correct=0,tool_name_correct=0,arg_exact_match=0)))
            with patch.dict(os.environ), patch.dict(sys.modules,run_contextpollute_gated_eval=fake):
                run_e(args,model,tok,spans)
            rec=json.loads((args.out/"records.json").read_text())
            self.assertEqual(len(rec["vanilla"]),2*len(rows))
            self.assertEqual(rec["simple/orig_d5"][-1]["selected"],[0])
            self.assertEqual(rec["A11_DualFlow/orig_d5"][-1]["selected"],[4])
            self.assertEqual(len(json.loads((args.out/"recovery.json").read_text())),6)


if __name__=="__main__":
    unittest.main()
