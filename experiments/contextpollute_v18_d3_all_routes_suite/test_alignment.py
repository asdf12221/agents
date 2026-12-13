"""Fast CPU checks for score adapter, GQA, grouped intervals and gate calibration."""
import sys
from pathlib import Path
import tempfile, json, argparse
import torch
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/"contextpollute_dual_gate_v3"))
from v17_adapter import load_contextpollute_eval
from v17_common import compute_unit_attention_attribution, paired_bootstrap
from run_r3_voi_counterfactual_gate import stage_fit

def main():
    torch.manual_seed(123)
    base = Path("third_party/Contextpollute")
    evaluate = load_contextpollute_eval(base)
    with open(base/"data/test_ood_600.jsonl") as f:
        sample=json.loads(next(f))
    action=sample["gold_action"]
    ok=json.dumps({"name":action["tool_name"],"arguments":action["arguments"]})
    assert evaluate(sample,"<tool_call>"+ok+"</tool_call>")["behavior_correct"]
    assert not evaluate(sample,"Could you clarify?")["behavior_correct"]
    q=torch.randn(1,4,1,8)
    k=torch.randn(1,2,9,8)
    v=torch.randn_like(k)
    att=compute_unit_attention_attribution({0:q},[(k,v)],[(2,5)],query_pos=0)
    p=(q @ k.repeat_interleave(2,dim=1).transpose(-2,-1)/8**.5).softmax(-1).squeeze(2)
    vw=p * v.norm(dim=-1).repeat_interleave(2,dim=1)
    assert abs(vw[...,2:5].sum(-1).mean().item()-att["v_weighted_mass"][0])<1e-6
    assert paired_bootstrap([0,1],[1,0],["a","a"])==(0.,0.,0.)
    with tempfile.TemporaryDirectory() as root:
        ds=Path(root)/"sample.pt"
        ckpt=Path(root)/"gate.pt"
        torch.save(dict(h_cur=torch.randn(40,32), h_unit=torch.randn(40,32), scalars=torch.randn(40,5),
                        labels=torch.arange(40).float()%2, weights=torch.ones(40),
                        meta_rows=[dict(seed_id=str(i//4)) for i in range(40)]),ds)
        stage_fit(argparse.Namespace(voi_dataset=ds,voi_ckpt=ckpt,rank=4,epochs=3,lr=.003))
        meta=torch.load(ckpt,weights_only=True)["meta"]
        assert meta["n_seeds"]==10 and meta["calibration"]=="grouped_oof_5"
    print("PASS: official score, grouped bootstrap, GQA attribution, OOF calibration")

if __name__=="__main__":
    main()
