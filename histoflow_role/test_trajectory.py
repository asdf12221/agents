"""Offline checks; forced prefixes and synthetic family IDs have no accuracy meaning."""
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from .trajectory_data import families
from .trajectory_flow import (
    EDGES, CONTROLS, references, feature, train, velocity, score, calibrate, evaluate)
from .trajectory_probe import boundaries
from . import MID_GRID


def fake(seed):
    rng = torch.Generator().manual_seed(seed)
    return dict(s=torch.randn(10,generator=rng),d=torch.randn(12,generator=rng))


def group(i):
    return [dict(meta=dict(family=i,view="four",v=1,o=1,values=list("1234"),target=q),
                 choice="correct",prefix=[10,11],stops=[1,2,3,4,5],selected=None,
                 states=[[fake(i*200+40*q+j*4+k) for k in range(4)] for j in range(5)],
                 request=fake(90*i+q)["d"],
                 mlp=[[dict(gain=[float(i+j+k) for k in range(4)])] for j in range(5)])
            for q in range(4)]


class TrajectoryTest(unittest.TestCase):
    def test_references(self):
        bad = group(1)
        bad[0]["choice"]="rival"
        self.assertEqual(list(references(bad)),[[],[]])
        bad[0]["choice"]="correct"
        bad[0]["prefix"]=[1]
        self.assertEqual(list(references(bad)),[[],[]])
        with self.assertRaises(ValueError):
            list(references(bad[:-1]))

    def test_heads_and_blindness(self):
        torch.set_num_threads(2)
        fit,cal=references(sum((group(i) for i in range(6)),[]))
        self.assertFalse({r["meta"]["family"] for r in fit}&{r["meta"]["family"] for r in cal})
        test=group(80)
        test[0].update(choice="rival",selected=1)
        names=[]
        for name in [*EDGES,*CONTROLS]:
            for gain in ([False,True] if name in EDGES else [False]):
                names.append(("gain_" if gain else "")+name)
                net,_=train(fit,name,gain,1,3)
                score(net,cal+test,name,gain,0)
                event=feature(test[0],1,name,gain)
                original=net.score_velocity_antithetic(event,0,grid=MID_GRID)
                self.assertTrue(torch.allclose(torch.tensor(velocity(net,[event])[0]),
                                              torch.tensor([original["use"],original["compete"]]),rtol=1e-5))
                alt=deepcopy(test[0])
                alt["meta"]["target"]=3
                alt["choice"]="correct"
                alt["selected"]=None
                self.assertTrue(torch.equal(net.proj.transform(event),
                                            net.proj.transform(feature(alt,1,name,gain))))
        calibrate(cal,test,names)
        self.assertEqual(torch.tensor(test[0]["matrix"]).shape,(4,4))
        self.assertEqual(len(test[0]["scores"]),11)
        test[0]["matrix"]=[[0]*4]*4
        stats=evaluate(test)["four"]["methods"]["peak"]
        self.assertAlmostEqual(stats["copied_hit1"],1/3)
        self.assertEqual(stats["copied_n"],1)
        self.assertIsNone(evaluate(test,True)["four"]["methods"]["peak"]["known_auc"])


def integration(folder):
    import run_histoflow_t as runner
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    outputs={}
    def sample(tok,stage,ds,limit,maxlen,cap):
        for split,i,cases in families(tok,"smoke",ds,limit,maxlen):
            if split=="train" and ds!="action":
                continue
            for case in cases:
                g=case["gold"]
                text="<tool_call>"+json.dumps(dict(name=g["tool_name"],arguments=g["arguments"]))+"</tool_call>"
                tokens=tok.encode(text,add_special_tokens=False)
                stops=boundaries(tok,tokens,case["field"])
                assert stops and not boundaries(tok,tokens[:stops[-1]-1],case["field"])
                outputs[tuple(case["ids"])]=tokens
            for j in range(4 if split=="train" else 1):
                batch=deepcopy(cases)
                for c in batch:
                    c["meta"]["family"]=j if split=="train" else 100
                yield split,j,batch
    def force(model,ids,*args):
        return outputs[tuple(ids)]
    with TemporaryDirectory() as root, patch.object(runner,"families",sample), patch(
            "histoflow_role.trajectory_probe.greedy",force), patch.object(sys,"argv",[
                "test","--model",folder,"--device","cpu","--stage","smoke","--out",root,
                "--epochs","1","--gain-flow","--verify","1"]):
        runner.main()
        path=next(Path(root).rglob("summary.json"))
        assert json.loads(path.read_text())["status"]=="complete"
        for ds,n in [("action",2),("four",4),("snapshot",6)]:
            rows=json.loads((path.parent/ds/"events.json").read_text())
            assert all(len(r["matrix"])==n and r["choice"]=="correct" for r in rows)
            assert json.loads((path.parent/ds/"layer_stage.json").read_text())
            assert len(rows[0]["verification"])==3
            assert len(rows[0]["mlp"])==5
            assert all(len(layer["gain"])==n for layer in rows[0]["mlp"][0])
            print(ds,"OK")


if __name__=="__main__":
    integration(sys.argv[1])
