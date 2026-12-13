"""Isolated CPU end-to-end transport, request audit and cutoff tests. No production files."""
from joint_config import *
from selection import shortlist
from audit_mt import count_requests
from serve_v21_gates_mt import JointEngine,make_handler
from cross_dataset_gates_core import ALL_GATES
from test_models import tiny
from transformers import AutoTokenizer
from http.server import ThreadingHTTPServer
import os,threading,subprocess as sp,tempfile,torch
from run_joint_mt import registry

def check_picker():
    reports={k:{"vanilla":dict(n=600,behavior=400),**{str(i):dict(n=600,behavior=400+i) for i in range(29)}} for k in ["clean","polluted"]}
    report=dict(views=reports)
    reports["clean"]["28"]["behavior"]=399
    assert shortlist(report)["arms"]==["vanilla","27","26","25"]
    for val in reports["polluted"].values(): val["behavior"]=400
    assert shortlist(report)["arms"]==["vanilla"]

class Fast(JointEngine):
    def generate(self,messages,tools=None,max_tokens=1):
        return super().generate(messages,tools,1)

def check_server(tag,model):
    torch.manual_seed(21)
    net=tiny(model)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    r=rows(DATA)[0]
    msgs=r["polluted_context"]
    tools=r.get("current_tools") or r["tools"]
    for arm in [*ALL_GATES,"vanilla","m17_echo_triggered_loo"]:
        engine=Fast(net,tok,arm)
        txt,calls,meta=engine.generate(msgs[1:],tools)
        assert meta["mode"]==arm and meta["n_hist_tool_units"]>0
        for hook in engine._handles: hook.remove()
    mode=ALL_GATES[3]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)
        handler=make_handler(Fast(net,tok,mode),registry(tag)[:-3],path/"trace.jsonl")
        with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            env=dict(os.environ,BFCL_PROJECT_ROOT=td,OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1")
            save(path/"test_case_ids_to_generate.json",{cat:[cat+"_0"] for cat in CATS})
            cli=[env["BFCL_PYTHON"],HERE/"bfcl_joint.py"]
            sp.run(cli+["generate","--model",registry(tag),"--run-ids","--num-threads","1"],check=True,env=env,timeout=240)
            server.shutdown()
        counts=count_requests(path,mode,1)
        assert all(counts[c]["requests"]>0 for c in CATS)
        print("PASS tagged requests",tag,counts,flush=True)

if __name__=="__main__":
    check_picker()
    for tag,m in MODELS.items(): check_server(tag,m)
