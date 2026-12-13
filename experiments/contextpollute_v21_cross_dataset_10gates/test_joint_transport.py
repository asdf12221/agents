"""CPU-only BFCL integration check with a no-call stub, never used for scoring the experiment."""
import tempfile, json, os, time, sys, threading, subprocess, argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contextpollute_v19_wed_locator_plus_d5"))
from mt_protocol import CATS, check_category
CATS=CATS[:2]

class Stub(BaseHTTPRequestHandler):
    count=0
    def do_POST(self):
        assert self.path=="/v1/chat/completions", self.path
        request=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["messages"]
        assert self.headers["X-BFCL-ID"].rsplit("_",1)[0] in CATS and self.headers["X-Attempt"] and int(self.headers["X-Request"])>=1
        Stub.count+=1
        msg={"role":"assistant","content":"Please clarify."}
        response=dict(id="test",object="chat.completion",model="Qwen/Qwen3-8B",created=int(time.time()),
                      choices=[dict(index=0,message=msg,finish_reason="stop")],
                      usage=dict(prompt_tokens=2,completion_tokens=2,total_tokens=4))
        body=json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--all-stub",action="store_true",help="Exercise ID resume and full checker in a temporary directory")
    full=ap.parse_args().all_stub
    with tempfile.TemporaryDirectory() as folder, HTTPServer(("127.0.0.1",0),Stub) as srv:
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        root=Path(folder)
        (root/"test_case_ids_to_generate.json").write_text(json.dumps({cat:[cat+"_0"] for cat in CATS}))
        env=dict(os.environ, BFCL_PROJECT_ROOT=folder, OPENAI_BASE_URL=f"http://127.0.0.1:{srv.server_port}/v1")
        cli=[sys.executable,str(Path(__file__).with_name("bfcl_joint.py"))]
        model=["--model",os.environ["TEST_BFCL_ID"]]
        subprocess.run(cli+["generate"]+model+["--run-ids","--num-threads","1"],env=env,check=True,timeout=180)
        assert Stub.count>0 and list((root/"result").rglob("*_result.json"))
        if full:
            subprocess.run(cli+["generate"]+model+["--test-category",",".join(CATS),"--num-threads","1"],env=env,check=True,timeout=1200)
        subprocess.run(cli+["evaluate"]+model+["--test-category",",".join(CATS)]+([] if full else ["--partial-eval"]),env=env,check=True,timeout=600)
        assert list((root/"score").rglob("*score.json"))
        for cat in CATS:
            print("checked",cat,check_category(root,cat,200 if full else 1)[0])
        print("PASS: two BFCL Multi-Turn categories, loopback generation and state grading")
