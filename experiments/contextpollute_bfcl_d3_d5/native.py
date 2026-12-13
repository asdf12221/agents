"""Qwen3-8B BFCL V4: add the original D3 arm, read the three existing arms only."""
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
import argparse
import fcntl
import json
import os
import signal
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "contextpollute_v19_wed_locator_plus_d5"
sys.path.insert(0, str(OLD))
from gpu_slots import GPUS, log, schedule
from mt_protocol import (ROOT as REF, BFCL_ID, CATS, MODEL, WED, digest, locate,
                         records, rows, save, check_category)
from mt_inputs import prepare, freeze
from mt_recovery import token_counts, reconcile, ORDER
from run_mt_arm import stop, CAP, invoke, shutdown

ROOT = Path("results/contextpollute_bfcl_d3_d5_qwen8b")
MODE = "d3_d5_neg4096"
PEERS = ("vanilla", "wed_gate_d5_neg4096", "wed_gate_d5_replay")
BF = os.environ.get("BFCL_PYTHON")


def read(path):
    return json.loads(path.read_text())


def protocol():
    from d3_model import DEC, D3, LIMIT, weights, MODE as actual
    weights()
    if MODE != actual or tuple(GPUS) != (0, 1, 2, 3):
        raise RuntimeError("Unexpected arm or GPU pool")
    frozen = prepare(BF, write=False)
    if frozen != read(REF/"protocol.json") or digest(WED) != read(REF/"probe.json")["sha256"]:
        raise RuntimeError("Mismatch with original BFCL controls")
    if read(MODEL/"config.json")["max_position_embeddings"] != LIMIT:
        raise ValueError("Changed context window")
    ref = read(REF/"independent_categories.json")
    if ref["protocol_sha256"] != digest(REF/"protocol.json") or ref["probe_sha256"] != digest(REF/"probe.json"):
        raise ValueError("Changed control protocol")
    for m in PEERS:
        if reconcile(REF/m, m)["excluded"]:
            raise ValueError("Control trace mismatch")
        for cat in ref["categories"]:
            path = locate(REF/m, cat, "result")
            if len(records(REF/m,cat)) != 200 or digest(path) != ref["arms"][m][cat]["result_sha256"]:
                raise ValueError("Changed control records")
    paths = [HERE / f for f in ("d3_model.py", "bfcl_d3.py", "native.py", "launch.sh")]
    paths += [OLD.parent/"contextpollute_v9_d3_rope/d3_rope_unified.py"]
    paths += [OLD / f for f in ("gpu_slots.py", "mt_protocol.py", "run_mt_arm.py", "mt_report.py")]
    return dict(model=BFCL_ID, mode=MODE, controls=list(PEERS), data=frozen["data"],
                bfcl_eval=frozen["bfcl_eval"], reference_protocol_sha256=digest(REF/"protocol.json"),
                reference_report_sha256=digest(REF/"independent_categories.json"),
                checkpoints={str(p):digest(p) for p in (DEC, D3)}, decision_layer=24,
                receipt_layers=[16,20], rank=64, state="full_state", call_threshold=0.5,
                d3_threshold=0.5, max_units=0, delta=-4096, start_layer_frac=0.15,
                max_position_embeddings=LIMIT, max_new_tokens=256, greedy=True,
                prefill_chunk=4096, offload_base_kv=True, truncate=False,
                source_sha256={p.name:digest(p) for p in paths})


def audit(dest, cat):
    completed = records(dest, cat)
    if not completed:
        return dict(n=0, requests=0, triggered=0)
    attempts = rows(dest/"attempts.jsonl")
    raw = (dest/"trace.jsonl").read_bytes()
    starts = [a["offset"] for a in attempts] + [len(raw)]
    if starts[0] != 0 or starts != sorted(starts):
        raise ValueError("Invalid trace offsets")
    latest = {a["id"]:i for i,a in enumerate(attempts)}
    requests = hits = 0
    for row in completed:
        i = latest[row["id"]]
        trace = [json.loads(s) for s in raw[starts[i]:starts[i+1]].splitlines()]
        if not trace or [r["prompt_tokens"] for r in trace] != token_counts(row):
            raise ValueError("Unmatched request sequence " + row["id"])
        for r in trace:
            if (r["mode"] != MODE or r["triggered"] != int(bool(r["selected"]))
                    or not 0 <= r["p_call"] <= 1 or (r["p_call"] < .5 and r["triggered"])
                    or any(not .5 <= p <= 1 for _,p in r["selected"])):
                raise ValueError("Invalid D3 trace")
            requests += 1
            hits += r["triggered"]
    return dict(n=len(completed), requests=requests, triggered=hits, trigger_pct=100*hits/requests)


def generate(dest, cat, port):
    path = dest/"logs"/("server." + str(time.time_ns()) + ".log")
    url = "http://127.0.0.1:" + port
    client = [BF, HERE/"bfcl_d3.py", "generate", "--model", BFCL_ID, "--num-threads", "1"]
    opener = build_opener(ProxyHandler({}))
    with path.open("wb") as out:
        server = sp.Popen([sys.executable, "-u", "-c", CAP, HERE/"d3_model.py", dest, port],
                          stdout=out, stderr=sp.STDOUT)
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError("Model startup failed " + str(path))
                if b"Serving " in path.read_bytes():
                    with opener.open(url+"/health", timeout=5) as r:
                        if json.load(r)["status"] == "ok":
                            break
                time.sleep(2)
            else:
                raise TimeoutError("Startup timeout")
            phases = [("generate", ["--test-category", cat])]
            if not records(dest,cat):
                save(dest/"test_case_ids_to_generate.json", {cat:[cat+"_0"]})
                phases.insert(0, ("first", ["--run-ids"]))
            for phase, args in phases:
                with (dest/"logs"/(phase+".log")).open("ab") as logfile:
                    child = sp.Popen(client + args, stdout=logfile, stderr=sp.STDOUT)
                    try:
                        while child.poll() is None:
                            if (dest/"overlength.json").exists():
                                return
                            if server.poll() is not None or b"Traceback (most recent call last)" in path.read_bytes():
                                raise RuntimeError("Inspect model service " + str(path))
                            time.sleep(.5)
                        if child.returncode:
                            raise sp.CalledProcessError(child.returncode, child.args)
                    finally:
                        stop(child)
                report = audit(dest, cat)
                if report["n"] != (1 if phase == "first" else 200):
                    raise RuntimeError("Incomplete " + phase)
                log(cat, phase, report)
        finally:
            stop(server)


def worker(cat):
    g, port = os.environ["GPU_IDS"], os.environ["BFCL_BASE_PORT"]
    if int(g) not in GPUS or os.environ["CUDA_VISIBLE_DEVICES"] != g or int(port) != 18280 + int(g):
        raise ValueError("Missing shared GPU lease configuration")
    dest = (ROOT/cat).resolve()
    if (dest/".env").exists():
        raise ValueError("Unexpected .env")
    os.environ.update(OPENAI_BASE_URL="http://127.0.0.1:"+port+"/v1", BFCL_PROJECT_ROOT=str(dest))
    freeze(ROOT/"protocol.json", protocol())
    if len(records(dest, cat)) < 200 and not (dest/"overlength.json").exists():
        generate(dest, cat, port)
    report = audit(dest, cat)
    if (dest/"overlength.json").exists():
        case = rows(dest/"attempts.jsonl")[-1]["id"]
        hold = dict(read(dest/"overlength.json"), id=case, completed=report)
        save(dest/"held.json", hold)
        log("HELD", hold)
        return
    if report["n"] != 200:
        raise ValueError("Incomplete, withholding score")
    invoke(BF, dest, "evaluate", ["--test-category", cat])
    result, _ = check_category(dest, cat)
    save(dest/"verified.json", dict(result, trace=report))
    log("OFFICIAL", cat, result["correct"], "/ 200")


def summarize():
    import numpy as np
    from mt_report import B, SEED, paired
    import tempfile
    import shutil
    index = np.random.default_rng(SEED).integers(0,200,size=(B,200))
    ref = read(REF/"independent_categories.json")
    report = dict(status="partial", protocol_sha256=digest(ROOT/"protocol.json"), categories={},
                  held={}, comparisons={}, bootstrap=B, seed=SEED, clusters=200)
    diffs = {m:[] for m in PEERS}
    for cat in CATS:
        dest = ROOT/cat
        if (dest/"held.json").exists():
            report["held"][cat] = read(dest/"held.json")
        if not (dest/"verified.json").exists():
            continue
        own, failed = check_category(dest, cat)
        own["trace"] = audit(dest, cat)
        if own != read(dest/"verified.json"):
            raise ValueError("D3 results changed")
        report["categories"][cat] = own
        if not all(len(records(REF/m, cat)) == 200 for m in PEERS):
            continue
        report["comparisons"][cat] = {}
        for m in PEERS:
            # Score an isolated copy. The v19 results and traces stay untouched.
            src = locate(REF/m, cat, "result")
            with tempfile.TemporaryDirectory(dir=dest/"logs") as tmp:
                dst = Path(tmp).resolve()
                target = dst/src.relative_to(REF/m)
                target.parent.mkdir(parents=True)
                shutil.copyfile(src, target)
                (dst/"logs").mkdir()
                os.environ.update(BFCL_PROJECT_ROOT=str(dst), OPENAI_BASE_URL="http://127.0.0.1:18280/v1")
                invoke(BF, dst, "evaluate", ["--test-category", cat])
                score, bad = check_category(dst, cat)
            if score["result_sha256"] != digest(src):
                raise ValueError("Reference changed")
            if cat in ref["categories"] and ref["arms"][m][cat]["correct"] != score["correct"]:
                raise ValueError("Reference scores disagree")
            diff = np.array([int(f"{cat}_{i}" in bad)-int(f"{cat}_{i}" in failed) for i in range(200)])
            diffs[m].append(diff)
            report["comparisons"][cat][m] = dict(control=score, d3_minus_control=paired(diff,index))
        save(ROOT/"progress.json", report)
    if len(report["categories"]) == 4 and not report["held"]:
        report.update(status="d3_complete", correct=sum(v["correct"] for v in report["categories"].values()), n=800)
        if len(report["comparisons"]) == 4:
            report.update(status="complete", overall={m:paired(np.stack(diffs[m]), index) for m in PEERS})
            save(ROOT/"verified.json", report)
    save(ROOT/"progress.json", report)
    log("REPORT", report["status"], sorted(report["categories"]), "held", sorted(report["held"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check","status","queue","report","worker"])
    p.add_argument("--category", choices=CATS)
    args = p.parse_args()
    if args.action == "worker":
        if not args.category:
            p.error("worker requires category")
        worker(args.category)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.action == "status":
        for cat in ORDER:
            dest = ROOT/cat
            state = next((read(dest/f) for f in ("held.json","overlength.json","verified.json") if (dest/f).exists()), {})
            log(cat, len(records(dest,cat)), "/200", state)
        return
    if args.action == "check":
        stamp = protocol()
        log("CHECK", MODE, stamp["model"], stamp["bfcl_eval"], stamp["checkpoints"], list(ORDER))
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(ROOT/"protocol.json", protocol())
        tasks = []
        if args.action == "queue":
            for cat in ORDER:
                dest = ROOT/cat
                (dest/"logs").mkdir(parents=True, exist_ok=True)
                if (dest/"overlength.json").exists() or (dest/"verified.json").exists():
                    log("RETAIN", cat)
                    continue
                n = audit(dest, cat)["n"]
                log("PENDING", cat, n, "/200")
                tasks.append((MODE+"."+cat, [sys.executable,"-u",HERE/"native.py","worker","--category",cat],
                              dest/"logs"/"worker.log",{}))
            if tasks:
                schedule(tasks)
        summarize()


if __name__ == "__main__":
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, shutdown)
    main()
