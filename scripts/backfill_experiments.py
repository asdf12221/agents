#!/usr/bin/env python3
"""Inspect the current ContextPollute campaign or queue its missing v11 jobs."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(os.environ.get("PROJECT_ROOT", "/home/jingyue/icml2027/projects/steering-agent"))
os.chdir(ROOT)
STATE = Path("results/contextpollute_backfill_20261212")
V11 = Path("experiments/contextpollute_v11_mechanistic_and_realworld")
ENV = Path("/home/jingyue/icml2027/.envs")
MODELS = {
    "qwen8b": "models/Qwen3-8B",
    "qwen4b": "models/Qwen3-4B",
    "hermes3_8b": "models/Hermes-3-Llama-3.1-8B",
    "llama31_8b": "/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct",
}
SUITES = ("banking", "workspace", "slack", "travel")
MODES = {"vanilla", "delete_and_shift", "d3_d5_rope4096", "d3_d2_log_prior"}
EXTRA = [("agentdojo", "qwen4b"), ("clean_causal", "hermes3_8b"),
         ("clean_causal", "llama31_8b"), ("delta_sweep", "qwen4b"),
         ("delta_sweep", "hermes3_8b")]


def result(name):
    return Path("results/contextpollute_" + name)


def live(session):
    return subprocess.run(["tmux", "has-session", "-t", "=" + session],
                          stderr=subprocess.DEVNULL).returncode == 0


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def complete_suite(folder, suite):
    for filename in (f"agentdojo_v11_{suite}.json", "agentdojo_v11.json"):
        modes = read_json(folder / filename).get(suite, {})
        if MODES <= set(modes):
            return True
    return False


def lines(path):
    try:
        with path.open("rb") as f:
            return sum(block.count(b"\n") for block in iter(lambda: f.read(1048576), b""))
    except FileNotFoundError:
        return 0


def progress(folder, name, goal, prefix=None):
    merged = folder / (name + ".jsonl")
    parts = list(folder.glob((prefix or name) + "_shard*.jsonl"))
    if merged.exists() and all(p.stat().st_mtime <= merged.stat().st_mtime for p in parts):
        n = lines(merged)
        label = "已合并" if n == goal else "数量异常"
    elif parts:
        n = sum(lines(p) for p in parts)
        label = "分片"
    else:
        return "等待"
    return f"{n}/{goal} {label}"


def inspect():
    print("Stage 3 · v13 机制实验")
    for tag in MODELS:
        folder = result("v13_rope_mech_" + tag)
        parts = ["exp9_slope"]
        if tag in ("qwen8b", "llama31_8b"):
            parts.insert(0, "part1_exps1_6")
        if tag == "qwen8b":
            parts[1:1] = ["part2_exps7_10", "part3_exps11_16"]
        print(" ", tag, " ".join(f"{p.split('_')[0]}={progress(folder,p,120)}" for p in parts))
    print("Stage 4 · Hermes BFCL", progress(result("v10_bfcl_hard_hermes3_8b"), "bfcl_v10", 400))
    print("  InjecAgent", " ".join(f"{t}={progress(result('v12_injecagent_zeroleak_'+t),'injecagent',2108)}" for t in MODELS))
    print("Stage 5 与补跑 · v11")
    for tag in MODELS:
        print(" ", tag, " ".join(f"{mode}={progress(result('v11_'+mode+'_'+tag),'ood600',600)}"
                                  for mode in ("clean_causal", "delta_sweep")))
    for tag in ("qwen8b", "qwen4b"):
        suites = sum(complete_suite(result("v11_agentdojo_" + tag), s) for s in SUITES)
        rev = progress(result("v11_reversible_" + tag), "reversible", 200, "rev")
        rag = read_json(result("v11_rag_" + tag) / "conflicting_rag.json")
        valid = sum(len(r["arms"]) == 3 and all("output" in a for a in r["arms"].values())
                    for r in rag.get("rows", []))
        mem = progress(result("v12_longmemeval_" + tag), "longmemeval", 78)
        print(f"  {tag} AgentDojo={suites}/4 reversible={rev} RAG原始输出={valid}/40 LongMemEval={mem}")
    status = STATE / "status"
    print("补跑队列", "在线" if live("cp_backfill_20261212") else "离线",
          status.read_text().strip() if status.exists() else "尚未启动")
    for log in sorted(STATE.glob("*.failed")):
        print("  失败", log.stem, log.read_text().strip())


def mark(message):
    line = time.strftime("%F %T ") + message
    print(line, flush=True)
    tmp = STATE / "status.tmp"
    tmp.write_text(line + "\n")
    tmp.replace(STATE / "status")


def worker(command, gpu, logfile):
    with logfile.open("a") as log:
        subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def run_job(mode, tag):
    folder = result(f"v11_{mode}_{tag}")
    folder.mkdir(exist_ok=True)
    common = ["--model", MODELS[tag], "--bundle", f"results/contextpollute_v4_{tag}/v4_method_bundle.pt",
              "--d3-ckpt", f"results/contextpollute_v7_elegant_{tag}/d3_listwise_gate.pt"]
    py = str(ENV / "commcp/bin/python")
    script = str(V11 / "run_clean_and_causal_audit.py")
    if mode != "agentdojo":
        src = Path("third_party/Contextpollute/data/test_ood_600.jsonl")
        ids = [json.loads(line)["id"] for line in src.open() if line.strip()]
        if len(set(ids)) != 600 or len(ids) != 600:
            raise ValueError("Unexpected OOD IDs")

    def valid(path, expected):
        try:
            with path.open() as f:
                records = [json.loads(line) for line in f]
            return [r["sample_id"] for r in records] == expected and all(r["arms"] for r in records)
        except (OSError, ValueError, KeyError):
            return False

    def part(i):
        log = STATE / f"{mode}_{tag}_{i}.log"
        if mode == "agentdojo":
            suite = SUITES[i]
            if complete_suite(folder, suite):
                return
            out = folder / f"agentdojo_v11_{suite}.json"
            worker([str(ENV / "agentdojo/bin/python"), "-u", str(V11 / "run_agentdojo_v11_d3_d5.py"),
                    *common, "--suites", suite, "--out", str(out)], i, log)
            if not complete_suite(folder, suite):
                raise ValueError(f"Incomplete suite {suite}")
            return
        shard = folder / f"ood600_shard{i}.jsonl"
        if not valid(shard, ids[i::4]):
            if shard.exists():
                shard.rename(STATE / f"{mode}_{tag}_{i}.{time.time_ns()}.partial")
            worker([py, "-u", script, *common, "--mode", mode, "--data", str(src),
                    "--num-shards", "4", "--shard-idx", str(i), "--offload-base-kv", "--out", str(shard)], i, log)
        if not valid(shard, ids[i::4]):
            raise ValueError(f"Invalid shard {i}")

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(part, range(4)))
    if mode != "agentdojo":
        output = folder / "ood600.jsonl"
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as f:
            for i in range(4):
                f.write((folder / f"ood600_shard{i}.jsonl").read_bytes())
        temp.replace(output)
        with output.with_suffix(".summary.txt").open("w") as report:
            subprocess.run([py, script, "--model", MODELS[tag], "--mode", mode, "--summarize-only",
                            "--out", str(output)], stdout=report, check=True)


def queue():
    STATE.mkdir(exist_ok=True)
    lock = (STATE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_OFFLINE="1")
    mark("等待主队列及 v15、v16 结束")
    while any(live(s) for s in ("cp_v15_20261212", "cp_v16_20261212")) or subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-f", "^bash (.*[/])?run_v13_all_master[.]sh$"],
            stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(45)
    errors = []
    for mode, tag in EXTRA:
        name = mode + "_" + tag
        mark("等待 GPU 0–3 " + name)
        while True:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True)
            memory = gpu.stdout.splitlines()[:4]
            if not gpu.returncode and len(memory) == 4 and all(m.strip().isdigit() and int(m) >= 22000 for m in memory):
                break
            time.sleep(45)
        mark("运行 " + name)
        fail = STATE / (name + ".failed")
        try:
            run_job(mode, tag)
            fail.unlink(missing_ok=True)
            mark("已核验 " + name)
        except Exception as exc:
            errors.append(name)
            fail.write_text(str(exc))
            mark("失败 " + name)
    mark("失败项目 " + ", ".join(errors) if errors else "补跑全部完成")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        raise SystemExit(queue())
    inspect()
