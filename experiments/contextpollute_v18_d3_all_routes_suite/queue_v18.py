"""Single owner for v18. Run from steering-agent/ on Linux."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time
from datetime import datetime

D = Path(__file__).resolve().parent
PY = sys.executable
BASE = Path("results/contextpollute_v18_all_routes")
OLD = Path("results/contextpollute_v17_d3_replace")
CHECK = Path("logs/v18_checks/gpu")
DATA = Path("third_party/Contextpollute/data/test_ood_600.jsonl")
MODEL = os.environ.get("QWEN8B_MODEL", "models/Qwen3-8B")
SHARED = {"r1": "r1_lazy_reverse", "r2": "r2_attn_native", "r3": "r3_voi"}
NEW = ["r4_r6_r10", "r5_r7_r9", "r8_r12_r13", "r11"]
COMMON_MODES = ["vanilla", "r1_flip_replay"]
EXTRA17 = ["r2_attn_minus_entity", "r3_voi_gate_replay"]
EXTRA18 = ["r6_dual_track", "r12_default_age_recall"]
GPU_RUN = [PY, "-u", "-c", 'import sys,torch,runpy; torch.cuda.set_per_process_memory_fraction(0.90,0); sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")']
LOCKS = []


from gpu_slots import schedule, log


def lock(folder):
    folder.mkdir(exist_ok=True, parents=True)
    handle = (folder / "queue.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    LOCKS.append(handle)


def read_rows(file):
    with file.open(encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def cpu(*cmd):
    sp.run([PY, "-u", *map(str, cmd)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)


def script(key):
    return next(D.glob("run_" + key + "_*.py"))


def sync_file(src, dest):
    if not src.is_file():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if src.read_bytes() != dest.read_bytes():
            raise RuntimeError("refusing to replace " + str(dest))
        return
    tmp = dest.with_suffix(dest.suffix+".pending")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def train(folder):
    ckpt = folder/"voi_gate.pt"
    if ckpt.is_file() and ckpt.with_suffix(".calibration.json").is_file():
        return ckpt
    tasks = []
    for i in range(4):
        f = folder/f"shards/label.{i}.pt"
        if f.is_file() and f.stat().st_size:
            continue
        cmd = GPU_RUN + [script("r3"), "--model", MODEL, "--stage", "label", "--label-samples", 200,
                         "--num-shards", 4, "--shard-idx", i, "--offload-base-kv", "--voi-dataset", f]
        tasks.append((f"label.{i}", cmd, folder/f"logs/label.{i}.log", {}))
    schedule(tasks)
    cpu(D/"validate_ood.py", folder, "label", 4, 0, 200)
    cpu(script("r3"), "--stage", "fit", "--voi-dataset", folder/"voi_val_dataset.pt", "--voi-ckpt", ckpt)
    return ckpt


def evaluate(stage, reuse, pilot=False):
    shared = reuse and stage in SHARED and not pilot
    dest = BASE/(stage+"_qwen8b")
    folder = CHECK/stage if pilot else (OLD/(SHARED[stage]+"_qwen8b") if shared else dest)
    (folder/"shards").mkdir(parents=True, exist_ok=True)
    n, limit = (1, 1) if pilot else (4, 0)
    samples = read_rows(DATA)[:limit or 600]
    log("PILOT" if pilot else "OOD", stage, folder)
    args = []
    if stage == "r3":
        args = ["--stage", "eval", "--voi-ckpt", train(folder)]
    if stage == "r11":
        circuit = folder/"r11_head_circuit.json"
        if not circuit.exists():
            cmd = GPU_RUN + [script(stage), "--model", MODEL, "--stage", "calibrate",
                             "--cal-samples", (2 if pilot else 80), "--circuit-json", circuit]
            schedule([("calibrate."+stage, cmd, folder/"logs/calibrate.log", {})])
        json.loads(circuit.read_text())
        args = ["--stage", "eval", "--circuit-json", circuit]
    tasks = []
    for i in range(n):
        f = folder/f"shards/ood600.shard{i}.jsonl"
        expected = [(s["id"], view, s["provenance"]["seed_id"])
                    for s in samples[i::n] for view in ("polluted", "clean")]
        seen = [(s["sample_id"], s["view"], s["seed_id"]) for s in read_rows(f)] if f.exists() else []
        if expected[:len(seen)] != seen:
            raise ValueError("Check interrupted or incompatible shard "+str(f))
        log(stage, i, "valid rows", len(seen), "/", len(expected))
        if len(seen) == len(expected):
            continue
        cmd = GPU_RUN + [script(stage), "--model", MODEL, "--data", DATA, "--offload-base-kv",
                         "--max-samples", limit, "--num-shards", n, "--shard-idx", i,
                         "--resume", "--out", f] + args
        tasks.append((f"{stage}.{i}", cmd, folder/f"logs/{stage}.{i}.log", {}))
    schedule(tasks)
    cpu(D/"validate_ood.py", folder, stage, n, limit, 200)
    if shared:
        for name in ["ood600.jsonl", "ood600.summary.txt", "paired.json", "baseline_diff.json"]:
            sync_file(folder/name, dest/name)
        if stage == "r3":
            sync_file(folder/"voi_gate.calibration.json", dest/"voi_gate.calibration.json")
    log("VALIDATED", stage, "n", len(samples)*2, folder)


def bfcl(modes, reuse=False, pilot=False):
    tasks, outputs = [], []
    for mode in modes:
        root = CHECK if pilot else (OLD if reuse and mode in COMMON_MODES+EXTRA17 else BASE)
        arm = root/"bfcl_multiturn_qwen8b"/mode
        arm.mkdir(parents=True, exist_ok=True)
        outputs.append((mode, root, arm))
        if (arm/"verified.json").is_file():
            continue
        tasks.append(("BFCL."+mode, ["bash", D/"bfcl_round.sh", mode], arm/"round.log",
                      {"OUT_BASE": str(root.resolve()), "BFCL_PILOT": str(int(pilot))}))
    schedule(tasks)
    for mode, root, arm in outputs:
        cpu(D/"validate_bfcl.py", arm, int(pilot))
        if root == OLD and mode in COMMON_MODES:
            target = BASE/"bfcl_multiturn_qwen8b"/mode
            for f in sorted(arm.rglob("*")):
                if f.is_file() and (f.name in ("verified.json", "trace_summary.txt", "trace.jsonl")
                                    or f.relative_to(arm).parts[0] in ("result", "score")):
                    sync_file(f, target/f.relative_to(arm))
        log("BFCL VALIDATED", mode, arm)


def stop(*unused):
    raise SystemExit(130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", nargs="?", default="all_qwen8b",
                   choices=["all_qwen8b", "ood", "pilot", "bfcl", *SHARED, *NEW])
    p.add_argument("--reuse-v17", action="store_true")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    if not DATA.is_file() or not Path(MODEL).is_dir():
        raise RuntimeError("Start from the project root with local Qwen3-8B and OOD-600")
    os.environ.pop("V18_CPU_PILOT", None)
    os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    lock(BASE)
    if args.reuse_v17:
        lock(OLD)
    log("QUEUE", args.target, "reuse v17", args.reuse_v17, "model", MODEL)
    if args.target in [*SHARED, *NEW]:
        evaluate(args.target, args.reuse_v17)
        return
    if args.target in ("all_qwen8b", "ood"):
        for stage in SHARED:
            evaluate(stage, args.reuse_v17)
    if args.target != "bfcl":
        for stage in NEW:
            evaluate(stage, False, pilot=True)
    if args.target in ("all_qwen8b", "ood"):
        for stage in NEW:
            evaluate(stage, False)
    if args.target in ("all_qwen8b", "bfcl", "pilot"):
        bfcl(["vanilla"], pilot=True)
        if args.target != "pilot":
            modes = COMMON_MODES + (EXTRA17 if args.reuse_v17 else []) + EXTRA18
            bfcl(modes, args.reuse_v17)
    log("COMPLETE", args.target)


if __name__ == "__main__":
    main()
