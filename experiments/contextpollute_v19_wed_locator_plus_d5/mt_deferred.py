"""Finish independent BFCL categories during a long-context hold.

The hold is explicit and temporary. It neither changes the four-category protocol
nor produces the full-run verified.json. Grading uses isolated, complete copies.
"""
import os
from pathlib import Path
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory

from gpu_slots import log
from mt_protocol import (ARMS, BFCL_ID, CATS, HERE, ROOT, check_category,
                         digest, locate, records, save)
from mt_recovery import reconcile

HELD = "multi_turn_long_context"
READY = tuple(c for c in CATS if c != HELD)
assert len(READY) == 3 and HELD in CATS


def pending(counts, hold):
    if set(counts) != set(CATS) or any(not 0 <= n <= 200 for n in counts.values()):
        raise ValueError("Unexpected category counts")
    if hold and not all(counts.values()):
        raise ValueError("Only an existing four-category run can be resumed on hold")
    return [cat for cat in (READY if hold else CATS) if counts[cat] < 200]


def copy_complete(src, dst):
    hashes = {}
    for cat in READY:
        if len(records(src, cat)) != 200:
            raise ValueError("Incomplete category: " + cat)
        path = locate(src, cat, "result")
        target = dst/path.relative_to(src)
        target.parent.mkdir(exist_ok=True, parents=True)
        hashes[cat] = digest(path)
        shutil.copyfile(path, target)
        if digest(target) != hashes[cat]:
            raise ValueError("Snapshot mismatch: " + cat)
    return hashes


def grade_ready(root=ROOT):
    # Called by the queue owner with no active workers after the three
    # independent categories have reached 200 real IDs each for all four arms.
    from mt_report import B, SEED, paired
    import numpy as np
    index = np.random.default_rng(SEED).integers(0, 200, size=(B, 200))
    report = dict(status="partial", held=HELD, categories=list(READY),
                  protocol_sha256=digest(root/"protocol.json"),
                  probe_sha256=digest(root/"probe.json"),
                  n_per_category=200, bootstrap=B, seed=SEED, arms={})
    scores = {}
    for mode in ARMS:
        src = root/mode
        audit = reconcile(src, mode)
        if audit["excluded"] or audit["dialogs"] != 600 + len(records(src, HELD)):
            raise ValueError("Incomplete categories or unresolved requests for " + mode)
        with TemporaryDirectory(prefix="bfcl_categories_", dir=src/"logs") as tmp:
            dst = Path(tmp).resolve()
            hashes = copy_complete(src, dst)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", BFCL_PROJECT_ROOT=str(dst),
                       OPENAI_BASE_URL="http://127.0.0.1:18280/v1")
            cmd = [env["BFCL_PYTHON"], HERE/"bfcl_local.py", "evaluate",
                   "--model", BFCL_ID, "--test-category", ",".join(READY)]
            with (src/"logs"/"independent_evaluate.log").open("ab") as out:
                sp.run(cmd, env=env, stdout=out, stderr=sp.STDOUT, check=True)
            scores[mode] = {}
            report["arms"][mode] = {}
            for cat in READY:
                result, failed = check_category(dst, cat)
                if result["result_sha256"] != hashes[cat] or digest(locate(src,cat,"result")) != hashes[cat]:
                    raise ValueError("Result changed during evaluation")
                scores[mode][cat] = np.array([int(f"{cat}_{i}" not in failed) for i in range(200)], dtype=np.int8)
                report["arms"][mode][cat] = result
                log("OFFICIAL CATEGORY", mode, cat, result["correct"], "/ 200")
    report["vs_vanilla"] = {m: {c: paired(scores[m][c]-scores[ARMS[0]][c], index)
                                 for c in READY} for m in ARMS[1:]}
    report["replay_vs_d5"] = {c: paired(scores[ARMS[3]][c]-scores[ARMS[2]][c], index)
                               for c in READY}
    save(root/"independent_categories.json", report)
    log("PAUSED", HELD, "pending, no full BFCL score")
