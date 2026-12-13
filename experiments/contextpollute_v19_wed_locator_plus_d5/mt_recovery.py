"""Audit BFCL's single-thread request trace before resuming a stopped queue.

The official result files are read-only here. Never count a partially generated
dialog's requests a second time. Preserve the complete original trace locally.
"""
from collections import Counter
import json
import os
from pathlib import Path
import time

from mt_protocol import CATS, digest, records, save


def check_idle():
    # A detached worker can briefly outlive its queue after a shutdown.
    scripts = {"run_mt_arm.py", "serve_v19_wed_d5_bfcl_mt.py", "bfcl_local.py"}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid != os.getuid() or (p/"cwd").resolve() != Path.cwd():
                continue
            args = (p/"cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(Path(a).name in scripts and "contextpollute_v19_wed_locator_plus_d5" in a for a in args):
            raise RuntimeError("BFCL v19 worker still active: " + p.name)


def token_counts(r):
    return [int(p) for turn in r["input_token_count"] for p in turn]


def align(mode, groups, trace):
    """Official --run-ids smoke cases first, then serial full-category runs."""
    first = []
    rest = []
    for group in groups:
        for r in group:
            if r["id"].endswith("_0"):
                first.extend(token_counts(r))
            else:
                rest.append(r)
    # BFCL can reorder the four original smoke dialogs.
    n = len(first)
    if Counter(trace[:n]) != Counter(first):
        raise ValueError("Initial official requests do not match")
    kept = list(range(n))
    for r in rest:
        counts = token_counts(r)
        # First vanilla restart had 85 complete dialogs and exactly two
        # calls of base_82. Keep the later, complete attempt only.
        if (mode == "vanilla" and r["id"] == "multi_turn_base_82" and n == 661
                and counts[:2] == [5104, 5200] and trace[n:n+2] == counts[:2]
                and trace[n:n+len(counts)] != counts
                and trace[n+2:n+2+len(counts)] == counts):
            n += 2
        if trace[n:n+len(counts)] != counts:
            raise ValueError("Unresolved request mismatch at " + r["id"])
        kept.extend(range(n, n+len(counts)))
        n += len(counts)
    return kept


# Keep long-context work in the queue even when native length limits
# prevent one case from completing. Each category is an independent BFCL run.
ORDER = (CATS[0], CATS[2], CATS[3], CATS[1])


def ordered_groups(dest, groups):
    marker = dest/"generation_order.json"
    if not marker.exists():
        return groups
    plan = json.loads(marker.read_text())
    if plan["order"] != list(ORDER) or set(ORDER) != set(CATS):
        raise ValueError("BFCL category schedule changed")
    seen, pending = [], {}
    for cat, group in zip(CATS, groups):
        ids = plan["existing_ids"][cat]
        if not ids or [r["id"] for r in group[:len(ids)]] != ids:
            raise ValueError("Original completed IDs changed for " + cat)
        seen.append(group[:len(ids)])
        pending[cat] = group[len(ids):]
    return seen + [pending[c] for c in ORDER]


def plan_categories(dest):
    groups = [records(dest, c) for c in CATS]
    marker = dest/"generation_order.json"
    if not marker.exists():
        if any(not g for g in groups):
            raise ValueError("Initial official cases are required before splitting categories")
        initial = {c: [r["id"] for r in g] for c, g in zip(CATS, groups)}
        save(marker, dict(existing_ids=initial, order=list(ORDER)))
    ordered_groups(dest, groups)
    counts = {c: len(g) for c, g in zip(CATS, groups)}
    return [c for c in ORDER if counts[c] < 200]


def reconcile(dest, mode, *, apply=False):
    groups = [records(dest, c) for c in CATS]
    count = sum(map(len, groups))
    path = dest/"trace.jsonl"
    if not path.exists() and not count:
        return dict(dialogs=0, requests=0, excluded=0)
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(s) for s in lines]
    if any(r["mode"] != mode or r["triggered"] not in (0, 1) for r in rows):
        raise ValueError("Invalid trace for " + mode)
    tokens = [int(r["prompt_tokens"]) for r in rows]
    keep = align(mode, ordered_groups(dest, groups), tokens)
    summary = dict(dialogs=count, requests=len(keep), excluded=len(lines)-len(keep))
    if not summary["excluded"] or not apply:
        return summary
    # Require the queue lock in the caller and no worker for this run.
    check_idle()
    if not count or count == 800 and (not keep or keep[-1] != len(lines)-1):
        raise RuntimeError("Unexpected trace beyond completed dialogs")
    archive = dest/"logs"/"recovery"/str(time.time_ns())
    archive.mkdir(parents=True, exist_ok=False)
    backup = archive/"trace.before.jsonl"
    backup.write_bytes(raw)
    if backup.read_bytes() != raw or path.read_bytes() != raw:
        raise RuntimeError("Trace changed during recovery")
    excluded = sorted(set(range(len(lines))).difference(keep))
    tmp = archive/"trace.aligned.jsonl"
    tmp.write_bytes(b"".join(lines[i] for i in keep))
    save(archive/"audit.json", dict(summary, mode=mode, removed_zero_based=excluded,
                                 before_sha256=digest(backup), aligned_sha256=digest(tmp)))
    tmp.replace(path)
    return summary
