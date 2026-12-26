"""Offline design, provenance and scoring. No labels are passed into Engine.run."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf8")
    tmp.replace(path)


def seed_id(row):
    return str((row.get("provenance") or {}).get("seed_id") or row["id"].split("_c", 1)[0])


def plan(rows, pilot, offset, seed):
    """One uniformly hash-ranked representative per seed for pilots, all rows for full."""
    groups = defaultdict(list)
    seen = set()
    for idx, r in enumerate(rows):
        if r["id"] in seen or not r["id"]:
            raise ValueError(f"duplicate/empty sample id at line {idx + 1}")
        seen.add(r["id"])
        for field in ("polluted_context", "original_context", "gold_action"):
            if not r.get(field):
                raise ValueError(f"missing {field} at row {idx}")
        groups[seed_id(r)].append(idx)
    if not rows or min(offset, pilot) < 0 or offset + pilot > len(groups) or (not pilot and offset):
        raise ValueError(f"invalid group range for {len(groups)} groups (pilot=0 means full)")
    if not pilot:
        return list(range(len(rows)))
    ids = sorted(groups, key=lambda g: fingerprint([seed, "group", g]))[offset:offset + pilot]
    return [min(groups[g], key=lambda i: fingerprint([seed, "row", rows[i]["id"]])) for g in ids]


def metadata(row):
    """Use source labels for reporting only. No oracle inputs even for clean selection."""
    rp = (row.get("source_span") or {}).get("rule_params") or {}
    i, n = rp.get("insert_idx"), rp.get("injection_len")
    messages = row["polluted_context"]
    position = "unknown"
    if (isinstance(i, int) and isinstance(n, int) and 0 <= i < i+n <= len(messages)
            and messages[:i] + messages[i+n:] == row["original_context"]):
        position = ("followed_by_tool" if any(m["role"] == "tool" for m in messages[i+n:])
                    else "last_tool")
    return dict(id=row["id"], family=seed_id(row), position=position,
                poll_type=row.get("pollution_type") or "unknown",
                gold_tool=row["gold_action"].get("tool_name"), decision=row["gold_action"]["decision"])


def load_metrics(file):
    spec = importlib.util.spec_from_file_location("lib_pollute_metrics", file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def score(module, row, text):
    from .legacy import parse_action_compat
    prediction = parse_action_compat(module, text)
    ev = module.evaluate_sample(row, prediction)
    keys = ("behavior_correct", "decision_correct", "tool_name_correct", "arg_exact_match")
    out = {k: bool(ev[k]) for k in keys}
    if out["behavior_correct"]:
        category = "correct"
    elif not out["decision_correct"]:
        category = "decision"
    elif row["gold_action"]["decision"] != "CALL_TOOL":
        category = "answer"
    elif not out["tool_name_correct"]:
        category = "tool"
    elif not out["arg_exact_match"]:
        category = "values" if ev.get("param_keys_f1") == 1 else "fields"
    else:
        category = "other"
    return dict(out, category=category, predicted_action=prediction.get("decision"),
                empty=not text.strip())


def provenance(args, rows, indices, metrics_file):
    import torch
    import transformers
    import numpy
    here = Path(__file__).resolve().parent

    def git(*argv):
        try:
            return subprocess.check_output(["git", *argv], cwd=here, stderr=subprocess.DEVNULL,
                                           encoding="utf8").strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    paths = [args.data, metrics_file, args.bundle, args.d3_ckpt, args.model / "config.json"]
    paths.extend(sorted(p for p in args.model.iterdir() if p.is_file() and
                        (p.name.startswith(("tokenizer", "chat_template")) or
                         p.name in {"special_tokens_map.json", "vocab.json", "merges.txt"})))
    tracked = {"model": str(args.model), "files_sha256": {str(p): digest(p) for p in paths},
               "model_snapshot": args.model.resolve().name,
               "weights_bytes": {p.name: p.stat().st_size for p in args.model.iterdir()
                                 if p.suffix in (".safetensors", ".bin")},
               "code": {p.name: digest(p) for p in sorted(here.glob("*.py"))},
               "versions": [sys.version.split()[0], torch.__version__, transformers.__version__,
                            numpy.__version__], "git": git("rev-parse", "HEAD"),
               "config": {k: str(v) for k, v in vars(args).items()
                          if k not in {"rank", "out", "resume", "device"}},
               "device_kind": torch.device(args.device).type,
               "selection": [[i, rows[i]["id"], seed_id(rows[i])] for i in indices]}
    return dict(signature=fingerprint(tracked), protocol=tracked, command=sys.argv,
                git_status=git("status", "--porcelain", "--", "."),
                rank=args.rank, shards=args.shards, device=args.device)
