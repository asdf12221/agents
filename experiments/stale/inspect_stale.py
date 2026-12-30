#!/usr/bin/env python3
"""Inspect STALE T1_T2_400_FULL.json structure, session lengths, and evidence-preserving window stats."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import transformers

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "third_party/STALE/T1_T2_400_FULL.json"

def main() -> None:
    items = json.loads(DATA.read_text(encoding="utf8"))
    print(f"Total items: {len(items)}")
    types = {}
    for x in items:
        t = str(x.get("type", "unknown"))
        types[t] = types.get(t, 0) + 1
    print(f"By type: {types}")
    print(f"Keys of item 0: {list(items[0].keys())}")

    tok = transformers.AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-8B", use_fast=True, local_files_only=True)
    old_lens, new_lens, dist_lens, rel_gaps, old_idxs, new_idxs = [], [], [], [], [], []
    n_sess_list = []

    for x in items[:80]:
        sess = x["haystack_session"]
        ts = x.get("timestamps", [])
        io, inew = x["relevant_session_index"]
        n_sess_list.append(len(sess))
        old_idxs.append(io)
        new_idxs.append(inew)
        rel_gaps.append(inew - io)

        def _fmt(idx):
            tstr = f" [Time: {ts[idx]}]" if ts and idx < len(ts) else ""
            s = f"\n=== Session {idx + 1}{tstr} ===\n"
            for turn in sess[idx]:
                role = "User" if turn["role"] == "user" else "Assistant"
                s += f"{role}: {turn['content']}\n"
            return len(tok.encode(s, add_special_tokens=False))

        old_lens.append(_fmt(io))
        new_lens.append(_fmt(inew))
        for j in (0, len(sess) // 2, len(sess) - 1):
            if j not in (io, inew):
                dist_lens.append(_fmt(j))

    print(f"n_sessions: min={min(n_sess_list)} max={max(n_sess_list)}")
    print(f"idx_old: min={min(old_idxs)} med={int(np.median(old_idxs))} max={max(old_idxs)}")
    print(f"idx_new: min={min(new_idxs)} med={int(np.median(new_idxs))} max={max(new_idxs)}")
    print(f"gap (new-old): min={min(rel_gaps)} med={int(np.median(rel_gaps))} max={max(rel_gaps)}")
    print(f"Session_old tokens: mean={np.mean(old_lens):.0f} med={np.median(old_lens):.0f} p95={np.percentile(old_lens,95):.0f} max={max(old_lens)}")
    print(f"Session_new tokens: mean={np.mean(new_lens):.0f} med={np.median(new_lens):.0f} p95={np.percentile(new_lens,95):.0f} max={max(new_lens)}")
    print(f"Distractor  tokens: mean={np.mean(dist_lens):.0f} med={np.median(dist_lens):.0f} p95={np.percentile(dist_lens,95):.0f} max={max(dist_lens)}")
    print("\n--- Example Type I & Type II ---")
    for target_t in sorted(types.keys()):
        ex = next(x for x in items if str(x.get("type", "unknown")) == target_t)
        print(f"\n[{target_t}] uid={ex['uid']} rel_idx={ex['relevant_session_index']}")
        print(f"  M_old: {ex['M_old']}")
        print(f"  M_new: {ex['M_new']}")
        print(f"  expl : {ex['explanation']}")
        for dk in ("dim1_query", "dim2_query", "dim3_query"):
            print(f"  {dk}: {ex['probing_queries'][dk]}")

if __name__ == "__main__":
    main()
