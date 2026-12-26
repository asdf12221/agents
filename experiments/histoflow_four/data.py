"""Build input pairs and independent labels. Model-side records contain no oracle fields."""
from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import random
import re

ROLES = ("user", "assistant", "tool", "other")


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def controlled(n, split, seed):
    """Two requests, two orders per family. Only the third tool's item is changed."""
    rng = random.Random(f"{seed}-{split}")
    rows = []
    for i in range(n):
        sid = f"four-{split}-{seed}-{i}"
        src = rng.sample(list("ABCDEFGH"), 4)
        values = rng.sample(range(10), 4)
        item, other = rng.sample(range(100, 999), 2)
        order = rng.sample(range(4), 4)
        for rev in (False, True):
            for ask in (0, 1):
                def request(j):
                    return f"Give the code for item {item} at depot {src[j]}. Return a single digit."

                def messages(polluted):
                    history = []
                    for j in (order[::-1] if rev else order):
                        key = item if j < 2 or (polluted and j == 2) else other
                        history.append(dict(role="tool", name="lookup",
                                            content=f"Depot {src[j]} | item {key} | code {values[j]}"))
                    return history + [dict(role="user", content=request(ask))]

                rows.append(dict(id=f"{sid}-{int(rev)}-{ask}", seed_id=sid,
                                 pollution_type="competing_item", original_context=messages(False),
                                 polluted_context=messages(True), alternate_request=request(1 - ask),
                                 digit=values[ask]))
    return rows


def family(row):
    key = row.get("seed_id") or (row.get("provenance") or {}).get("seed_id")
    if key is None:
        raise ValueError("Need seed_id or provenance.seed_id for grouped splits")
    return str(key)


def messages(row, polluted):
    keys = ("polluted_context", "polluted_messages", "injected_context") if polluted else (
        "original_context", "clean_context", "clean_messages", "messages")
    for k in keys:
        if row.get(k):
            return row[k]
    raise ValueError(f"Missing history for {row['id']}")


def normalize(m):
    # Neither a fixed call identifier nor raw field order should solve the task.
    role = str(m["role"])
    body = m.get("content") or ""
    if not isinstance(body, str):
        body = canonical(body)
    calls = []
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", tc)
        args = f.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        calls.append([f.get("name", ""), args])
    if calls:
        body += " " + canonical(calls)
    return role, str(m.get("name") or ""), body.strip()


def record(row, polluted=False, strip_templates=False):
    msgs = [normalize(m) for m in messages(row, polluted)]
    if msgs[-1][0] != "user":
        raise ValueError(f"{row['id']}: final user request required")
    events, positions, system = [], [], []
    for pos, (role, tool, text) in enumerate(msgs[:-1]):
        if role == "system":
            system.append(text)
            continue
        if strip_templates and role == "tool":
            # BFCL synthetic metadata control. Preserve recorded arguments if present.
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
            if isinstance(obj, dict) and set(obj) <= {"tool", "status", "executed_args", "result"}:
                text = canonical({k: obj[k] for k in ("tool", "executed_args") if k in obj})
        events.append((role, tool, text))
        positions.append(pos)
    prompt = dict(system=system, tools=row.get("current_tools") or row.get("tools") or [],
                  history=events, request=msgs[-1][2], alternate=row.get("alternate_request"))
    return prompt, positions


def changed(clean, polluted):
    """Event indices in the polluted view. A pure deletion has no rankable target."""
    a, b = clean["history"], polluted["history"]
    return [k for tag, _, _, lo, hi in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if tag != "equal" for k in range(lo, hi)]


def groups(rows):
    index = defaultdict(list)
    uids = set()
    for row in rows:
        if not row.get("id") or row["id"] in uids:
            raise ValueError("Missing or repeated row id")
        uids.add(row["id"])
        index[family(row)].append(row)
    return index


def plan(train, test, seed, train_limit=0, test_limit=0, strip=False):
    """Limit by family, not row. Never read polluted inputs in fit or calibration."""
    tr, te = groups(train), groups(test)
    if tr.keys() & te.keys():
        raise ValueError("Train/test families overlap")
    if {r["id"] for r in train} & {r["id"] for r in test}:
        raise ValueError("Train/test IDs overlap")
    rng = random.Random(seed)
    # Ignore empty training histories before drawing the grouped calibration split.
    keys = sorted(k for k, rs in tr.items() if any(record(r)[0]["history"] for r in rs))
    held = sorted(te)
    rng.shuffle(keys)
    rng.shuffle(held)
    keys, held = keys[:train_limit or None], held[:test_limit or None]
    if len(keys) < 2 or not held:
        raise ValueError("Need >=2 train families and >=1 test family")
    n_cal = max(1, round(.2 * len(keys)))
    rows, seen = [], {}

    def register(p, split):
        key = digest(p)
        if key in seen and seen[key] != split:
            raise ValueError(f"Identical history crosses {seen[key]} and {split}")
        new = key not in seen
        seen[key] = split
        return new

    for i, sid in enumerate(keys):
        split = "cal" if i < n_cal else "fit"
        for r in tr[sid]:
            p, pos = record(r, strip_templates=strip)
            if not p["history"] or digest(p) in seen:
                continue
            if register(p, split):
                rows.append(dict(split=split, sid=sid, uid=r["id"], clean=p, clean_pos=pos))

    for sid in held:
        for r in te[sid]:
            a, ia = record(r, strip_templates=strip)
            b, ib = record(r, True, strip)
            if a["request"] != b["request"]:
                raise ValueError(f"{r['id']}: final request changed between views")
            register(a, "test")
            register(b, "test")
            explicit = r.get("polluted_msg_indices")
            positive = (changed(a, b) if explicit is None else
                        [i for i, pos in enumerate(ib) if pos in explicit])
            rows.append(dict(split="test", sid=sid, uid=r["id"], clean=a, clean_pos=ia,
                             polluted=b, polluted_pos=ib, positive=positive, digit=r.get("digit"),
                             kind=str(r.get("pollution_type", "unknown"))))
    return rows


def words(s):
    return set(re.findall(r"\w+", s.casefold()))


def overlap(a, b):
    return len(a & b) / max(len(a | b), 1)


def context(prompt, lengths):
    """Select peers from this view only, never by a known target, label or model score."""
    events = prompt["history"]
    query = words(prompt["request"])
    tokens = [words(x[2]) for x in events]
    features, peers = [], []
    for i, (role, tool, _) in enumerate(events):
        others = [j for j, (r, _, _) in enumerate(events) if j != i and r == role]
        matches = [j for j in others if tool and tool == events[j][1]]
        candidates = matches or others
        # Include all ties at the cutoff to avoid a preference for early messages.
        sim = {j: overlap(tokens[i], tokens[j]) for j in candidates}
        top = sorted(sim.values(), reverse=True)[:3]
        peers.append([j for j in candidates if sim[j] >= top[-1]])
        features.append([float((role if role in ROLES else "other") == r) for r in ROLES]
                        + [float(lengths[i]), float(len(query)), overlap(tokens[i], query)])
    return features, peers
