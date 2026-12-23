"""Paired, family-level feasibility estimates. Never pool models or drop failed calls."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .tasks import STAGES, VIEWS
from .study import validate, names
from recovery.storage import read_batch
from design import digest, dump


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def wins(pair):
    return int(all(r["choice"] == "correct" for r in pair))


def both_late(pair):
    return int(pair[0]["choice"] == "rival" and pair[1]["choice"] == "correct")


def contrasts(arms):
    pairs = [(a, "base") for a in arms if a != "base"]
    for a, refs in {
        "private": ("full", "direct", "sham"),
        "hybrid": ("full", "private"), "replay110": ("full",),
        "bridge": ("replay",), "flow": ("linear", "mlp", "mean", "flow_success"),
        "flow_matched": ("flow_success",), "flow_gated": ("flow",),
        "adaptive": ("phase_neg", "phase_pos", "phase_reverse", "phase_other", "phase_digit")
    }.items():
        pairs.extend((a, b) for b in refs if a in arms and b in arms)
    return pairs


def paired(left, right, boot):
    # One row per family, equally many trials per family by construction.
    d = left.astype(float) - right
    out = dict(gain=int((d > 0).sum()), loss=int((d < 0).sum()), n=d.size,
               families=len(d), delta=float(d.mean()), ci95=None)
    if len(d) > 1:
        resampled = boot @ d.mean(1) / len(d)
        out["ci95"] = np.quantile(resampled, [0.025, 0.975]).tolist()
    return out


def auc(scores, labels):
    # Ties count one half. Descriptive diagnostic on matched back calls.
    pos = np.asarray([x for x, y in zip(scores, labels) if y])
    neg = np.asarray([x for x, y in zip(scores, labels) if not y])
    result = dict(positive=len(pos), negative=len(neg), auc=None)
    if len(pos) and len(neg):
        result["auc"] = float(((pos[:, None] > neg).mean()
                              + 0.5 * (pos[:, None] == neg).mean()))
    return result


def screen(result, studies):
    """Pilot triage only. All margins are frozen before looking at any real run."""
    matched, train = result["matched"], result["training"]
    back = result["views"]["back"]
    tests = {}
    for sid, arm, refs in [
        ("3", "private", ("full", "direct", "sham")),
        ("4", "flow", ("mean", "linear", "mlp")),
        ("5", "adaptive", ("phase_pos", "phase_neg", "phase_reverse", "phase_other"))
    ]:
        if sid not in studies:
            continue
        if result["stage"] == "smoke":
            tests[sid] = dict(status="smoke_only")
            continue
        missing = []
        if min(matched["clean_correct"], matched["join_flag_correct"]) < 64:
            missing.append("limited_preservation_controls")
        if matched["induced_families"] < 16:
            missing.append("limited_induced_errors")
        if sid == "3" and back["eligible_pairs"] < 0.9 * result["families"] * 4:
            missing.append("low_paired_coverage")
        if sid == "4" and train.get("status") != "trained":
            missing.append("limited_supervision")
        if missing:
            tests[sid] = dict(status="insufficient_support", reasons=missing)
            continue
        checks = {ref: back["paired"][arm+"-"+ref]["delta"] > 0 for ref in refs}
        stats = matched["arms"][arm]
        checks.update(gain=back["paired"][arm+"-base"]["delta"] >= 0.03,
                      induced_rescue=stats["rescued"] > 0,
                      clean=stats["clean_harm"] <= 0.02 * matched["clean_correct"],
                      flag=stats["flag_harm"] <= 0.05 * matched["join_flag_correct"])
        tests[sid] = dict(status="advance" if all(checks.values()) else "review",
                          checks=checks)
    if "4" in studies and result["stage"] != "smoke":
        key = "flow_matched-flow_success"
        tests["failed_supervision"] = (
            dict(delta=back["paired"][key]["delta"],
                 support=train["matched_failure_families"] >= 16)
            if key in back["paired"] else dict(delta=None, support=False))
    return tests


def summarize(rows, arms, n):
    boot = np.random.default_rng(2578198).multinomial(n, np.full(n, 1/n), size=5000)
    lookup = defaultdict(dict)
    groups = defaultdict(list)
    table = []
    for row in rows:
        m = row["meta"]
        view = m["view"]
        lookup[m["family"], m["v"], m["o"]][view] = row
        groups[view].append(row)
        diag = row.get("phase", {})
        probe = diag.get("probes", {}).get("0", {})
        for arm in arms:
            a, b = row["arms"][arm]
            table.append(dict(family=m["family"], v=m["v"], o=m["o"], view=view,
                              schema=m["schema"], source_early=m["source"], arm=arm,
                              early=a["choice"], late=b["choice"], eligible=int(row["eligible"]),
                              early_flag=int(a["flag"]), late_flag=int(b["flag"]),
                              early_mark=int(a["mark"]), late_mark=int(b["mark"]),
                              boundary_early=row["boundaries"][0], boundary_late=row["boundaries"][1],
                              offset=diag.get("offset"), risk=probe.get("risk"),
                              request=probe.get("request"), position=probe.get("position")))
    comparisons = contrasts(arms)
    views = {}
    for view in VIEWS:
        group = groups[view]
        counts = {}
        values = {}
        for arm in arms:
            outcomes = [r["arms"][arm] for r in group]
            calls = [x for p in outcomes for x in p]
            counts[arm] = dict(pairs=len(group), both_correct=sum(map(wins, outcomes)),
                               both_late=None if view.startswith("clean") else sum(map(both_late, outcomes)),
                               calls=len(calls), flag_correct=sum(x["flag"] for x in calls),
                               mark_correct=sum(x["mark"] for x in calls),
                               **{k: sum(x["choice"] == k for x in calls)
                                  for k in ("correct", "other", "invalid", "rival")})
            values[arm] = np.array(list(map(wins, outcomes))).reshape(n, -1)
        views[view] = dict(counts=counts, eligible_pairs=sum(r["eligible"] for r in group),
                           boundaries=sum(v is not None for r in group for v in r["boundaries"]),
                           paired={a+"-"+b: paired(values[a], values[b], boot)
                                   for a, b in comparisons})
        if "adaptive" in arms:
            views[view]["phase_choices"] = {
                k: sum(int(np.sign(r["phase"]["offset"])) == j for r in group)
                for j, k in ((0, "keep"), (-1, "negative"), (1, "positive"))}
    # In clean0 only request 0 matches the original label. Vice versa for clean1.
    selected = [(g["back"], g["clean"+str(s)], g["join"], s)
                for g in lookup.values() for s in (0, 1)]

    def array(j, arm, key, label):
        return np.array([t[j]["arms"][arm][t[3]][key] == label
                         for t in selected]).reshape(n, -1)

    clean = array(1, "base", "choice", "correct")
    flag = array(2, "base", "flag", True)
    induced = clean & array(0, "base", "choice", "rival")
    matched = dict(calls=clean.size, clean_correct=int(clean.sum()), induced_rivals=int(induced.sum()),
                   induced_families=int(induced.any(1).sum()), join_flag_correct=int(flag.sum()),
                   arms={})
    for arm in arms:
        saved = induced & array(0, arm, "choice", "correct")
        new_clean = array(1, arm, "choice", "correct")
        new_flag = array(2, arm, "flag", True)
        matched["arms"][arm] = dict(rescued=int(saved.sum()), clean_harm=int((clean & ~new_clean).sum()),
                                    flag_harm=int((flag & ~new_flag).sum()),
                                    clean_effect=paired(new_clean, clean, boot),
                                    flag_effect=paired(new_flag, flag, boot))
    if "adaptive" in arms:
        risks = [t[0]["phase"]["probes"]["0"]["risk"] for t in selected]
        # Exclude format/other errors from this explicitly conditional contrast.
        mask = clean & (induced | array(0, "base", "choice", "correct"))
        matched["phase_risk_rival_vs_correct"] = auc(np.array(risks)[mask.ravel()], induced[mask])
    if "bridge" in arms:
        rescued = [r for r in groups["back"] if not wins(r["arms"]["base"]) and wins(r["arms"]["replay"])]
        successful = [r for r in rescued if wins(r["arms"]["bridge"])]
        matched["teacher_pairs_back"] = dict(base_failures=sum(1-wins(r["arms"]["base"])
                                                               for r in groups["back"]),
                                             replay_rescued=len(rescued), bridge_retained=len(successful),
                                             full_still_wrong=sum(1-wins(r["arms"]["full"])
                                                                  for r in successful))
    cost = {k: np.sum([r[k] for r in rows], 0).tolist()
            for k in ("base_cost", "writes_cost", "phase_cost", "seconds")}
    return dict(views=views, matched=matched, cost=cost), table


def report(folder, code):
    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if meta["hashes"] != code or meta["schedule"] != list(STAGES[cfg["stage"]]):
        raise ValueError("Source or schedule mismatch. Use the original revision")
    training = {}
    if "4" in cfg["studies"] and not cfg["audit"]:
        training = read(folder / "training.json")
    students = training.get("methods", [])
    train_n, _, n, _ = meta["schedule"]
    rows, seen = [], set()
    for split, size in (("train", train_n), ("test", n)):
        if split == "train" and "4" not in cfg["studies"]:
            continue
        for i in range(size):
            batch = read_batch(folder / split / f"{i:05d}.json.gz")
            validate(batch, cfg, split, i, students)
            if split == "test":
                if any(r["meta"]["history"] in seen for r in batch):
                    raise ValueError("Training and evaluation histories overlap")
                rows.extend(batch)
            else:
                seen.update(r["meta"]["history"] for r in batch)
    # Hash semantic keys, not model-specific token IDs or lengths.
    data_id = digest([tuple(row["meta"][k] for k in
                            ("family", "seed", "v", "o", "view", "schema", "source", "item",
                             "history", "gold"))
                      for row in rows])
    result = dict(stage=cfg["stage"], families=n, test_pairs=len(rows),
                  test_tasks=data_id, training=training, audit=cfg["audit"])
    if not cfg["audit"]:
        scores, table = summarize(rows, names(cfg["studies"], students), n)
        result.update(scores)
        result["screen"] = screen(result, cfg["studies"])
        write(folder / "pairs.csv", table)
    dump(folder / "summary.json", result)
    print(folder / "summary.json", flush=True)
    return result


def combine(folders, out, code):
    """Same keys across models. Export small tables, never weights or generated tokens."""
    out.mkdir(parents=True, exist_ok=True)
    first, compact, seen = None, [], set()
    for folder in folders:
        result = report(folder, code)
        cfg = read(folder / "manifest.json")["settings"]
        key = (result["test_tasks"], *(cfg[k] for k in
               ("stage", "studies", "audit", "step", "eps", "limit", "epochs", "chunk")))
        model = folder.parent.name
        if (first is not None and key != first) or model in seen:
            raise ValueError("Unmatched runs or duplicate model names")
        first = key
        seen.add(model)
        if cfg["audit"]:
            continue
        back = result["views"]["back"]
        for name, d in back["paired"].items():
            ci = d["ci95"] or [None, None]
            compact.append(dict(model=model, contrast=name, families=d["families"], pairs=d["n"],
                                gains=d["gain"], losses=d["loss"], delta=d["delta"],
                                lo=ci[0], hi=ci[1], eligible=back["eligible_pairs"],
                                supervision=result["training"].get("status")))
    tag = folders[0].name
    if compact:
        write(out / (tag+".csv"), compact)
    path = out / (tag+".zip")
    tmp = path.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        if compact:
            archive.write(out / (tag+".csv"), tag+".csv")
        for folder in folders:
            for k in ("manifest.json", "summary.json", "training.json", "pairs.csv"):
                if (folder / k).exists():
                    archive.write(folder / k, folder.parent.name+"/"+tag+"/"+k)
    tmp.replace(path)
    print(path, flush=True)
