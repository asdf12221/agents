"""Paired raw checkpoint checks, family bootstrap, prespecified screens and cross-model overlap."""

from collections import Counter
import math
import numpy as np
from mechanisms.stats import read, write
from recovery.report import csv_out
from recovery.storage import read_batch
from retention.report import Estimates
from controlprobe.design import CELLS, cell
from .study import STAGES, LOCS
from .paths import fixed_specs
from .window import BRIDGE, NAMES, LINK, TIMES, depths
from .metrics import metrics

ONSET = tuple("upto" + str(i) + "_" + s for i in range(1, 7) for s in ("W", "B"))
MAIN = ("loss",) + ONSET + ("prefill_M_W", "prefill_M_B")
TARGET = (
    "early_induce",
    "early_repair",
    "early_reciprocal",
    "bridge_M",
    "remove_reciprocal",
    "replay_reciprocal",
    "two_repair",
    "two_induce",
    "two_reciprocal",
    "two_sign",
    "depend_M",
    "before_last",
    "before_five",
    "after_mid",
    "half_time",
    "local_time",
    "relative_time",
    "chain_excess",
)
PRIMARY = tuple(
    "all/" + x for x in MAIN + ("two_closure", "B_two_pulse_w_net", "safe_closure")
) + tuple("target/" + x for x in TARGET)
FOCUS = (
    MAIN
    + TARGET
    + (
        "matched",
        "supported",
        "lost",
        "gained",
        "target",
        "natural_shift",
        "shift",
        "W_actual",
        "B_actual",
        "W_late",
        "B_late",
        "W_eligible",
        "B_eligible",
        "W_invalid",
        "B_invalid",
        "W_other",
        "B_other",
        "fixed_W_candidate",
        "fixed_B_candidate",
        "delivery_ok",
        "link_ok",
        "two_closure",
        "two_raw_closure",
        "safe_closure",
        "chain_hit",
        "bridge_A",
        "depend_A",
        "two_only",
        "last_only",
        "raw_time",
        "early_joint",
        "early_null_joint",
        "remove_joint",
        "remove_null_joint",
        "replay_joint",
        "replay_null_joint",
        "via_reciprocal",
        "Fstepcensored",
        "Nstepcensored",
        "Fstepterminal",
        "Nstepterminal",
        "fixed_R_interaction",
        "native_interaction_R",
        "W_two_pulse_w_harm",
        "B_two_pulse_w_harm",
        "B_two_pulse_w_net",
        "W_two_pulse_b_late",
        "B_early_rescue",
        "W_early_late",
        "B_earlyNull_rescue",
        "W_earlyNull_late",
        "B_two_pulse_w_C",
        "B_last_pulse_w_C",
        "B_two_pulse_w_invalid",
        "W_two_pulse_w_invalid",
        "B_two_pulse_w_other",
        "W_two_pulse_w_other",
    )
    + tuple(
        t + "_" + k
        for t in TIMES
        for k in (
            "repair",
            "induce",
            "reciprocal",
            "joint",
            "null_joint",
            "sign",
            "closure",
            "relative_repair",
        )
    )
    + tuple(
        "B_" + t + "_" + k + "_w_rescue"
        for t in TIMES
        for k in ("pulse", "noise", "raw", "local", "half")
    )
)
FOCUS = tuple(dict.fromkeys(FOCUS))


def validate(batch, i, meta):
    n = meta["layers"]
    audit = meta["settings"]["audit"]
    by = {}
    for r in batch:
        m = r["meta"]
        k = cell(m)
        if k in by or (m["family"], m["d"], m["alt"], m["slot"], m["q"]) != (
            i,
            0,
            i % 2,
            1,
            m["o"],
        ):
            raise ValueError("Broken assignment")
        by[k] = r
        for s in (r["signature"], r["filler"]):
            if (
                len(s) != 2
                or s[0][1] != s[1][1]
                or s[0][3:] != s[1][3:][::-1]
                or s[0][0] == s[1][0]
            ):
                raise ValueError("Unpaired requests")
        sig = r["signature"]
        if (
            sig[0][:2] != [m["semantic"], m["history"]]
            or sig[0][1] == r["filler"][0][1]
            or any(a[2:] != b[2:] for a, b in zip(sig, r["filler"]))
        ):
            raise ValueError("Filler changed request")
        if audit:
            continue
        base = r["base"]
        if (
            len(base) != 2
            or any(t["semantic"] != s[0] for t, s in zip(base, sig))
            or r["eligible"]
            != (all(t["ok"] for t in base) and base[0]["pre"] == base[1]["pre"])
        ):
            raise ValueError("Broken natural replay")
        if set(r["fixed"]) != {x[0] for x in fixed_specs(n)}:
            raise ValueError("Incomplete prefill intervention")
        want = (set(BRIDGE) if r["matched"] else set()) | (
            set(NAMES + LINK) if r["supported"] else set()
        )
        if set(r["arms"]) != want or (r["supported"] and not r["matched"]):
            raise ValueError("Missing or ineligible natural intervention")
        for kind in ("arms", "fixed"):
            for name, ends in r[kind].items():
                if len(ends) != 2 or not all(
                    math.isfinite(t["margin"]) and ("tokens" in t) == (kind == "arms")
                    for t in ends
                ):
                    raise ValueError("Incomplete outcomes")
                if kind == "arms":
                    for side, t in enumerate(ends):
                        pre = base[side]["pre"]
                        if t["tokens"][: len(pre)] != pre or t["choice"] not in (
                            "correct",
                            "foil",
                            "other",
                            "invalid",
                        ):
                            raise ValueError("Edited natural prefix")
                        if name in NAMES + LINK:
                            dose = t["delivery"]
                            if (
                                len(dose) != 4
                                or not all(map(math.isfinite, dose))
                                or min(dose[:2]) < 0
                            ):
                                raise ValueError("Invalid delivered dose")
        if len(r["traces"]) != 2 or any(
            len(r[k]) != 2 * int(r["matched"]) for k in ("natural", "geometry")
        ):
            raise ValueError("Incomplete traces")
        for t in r["traces"] + r["natural"]:
            if (
                any(
                    len(t[k]) != 2 * n + 1 or not all(map(math.isfinite, t[k]))
                    for k in ("lens", "num")
                )
                or not t["scale"] > 0
            ):
                raise ValueError("Bad layer trace")
        if any(
            r["fixed"][a] != r["fixed"][b]
            for a, b in (("upto6", "S"), ("nullupto6", "nullS"), ("base", "viaLockA"))
        ):
            raise ValueError("Cache reconstruction mismatch")
    if set(by) != {(loc, *k) for loc in LOCS for k in CELLS}:
        raise ValueError("Missing physical pair")
    for key in CELLS:
        w, b = [by[(loc, *key)] for loc in LOCS]
        if (
            any(s[2:] != t[2:] for s, t in zip(w["signature"], b["signature"]))
            or w["meta"]["coords"][1] != b["meta"]["coords"][1]
            or w["meta"]["coords"][0] >= b["meta"]["coords"][0]
        ):
            raise ValueError("Not a layout-only contrast")
        if audit:
            continue
        matched = (
            w["eligible"]
            and b["eligible"]
            and w["base"][0]["pre"] == b["base"][0]["pre"]
        )
        if (
            any(z["matched"] != matched for z in (w, b))
            or w["geometry"] != b["geometry"]
            or w["supported"] != b["supported"]
        ):
            raise ValueError("Mismatch in assignment")
        for x, y in ((w, b), (b, w)):
            for j, k in (("base", "all"), ("H", "S")):
                if x["fixed"][j] != y["fixed"][k]:
                    raise ValueError("Inconsistent crossed cache")
            if matched:
                for j, k in (("base", "all"), ("H", "S")):
                    xx = x["base"] if j == "base" else x["arms"][j]
                    yy = y["arms"][k]
                    if any(
                        a[field] != b_[field]
                        for a, b_ in zip(xx, yy)
                        for field in ("margin", "mass", "top")
                    ):
                        raise ValueError("Inconsistent crossed digit readout")
        if w["supported"]:
            target = 0.08 * min(x for r in (w, b) for side in r["norms"] for x in side)
            if not target > 0:
                raise ValueError("Zero reference dose")
            for r in (w, b):
                for name in NAMES:
                    for side, t in enumerate(r["arms"][name]):
                        expected = target * (0.5 if "_half_" in name else 1)
                        depth, arm, _ = name.split("_")
                        if arm in ("relative", "noiseRel"):
                            expected = 0.08 * r["norms"][side][TIMES.index(depth)]
                        if not math.isclose(
                            t["delivery"][0],
                            expected,
                            rel_tol=1.0e-5,
                        ):
                            raise ValueError("Dose changed across arms")
    return by


def load(folder, code):
    m = read(folder / "manifest.json")
    c = m["settings"]
    if (
        m["hashes"] != code
        or (c["n"], c["seed"]) != STAGES[c["stage"]]
        or c["study"] != "path"
        or not (c["audit"] or m["weights"])
        or m["protocol_info"]["pulse"] != depths(m["layers"])
    ):
        raise ValueError("Nonidentical code or split")
    ids, rows, seen, counts = {}, {}, set(), Counter()
    for i in range(c["n"]):
        by = validate(read_batch(folder / f"{i:05d}.json.gz"), i, m)
        histories = {r[s][0][1] for r in by.values() for s in ("signature", "filler")}
        if seen & histories:
            raise ValueError("History reused across task families")
        seen.update(histories)
        for k, r in by.items():
            ids[i, k] = [r["signature"], r["filler"]]
            for t in r.get("base", []):
                counts[k[0] + "/" + t["reason"] + "/" + t["choice"]] += 1
        if not c["audit"]:
            for k in CELLS:
                rows[i, k] = metrics(by[("wide", *k)], by[("back", *k)])
    return m, ids, rows, counts


def quality(rows):
    out = {}
    for schema in ("code", "flag"):
        sub = [r for r in rows if r["schema"] == schema]
        for field in (
            "W_eligible",
            "B_eligible",
            "fixed_W_candidate",
            "fixed_B_candidate",
            "matched",
            "supported",
            "link_ok",
            "delivery_ok",
        ):
            out[schema + "/" + field] = sum(r.get(field, 0) for r in sub) / len(sub)
        for field in ("matched", "supported", "delivery_ok", "link_ok"):
            tgt = [r for r in sub if r["target"]]
            out[schema + "/target/" + field] = (
                sum(r.get(field, 0) for r in tgt) / len(tgt) if tgt else None
            )
    return out


def add(est, r, group, fields=FOCUS):
    for f in fields:
        if f not in (
            "family",
            "o",
            "v",
            "alt",
            "late_start",
            "W_position",
            "B_position",
        ) and isinstance(r.get(f), (float, int)):
            est.add(r["family"], group + "/" + f, r[f])


def screens(est, stats, m, q):
    n = m["settings"]["n"]
    rng = np.random.default_rng(49031)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=50000)
    tail = 0.025 / len(PRIMARY)
    out = {}
    for name in PRIMARY:
        v = stats.get(name, {})
        ci = None
        if "ci95" in v:
            a, b = (weights @ est.d[name]).T
            if (b > 0).mean() >= 0.99:
                ci = np.quantile(a[b > 0] / b[b > 0], [tail, 1 - tail]).tolist()
        f = name.split("/")[1]
        needs = []
        if f in ONSET or f.startswith("prefill_"):
            needs = ["fixed_W_candidate", "fixed_B_candidate"]
        elif f != "loss":
            needs = ["matched"]
            if not f.startswith(("early_", "bridge_")):
                needs += [
                    "supported",
                    "link_ok"
                    if f.startswith(("remove_", "replay_"))
                    else "delivery_ok",
                ]
        keys = [s + "/" + k for s in ("code", "flag") for k in needs]
        if name.startswith("target/"):
            keys += [s + "/target/" + k for s in ("code", "flag") for k in needs]
        failed = [k for k in keys if q[k] is None or q[k] < 0.95]
        ok = (
            m["settings"]["stage"] == "validate"
            and v.get("families", 0) >= 32
            and ci is not None
            and not failed
        )
        # Reserve a 0.5 logit minimum for onset in the primary model, 0 for the other effects.
        threshold = 0.5 if f in ONSET else 0
        decision = (
            "not_evaluable"
            if not ok
            else "aligned"
            if ci[0] > threshold
            else "opposite"
            if ci[1] < 0
            else "unresolved"
        )
        out[name] = dict(
            ci_familywise=ci, failed=failed, threshold=threshold, screen=decision
        )
    onset = None
    for i in range(1, 6):
        if all(
            out[f"all/upto{j}_{s}"]["screen"] == "aligned"
            for s in ("W", "B")
            for j in (i, i + 1)
        ):
            onset = i
            break
    return dict(
        primary_model=m["primary_model"], tests=out, first_supported_prefix=onset
    )


def report(folder, code):
    m, _, rows, counts = load(folder, code)
    if m["settings"]["audit"]:
        raise ValueError("No outcomes in tokenizer-only audit")
    est = Estimates(m["settings"]["n"])
    for r in rows.values():
        add(est, r, "all", r)
        add(est, r, r["schema"])
        for k in ("lost", "target", "matched", "supported", "delivery_ok", "link_ok"):
            if r.get(k):
                add(est, r, k)
        if r["target"]:
            add(est, r, "target_" + r["schema"])
            add(est, r, "target_" + r.get("stratum", "unmeasured"))
            for k in ("matched", "delivery_ok", "link_ok"):
                if r.get(k):
                    add(est, r, "target_" + k)
            add(
                est,
                r,
                "target",
                [k for k in r if k.startswith(("Fstep", "Nstep")) and k not in FOCUS],
            )
        if r["W_actual"]:
            add(est, r, "wide_success")
        if r["B_actual"]:
            add(est, r, "back_success")
    q = quality(rows.values())
    stats = est.finish()
    screen = screens(est, stats, m, q)
    csv_out(folder / "pairs.csv", list(rows.values()))
    write(
        folder / "summary.json",
        dict(coverage=q, diagnostics=counts, metrics=stats, screen=screen),
    )
    print(
        folder,
        q,
        "first supported prefix",
        screen["first_supported_prefix"],
        flush=True,
    )


def compare(left, right, out, code):
    a, ids, x, _ = load(left, code)
    b, other, y, _ = load(right, code)
    if ids != other or any(
        a[k] != b[k] for k in ("settings", "hf", "torch", "implementation")
    ):
        raise ValueError("Mismatched task or runtime")
    c = a["settings"]
    if c["audit"]:
        print("Matched crossed tasks", len(ids), flush=True)
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Duplicate model")
    est = Estimates(c["n"])
    for key, r in x.items():
        s = y[key]
        common = {
            k: min(r.get(k, 0), s.get(k, 0))
            for k in ("matched", "supported", "target", "delivery_ok", "link_ok")
        }
        for k, v in common.items():
            est.add(r["family"], "overlap/" + k, v)
        diff = {k: r[k] - s[k] for k in FOCUS if k in r and k in s}
        diff["family"] = r["family"]
        add(est, diff, "all")
        add(est, diff, r["schema"])
        for k in ("matched", "delivery_ok", "target"):
            if common[k]:
                add(est, diff, "both_" + k)
        if common["target"] and common["delivery_ok"]:
            add(est, diff, "target_dose_matched")
        if common["target"] and common["link_ok"]:
            add(est, diff, "target_link_matched")
    dest = (
        out
        / "comparison"
        / left.name
        / (left.parent.name + "_minus_" + right.parent.name)
    )
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "comparison.json",
        dict(
            left=a,
            right=b,
            metrics=est.finish(),
            coverage=[quality(t.values()) for t in (x, y)],
        ),
    )
    print(dest, flush=True)
