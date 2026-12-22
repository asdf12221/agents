"""One row per paired layout. An unassignable native edit leaves the output unchanged."""

from competition.metrics import signed
from recovery.metrics import outcome
from .contrasts import factorial, directions, split
from .window import TIMES, BRIDGE, NAMES, LINK


def late(pair):
    return int([x["choice"] for x in pair] == ["foil", "correct"])


def onset(series):
    # Index of the first block in a run of three. Absent runs are right-censored.
    for i in range(len(series) - 2):
        if all(series[i : i + 3]):
            return i
    return None


def traces(z, w, b, field, prefix):
    # Use a common positive final scale across both layouts, separately for each request.
    tw, tb = w[field], b[field]
    if not tw:
        return
    scales = [(x["scale"] + y["scale"]) / 2 for x, y in zip(tw, tb)]
    n = (len(tw[0]["lens"]) - 1) // 2
    z[prefix + "lens_error"] = max(r["error"] for r in tw + tb)
    stable = []
    previous = 0
    for j in range(2 * n + 1):

        def read(t):
            a, c = t
            x, y = a["lens"][j], c["lens"][j]
            return (
                (y - x) / 2,
                (x + y) / 2,
                (c["num"][j] * scales[1] - a["num"][j] * scales[0]) / 2,
                x < 0 < y,
            )

        wr, wb, wn, wl = read(tw)
        br, bb, bn, bl = read(tb)
        tag = prefix + str(j) + "_"
        z[tag + "dR"] = br - wr
        z[tag + "dB"] = bb - wb
        z[tag + "dWrite"] = bn - wn - previous
        previous = bn - wn
        z[tag + "backLate"] = int(bl)
        z[tag + "wideLate"] = int(wl)
        if j and not j % 2:
            stable.append(bl and not wl)
    first = onset(stable)
    z[prefix + "censored"] = int(first is None)
    if first is not None:
        z[prefix + "first"] = first
    z[prefix + "terminal"] = int(all(stable[-3:]))


def fixed(z, w, b):
    left, right = [{k: signed(v) for k, v in r["fixed"].items()} for r in (w, b)]
    for label, d in (("W", left), ("B", right)):
        for k, v in d["base"].items():
            z["fixed_" + label + "_" + k] = v
    for f in ("R", "B", "pref", "top", "C"):
        ww, bw, wb, bb = [left[k][f] for k in ("base", "H", "S", "all")]
        for k, v in factorial(ww, bw, wb, bb).items():
            z["fixed_" + f + "_" + k] = v
    z["shift"] = right["base"]["R"] - left["base"]["R"]
    for k in left:
        if k == "base":
            continue
        for f in ("R", "B", "C", "top", "candidate"):
            effects = directions(*[r[k][f] - r["base"][f] for r in (left, right)])
            for lab, v in effects.items():
                if f == "R" or lab.startswith("into"):
                    z["F_" + k + "_" + f + "_" + lab] = v
    for tag, t in (("W", left), ("B", right)):
        z["KV_interaction_" + tag] = split(
            *(t[k]["R"] for k in ("S", "viaK", "viaV", "base"))
        )
        for i in range(1, 7):
            for series in ("upto", "write", "read"):
                k = ("write" if series == "upto" and i == 1 else series) + str(i)
                z[series + str(i) + "_" + tag] = (1 if tag == "W" else -1) * (
                    t[k]["R"] - t["null" + k]["R"]
                )
        z["prefill_M_" + tag] = z["upto4_" + tag] - (1 if tag == "W" else -1) * (
            t["earlyLockM"]["R"] - t["nullEarlyLockM"]["R"]
        )


def rate(ends, label):
    return sum(x["choice"] == label for x in ends) / 2


def cells(z, w, b):
    for loc, r in zip(("W", "B"), (w, b)):
        y = r["base"]
        z[loc + "_history"] = r["meta"]["history"]
        z[loc + "_mirror"] = r["filler"][0][1]
        z[loc + "_position"] = r["meta"]["coords"][0]
        z[loc + "_eligible"] = int(r["eligible"])
        z[loc + "_actual"] = outcome(y)
        z[loc + "_late"] = late(y)
        for side, t in zip(("early", "late"), y):
            z[loc + "_" + side + "_choice"] = t["choice"]
        if r["eligible"]:
            z[loc + "_pre"] = ",".join(map(str, y[0]["pre"]))
            z.update({loc + "_" + k: v for k, v in signed(y).items()})
        for label in ("invalid", "other"):
            z[loc + "_" + label] = rate(y, label)
    z["loss"] = z["W_actual"] - z["B_actual"]
    z["lost"] = int(z["loss"] == 1)
    z["gained"] = int(z["loss"] == -1)
    z["target"] = z["lost"] * z["B_late"]
    z["matched"] = int(w["matched"])
    z["supported"] = int(w["supported"])
    if z["target"] and "B_C" in z:
        c = z["B_C"]
        z["stratum"] = "hard" if c <= -15 else "moderate" if c <= -5 else "near"
    if w["matched"]:
        z["natural_shift"] = z["B_R"] - z["W_R"]
        z["same_R_direction"] = int(z["natural_shift"] * z["shift"] > 0)
        for k in ("orth", "raw", "agreement"):
            z["anchor_" + k] = sum(g[k] for g in w["geometry"]) / 2
        for i, t in enumerate(TIMES):
            z[t + "_cos"] = sum(g["drift"][i] for g in w["geometry"]) / 2


def delivery(z, w, b):
    if not z["supported"]:
        return
    all_err = []
    all_cos = []
    leak = []
    for k in NAMES:
        values = [u["delivery"] for r in (w, b) for u in r["arms"][k]]
        for d, n, c, a in values:
            all_err.append(abs(n / d - 1))
            all_cos.append(c)
            if "_raw_" not in k:
                leak.append(abs(a))
        z[k + "_actual_dose"] = sum(v[1] for v in values) / 4
    z["max_error"] = max(all_err)
    z["min_cos"] = min(all_cos)
    z["max_leak"] = max(leak)
    z["delivery_ok"] = int(
        z["max_error"] <= 0.05 and z["min_cos"] >= 0.95 and z["max_leak"] <= 0.03
    )
    links = [x["delivery"] for k in LINK for r in (w, b) for x in r["arms"][k]]
    z["link_dose"] = sum(x[0] for x in links) / len(links)
    z["link_error"] = max(abs(n / d - 1) if d > 0 else 1 for d, n, c, a in links)
    z["link_min_cos"] = min(x[2] for x in links)
    z["link_leak"] = max(abs(x[3]) for x in links)
    z["link_ok"] = int(
        z["link_error"] <= 0.05 and z["link_min_cos"] >= 0.95 and z["link_leak"] <= 0.03
    )


def responses(z, w, b):
    for label, r in (("W", w), ("B", b)):
        for k in BRIDGE + NAMES + LINK:
            ends = r["arms"].get(k, r["base"])
            pref = label + "_" + k + "_"
            delta = outcome(ends) - z[label + "_actual"]
            z[pref + "net"] = delta
            z[pref + "rescue"] = int(delta > 0)
            z[pref + "harm"] = int(delta < 0)
            z[pref + "late"] = late(ends)
            for c in ("invalid", "other"):
                z[pref + c] = rate(ends, c)
            if k in r["arms"]:
                e = signed(ends)
                for c in ("C", "R", "B", "top", "candidate"):
                    z[pref + c] = e[c] - z[label + "_" + c]
    if w["matched"]:
        for f in ("R", "B", "C", "top", "net"):
            wi = z["W_H_" + f] + z["W_S_" + f]
            z["native_interaction_" + f] = z["W_all_" + f] - wi
            z["native_reverse_interaction_" + f] = (
                z["B_all_" + f] - z["B_H_" + f] - z["B_S_" + f]
            )

    # These are observed endpoints on the same two requests, not differences of marginal rates.
    def path(tag, to_w, to_b, ctrl_w, ctrl_b):
        def pair(a, b):
            return z["B_" + a + "_rescue"] * z["W_" + b + "_late"] * z["W_actual"]

        for key, layout, f, positive, control in (
            ("repair", "B", "net", to_w, ctrl_w),
            ("induce", "W", "late", to_b, ctrl_b),
            ("wide", "W", "net", to_w, ctrl_w),
        ):
            z[tag + "_" + key] = (
                z[layout + "_" + positive + "_" + f]
                - z[layout + "_" + control + "_" + f]
            )
        z[tag + "_joint"] = pair(to_w, to_b)
        z[tag + "_null_joint"] = pair(ctrl_w, ctrl_b)
        z[tag + "_reciprocal"] = z[tag + "_joint"] - z[tag + "_null_joint"]
        z[tag + "_closure"] = z[tag + "_repair"] - z[tag + "_wide"]
        z[tag + "_raw_closure"] = z["B_" + to_w + "_net"] - z["W_" + to_w + "_net"]

    path("early", "early", "early", "earlyNull", "earlyNull")
    path("via", "S", "S", "nullS", "nullS")
    path("remove", "cutNoise", "cutNoise", "cut", "cut")
    path("replay", "send", "send", "sendNoise", "sendNoise")
    for m in ("M", "A"):
        path("locked" + m, "early" + m, "early" + m, "earlyNull" + m, "earlyNull" + m)
        z["bridge_" + m] = z["early_reciprocal"] - z["locked" + m + "_reciprocal"]
    for t in TIMES:
        path(t, t + "_pulse_w", t + "_pulse_b", t + "_noise_w", t + "_noise_b")
        z[t + "_sign"] = z["B_" + t + "_pulse_w_net"] - z["B_" + t + "_pulse_b_net"]
    for m in ("M", "A"):
        path(
            "two" + m,
            "two_pulse" + m + "_w",
            "two_pulse" + m + "_b",
            "two_noise" + m + "_w",
            "two_noise" + m + "_b",
        )
        z["depend_" + m] = z["two_repair"] - z["two" + m + "_repair"]
    z["before_last"] = z["two_repair"] - z["last_repair"]
    z["before_five"] = z["two_repair"] - z["five_repair"]
    z["after_mid"] = z["two_repair"] - z["mid_repair"]
    z["safe_closure"] = z["B_two_pulse_w_net"] - z["W_two_pulse_w_rescue"]
    for t in TIMES:
        z[t + "_relative_repair"] = (
            z["B_" + t + "_relative_w_net"] - z["B_" + t + "_noiseRel_w_net"]
        )
    z["relative_time"] = z["two_relative_repair"] - z["last_relative_repair"]
    for k in ("local", "raw", "half"):
        z[k + "_time"] = z["B_two_" + k + "_w_net"] - z["B_last_" + k + "_w_net"]
    z["chain_hit"] = z["early_joint"] * z["two_joint"]
    z["chain_excess"] = z["chain_hit"] - z["early_null_joint"] * z["two_null_joint"]
    z["two_only"] = int(z["B_two_pulse_w_rescue"] and not z["B_last_pulse_w_rescue"])
    z["last_only"] = int(z["B_last_pulse_w_rescue"] and not z["B_two_pulse_w_rescue"])


def metrics(w, b):
    z = {
        k: w["meta"][k]
        for k in ("family", "schema", "v", "o", "alt", "gold", "foil", "source")
    }
    z["late_start"] = w["meta"]["coords"][1]
    fixed(z, w, b)
    cells(z, w, b)
    traces(z, w, b, "traces", "Fstep")
    traces(z, w, b, "natural", "Nstep")
    delivery(z, w, b)
    responses(z, w, b)
    return z
