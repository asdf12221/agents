"""Training-reference selection, family-disjoint calibration, and stratified evaluation."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import numpy as np


from action_control.intervene import correct, natural
from action_control.report import both_late

from . import FIELD_TO_ID, ROLE_COMPETE, ROLE_USE
from .features import extract_pair_trajectories
from .flow_model import RoleCalibrator, RoleFlowModel


SCORERS = ("vel_mid", "vel_data", "cnf_nll", "latent_norm")


def compute_auroc(labels: list, scores: list):
    """Exact rank-based AUROC (Mann-Whitney U); returns None if single-class."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) != len(s) or not np.isfinite(s).all():
        raise ValueError("Invalid AUROC inputs")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos = float(ranks[y_sorted == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def collect_role_records_one(ctx, sample, layers: list = None, with_intervention=False):
    """Extract pre-generation counterfactual event trajectories for one paired sample."""
    meta, ids, events, tasks = sample
    cut = meta["cut"]
    ctx.start(ids[0], cut)
    tails = [x[cut:] for x in ids]
    base, pair = zip(*(natural(ctx, t, events, task) for t, task in zip(tails, tasks)))
    prefix_aligned = bool(all(pair) and pair[0].pre == pair[1].pre)
    both_ok = bool(correct(base) and prefix_aligned)

    # Only use the two primary competing historical events (events[:2])
    cand_events = [list(events[0]), list(events[1])]
    sides = []
    for side, (tail, task, st, res) in enumerate(zip(tails, tasks, pair, base)):
        if st is None:
            sides.append(None)
            continue
        rival_tail = tails[1 - side]
        tr = extract_pair_trajectories(
            ctx,
            tail=tail,
            rival_tail=rival_tail,
            pre=st.pre,
            events=cand_events,
            layers=layers,
            temp_js=3.0,
        )
        if with_intervention:
            from .methods import intervention_response
            from .features import probe_layers
            responses = intervention_response(ctx, tail, st.pre, cand_events,
                                              layers or probe_layers(len(ctx.blocks)))
            assert len(tr["events"]) == len(responses)
            for event, response in zip(tr["events"], responses):
                event["response"] = response
        sides.append(
            dict(
                side=side,  # 0 = designated early event, 1 = designated late event
                choice=res["choice"],
                flag=bool(res["flag"]),
                mark=bool(res["mark"]),
                events=tr["events"],
                global_risk=tr["global_risk"],
            )
        )

    return dict(
        meta=meta,
        outcomes=[r["choice"] for r in base],
        prefix_aligned=prefix_aligned,
        both_correct_same_order=both_ok,
        both_late=bool(both_late(base)),
        both_early=bool(base[0]["choice"] == "correct" and base[1]["choice"] == "rival"),
        sides=sides,
    )


def build_normal_training_rows(records: list, allowed_views=("wide", "back")):
    """Filter strictly to same-order both-correct + prefix-aligned trajectories (Section 3).

    Returns (rows, support_stats) where support_stats logs independent family counts per view/order.
    """
    rows = []
    switches = defaultdict(set)
    fam_by_view = defaultdict(set)
    fam_by_view_order = defaultdict(set)
    field_id = FIELD_TO_ID["code"]

    for rec in records:
        m = rec["meta"]
        view = m["view"]
        if view not in allowed_views or not rec["both_correct_same_order"] or not rec["prefix_aligned"]:
            continue
        if (len(rec["sides"]) != 2 or any(
                side is None or side["choice"] != "correct" or side["side"] != i
                or [ev["event_idx"] for ev in side["events"]] != [0, 1]
                for i, side in enumerate(rec["sides"]))):
            raise ValueError("Malformed normal reference")
        switches[view, m["family"], m["v"]].add(m["o"])
        fam_by_view[view].add(m["family"])
        fam_by_view_order[f"{view}_o{m['o']}"].add(m["family"])
        for side_rec in rec["sides"]:
            if side_rec is None:
                continue
            target_idx = side_rec["side"]
            for ev in side_rec["events"]:
                role = ROLE_USE if ev["event_idx"] == target_idx else ROLE_COMPETE
                rows.append(
                    dict(
                        family=m["family"],
                        view=view,
                        o=m["o"],
                        role=role,
                        role_name="use" if role == ROLE_USE else "compete",
                        field_id=field_id,
                        event_rec=ev,
                    )
                )

    support = dict(
        total_rows=len(rows),
        cross_order_normal_groups=dict(Counter(
            v for (v, _, _), orders in switches.items() if orders == {-1, 1})),
        families_by_view={k: len(v) for k, v in sorted(fam_by_view.items())},
        families_by_view_order={k: len(v) for k, v in sorted(fam_by_view_order.items())},
        wide_to_back_ood=bool(not fam_by_view.get("back") and fam_by_view.get("wide")),
    )
    return rows, support


def split_train_cal_by_family(rows: list, cal_frac: float = 0.2):
    """Family-disjoint split so calibration never overlaps flow training families."""
    fams = sorted({r["family"] for r in rows})
    if len(fams) < 2:
        return rows, []
    n_cal = max(1, int(round(len(fams) * cal_frac)))
    cal_fams = set(fams[-n_cal:])
    train_rows = [r for r in rows if r["family"] not in cal_fams]
    cal_rows = [r for r in rows if r["family"] in cal_fams]
    return train_rows, cal_rows


def fit_role_flow_and_calibrator(
    train_records: list,
    dir_dim: int = 8,
    hidden: int = 128,
    epochs: int = 60,
    cnf_steps: int = 12,
    seed: int = 2578401,
    use_pos_control: bool = False,
    wide_only: bool = False,
):
    """Fit RoleFlowModel on train families and RoleCalibrator on disjoint normal cal families."""
    rows, support = build_normal_training_rows(train_records, ("wide",) if wide_only else ("wide", "back"))
    train_rows, cal_rows = split_train_cal_by_family(rows, cal_frac=0.2)

    for key, subset in (("train", train_rows), ("cal", cal_rows)):
        support[key + "_ids"] = sorted({r["family"] for r in subset})
        support[key + "_by_view_order"] = {
            f"{v}_o{o}": len({r["family"] for r in subset if r["view"] == v and r["o"] == o})
            for v, o in {(r["view"], r["o"]) for r in subset}}
    if not cal_rows or len(support["train_ids"]) < 2:
        return None, None, dict(support=support, train=dict(status="insufficient_disjoint_families"))
    model, train_meta = RoleFlowModel.fit(
        train_rows,
        dir_dim=dir_dim,
        hidden=hidden,
        epochs=epochs,
        seed=seed,
        use_pos_control=use_pos_control,
    )
    if model is None:
        return None, None, dict(support=support, train=train_meta)

    fid = FIELD_TO_ID["code"]
    raw = model.score_many([r["event_rec"] for r in cal_rows], fid, cnf_steps)
    cal_scored = [dict(scores=s, role_name=r["role_name"], field_id=fid)
                  for r, s in zip(cal_rows, raw)]
    calibrator = RoleCalibrator.fit(cal_scored, high_q=0.90, margin_q=0.25)
    # Four rows per normal history: two queries x two candidates.
    # Calibrate maximum across both queries. These are descriptive thresholds.
    calibrated = [calibrator.calibrate_event(s, fid) for s in raw]
    thresholds = {}
    for scorer in SCORERS:
        normal = []
        for i in range(0, len(calibrated), 4):
            u = [r[scorer]["p_use"] for r in calibrated[i:i+4]]
            normal.append([max(u[1], u[2]), max(min(u[:2]), min(u[2:])),
                           max(min(u[0], u[2]), min(u[1], u[3]))])
        thresholds[scorer] = dict(zip(("known", "dual", "persistent"),
                                       np.quantile(normal, .90, axis=0, method="higher").tolist()))
    calibrator.thresholds = thresholds
    model.reference_ids = {(r["meta"].get("seed"), r["meta"]["family"]) for r in train_records}
    info = dict(
        support=support,
        train=train_meta,
        train_families=len({r["family"] for r in train_rows}),
        cal_families=len({r["family"] for r in cal_rows}),
        cal_events=len(cal_scored), history_thresholds=thresholds,
    )
    return model, calibrator, info


def evaluate_role_localization(
    test_records: list,
    model: RoleFlowModel,
    calibrator: RoleCalibrator,
    cnf_steps: int = 12,
):
    """Score all available calls. Use labels only in post-hoc evaluation."""
    field = FIELD_TO_ID["code"]
    table, views = [], {}
    keys = set()
    for rec in test_records:
        m = rec["meta"]
        family = (m.get("seed"), m["family"])
        key = family + (m["v"], m["o"], m["view"])
        if key in keys or family in getattr(model, "reference_ids", set()):
            raise ValueError("Duplicate example or overlapping train/test family")
        keys.add(key)
    for view in sorted({r["meta"]["view"] for r in test_records}):
        view_start = len(table)
        group = [r for r in test_records if r["meta"]["view"] == view]
        events = [e for r in group for side in r["sides"] if side for e in side["events"]]
        scores = iter(model.score_many(events, field, cnf_steps))
        calls, pairs, counts = [], [], Counter()
        for rec in group:
            m = rec["meta"]
            sides = rec["sides"]
            counts.update(rec.get("outcomes", [s["choice"] if s else "missing" for s in sides]))
            pair, current = [], []
            for i, side in enumerate(sides):
                if side is None:
                    continue
                if side["side"] != i or [e["event_idx"] for e in side["events"]] != [0, 1]:
                    raise ValueError("Expected early/late candidate order")
                ev = [calibrator.calibrate_event(next(scores), field) for _ in side["events"]]
                current.append((side, ev))
                pair.append(ev)
            paired = len(pair) == 2 and rec["prefix_aligned"] and not view.startswith("clean")
            if paired and (rec["both_correct_same_order"] or rec["both_late"] or rec["both_early"]):
                pairs.append((int(rec["both_late"] or rec["both_early"]), pair))
            calls.extend(current)
            for side, ev in current:
                i = side["side"]
                for name in SCORERS:
                    u = [e[name]["p_use"] for e in ev]
                    th = calibrator.thresholds[name]
                    for j, e in enumerate(ev):
                        val = e[name]
                        persist = min(s[j][name]["p_use"] for s in pair) if paired else None
                        valid = val["quad"] == "like_use_high_compete_resid"
                        table.append(dict(family=m["family"], v=m["v"], o=m["o"], view=view,
                            scorer=name, query_side=i, event_idx=j, prefix_aligned=rec["prefix_aligned"],
                            expected_role="use" if i == j else "compete", choice=side["choice"],
                            **val, raw_gap=val["raw_compete"]-val["raw_use"],
                            dual_use=min(u), persistent=persist,
                            known_alert=(i != j and valid and u[j] > th["known"]),
                            dual_alert=min(u) > th["dual"] and all(
                                a[name]["quad"]=="like_use_high_compete_resid" for a in ev),
                            persistent_alert=(persist > th["persistent"] and all(
                                a[j][name]["quad"]=="like_use_high_compete_resid" for a in pair))
                                if paired else None,
                            **{k:side["global_risk"][k] for k in ("mlp_attn_mean","js_t1","js_t3")}))
        eligible = [(s, ev) for s,ev in calls if s["choice"] in ("correct","rival")]
        labels = [int(s["choice"]=="rival") for s,_ in eligible]
        y = [p[0] for p in pairs]
        excluded = sum(r.get("switch_excluded", 0) for r in group)
        out = dict(switch_excluded_calls=excluded, pairs=len(group), families=len({r["meta"]["family"] for r in group}),
                   outcomes=dict(counts), missing_boundary=2*len(group)-len(calls)-excluded,
                   aligned_pairs=sum(r["prefix_aligned"] for r in group),
                   scored_calls=len(calls), binary_calls=len(labels), persistent_pairs=len(y),
                   scorers={}, global_risk={})
        for feature, sign in (("mlp_attn_mean",1), ("js_t3",-1), ("js_t1",-1)):
            key = "mlp_attn_ratio" if sign==1 else "neg_"+feature
            out["global_risk"][key+"_auroc"] = compute_auroc(
                labels, [sign*s["global_risk"][feature] for s,_ in eligible])
        for name in SCORERS:
            known = [ev[1-s["side"]][name] for s,ev in eligible]
            dual = [min(e[name]["p_use"] for e in ev) for _,ev in eligible]
            persistent = [max(min(side[j][name]["p_use"] for side in pair) for j in (0,1))
                          for _,pair in pairs]
            stats = dict(role_known_harm_auroc=compute_auroc(labels,[e["p_use"] for e in known]),
                raw_gap_auroc=compute_auroc(labels,[e["raw_compete"]-e["raw_use"] for e in known]),
                role_known_n_harm=sum(labels), role_known_n_benign=len(labels)-sum(labels),
                role_free_single_auroc=compute_auroc(labels,dual),
                role_free_persist_auroc=compute_auroc(y,persistent),
                role_free_n_fixed=sum(y), role_free_n_switch=len(y)-sum(y))
            for role, offset in (("use",0),("compete",1)):
                items = [(s,ev[s["side"] ^ offset][name]) for s,ev in calls]
                dc = [v["a_"+role] for s,v in items if s["choice"]=="correct"]
                stats["layout_drift_correct_"+role+"_mean"] = float(np.mean(dc)) if dc else None
                stats["quad_"+role] = dict(Counter(v["quad"] for s,v in items))
            alerts = defaultdict(set)
            for item in table[view_start:]:
                if item["scorer"] != name:
                    continue
                key = (item["family"], item["v"], item["o"])
                for flag in ("known_alert", "dual_alert", "persistent_alert"):
                    if item[flag] is not None:
                        alerts[flag+"_eligible"].add(key)
                    if item[flag]:
                        alerts[flag].add(key)
            stats["alert_histories"] = {
                k:len(alerts[k]) for flag in ("known_alert", "dual_alert", "persistent_alert")
                for k in (flag, flag+"_eligible")}
            out["scorers"][name] = stats
        views[view] = out
    return dict(views=views), table


def write_events_csv(path: Path, table: list):
    if not table:
        return
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    tmp.replace(path)
