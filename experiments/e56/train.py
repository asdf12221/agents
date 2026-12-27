"""Cache target-model features once, then train unchanged clean C8 fits."""

from __future__ import annotations
import os
from collections import Counter
import numpy as np
import torch

from ..agentflow_traj.data_native import align_decision_turn, _apply_template_safe
from ..c8_d5.detector import (
    NativeTrajExtractor,
    build_sweetspot_view,
    train_c8,
    calibration,
    decide,
    eval_predictions,
)
from .build import choose, read_record, summary
from .sources import stable, write, read, sha


def extract_one(ext, r):
    history = r["messages"]
    # R4 maps every prefix token to a message. Keep schema tokens in the
    # system span instead of treating them as part of the first user event.
    if history and history[0]["role"] != "system":
        history = [dict(role="system", content=""), *history]
    msgs, cand = align_decision_turn(history)
    if (
        not msgs
        or msgs[-1]["role"] != "user"
        or not any(msgs[i]["role"] == "tool" for i in cand)
    ):
        raise ValueError("incomplete training prefix")
    # Reject unsupported templates instead of a silent tool-free fallback.
    _apply_template_safe(ext.tok, msgs, r["tools"], add_generation_prompt=True)
    raw = ext.extract_view_record(msgs, cand, r["tools"])
    if raw is None:
        return None
    view = build_sweetspot_view(raw, len_free=True)
    if view["z_raw"].shape != (len(cand), 8, 10) or not all(
        np.isfinite(v).all() for v in view.values()
    ):
        raise ValueError("invalid C8 history features")
    return int(raw["n_tokens"]), view


def cached_view(path, ext, f, meta):
    if not path.exists():
        item = extract_one(ext, read_record(f, meta))
        length, view = item if item else (0, {})
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as save:
            np.savez(save, n_tokens=length, record_hash=meta["record_hash"], **view)
        os.replace(tmp, path)
        return item
    with np.load(path, allow_pickle=False) as data:
        if str(data["record_hash"]) != meta["record_hash"]:
            raise ValueError("wrong prefix cache")
        n = int(data["n_tokens"])
        view = {k: data[k] for k in data.files if k not in ("record_hash", "n_tokens")}
    if n and (
        view["z_raw"].shape != (meta["events"], 8, 10)
        or not all(np.isfinite(v).all() for v in view.values())
    ):
        raise ValueError("corrupt feature cache")
    return (n, view) if n else None


def collect(args, model, tok, bank, records, cache, n, extra, seed):
    ext = NativeTrajExtractor(model, tok, n_depth=8, max_length=8192)
    if list(ext.checkpoints) != list(bank["meta"]["checkpoints"]):
        raise ValueError("R4 model depth mismatch")
    done = {}
    lengths = {}
    failed = set()
    count = 0
    with (args.pool / "pool.jsonl").open("rb") as f:
        while True:
            arms = choose(records, n, extra, seed, failed)
            required = set().union(*arms.values())
            todo = required - done.keys()
            if not todo:
                break
            print(
                "Need", len(todo), "unique training forwards or cache reads", flush=True
            )
            for m in records:
                sid = m["sid"]
                if sid not in todo:
                    continue
                item = cached_view(cache / (m["record_hash"][:32] + ".npz"), ext, f, m)
                if item is None:
                    failed.add(sid)
                else:
                    lengths[sid], done[sid] = item
                count += 1
                if count == 1 or count % 200 == 0:
                    print("processed", count, "skipped", len(failed), flush=True)
    actual = summary(arms, records)
    for name, ids in arms.items():
        actual["arms"][name]["tokens"] = sum(lengths[i] for i in ids)
    return {a: [done[i] for i in ids] for a, ids in arms.items()}, dict(
        actual=actual,
        ids=arms,
        skipped=sorted(failed),
        unique=len(required),
        rejected_by_tag=Counter(m["tag"] for m in records if m["sid"] in failed),
    )


def export_checkpoint(path, flow, shape, a, b, metadata):
    def cpu(net):
        return {k: v.detach().cpu() for k, v in net.state_dict().items()}

    def stats(net):
        return {
            k: tuple(torch.as_tensor(x) for x in pair) for k, pair in net.stats.items()
        }

    data = dict(
        metadata=metadata,
        flow_ema=cpu(flow.ema),
        depth_net=cpu(shape.net),
        flow_stats=stats(flow),
        depth_stats=stats(shape),
        calibration_flow=[torch.as_tensor(x) for x in a],
        calibration_depth=[torch.as_tensor(x) for x in b],
    )
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    os.replace(tmp, path)


def train_one(train, bank, seed, device, epochs, dest, metadata):
    cal = bank["cal"]
    # Use the exact training, score fusion and clean calibration of R4.
    c, predict = train_c8(
        train,
        cal,
        seed,
        device,
        epochs,
        export=lambda flow, shape, a, b: export_checkpoint(
            dest, flow, shape, a, b, metadata
        ),
    )
    ref = calibration(cal, c)
    scores = {side: predict(bank[side]) for side in ("clean", "polluted")}
    predictions = {
        s: [decide(v, t, ref) for v, t in zip(bank[s], scores[s])] for s in scores
    }
    return dict(
        signature=metadata["signature"],
        predictions=predictions,
        clean_ref=ref.tolist(),
        cal_scores=[s.tolist() for s in c],
        checkpoint_sha=sha(dest),
    )


def cohort_metrics(bank, data, indices):
    # Keep the same score cache for all batches, but never report held-out
    # performance from an earlier pilot.
    def views(side):
        return [bank[side][i] for i in indices]

    def scores(side):
        return [np.asarray(data["predictions"][side][i]["scores"]) for i in indices]

    stats = eval_predictions(
        bank["cal"],
        [np.asarray(c) for c in data["cal_scores"]],
        views("test"),
        views("clean"),
        scores("clean"),
        views("polluted"),
        scores("polluted"),
        scope="non_user",
        agg="log_ratio_q20",
        alpha=0.10,
    )
    return {k: float(v) for k, v in stats.items()}


def train_all(args, folder, tag, bank, views, assigned, indices):
    folder.mkdir(exist_ok=True, parents=True)
    results = {}
    table = {}
    for arm, train in {"e0": bank["fit"], **views}.items():
        ids = bank["split_ids"]["fit"] if arm == "e0" else assigned["ids"][arm]
        meta = dict(
            arm=arm,
            model=args.model,
            seed=args.seed,
            epochs=args.epochs,
            fit_hash=stable(ids),
            cal_hash=stable(bank["split_ids"]["cal"]),
            base=tag,
        )
        meta["signature"] = stable(meta)
        out = folder / (arm + ".json")
        weights = folder / (arm + ".pt")
        if out.is_file():
            data = read(out)
            if data["signature"] != meta["signature"] or data["checkpoint_sha"] != sha(
                weights
            ):
                raise ValueError("training inputs or checkpoint changed: " + arm)
        else:
            print(
                "train",
                arm,
                "prefixes",
                len(train),
                "cal",
                len(bank["cal"]),
                flush=True,
            )
            data = train_one(
                train, bank, args.seed, args.device, args.epochs, weights, meta
            )
            write(out, data)
        results[arm] = data["predictions"]
        test = [bank["test"][i] for i in indices]
        table[arm] = dict(
            **cohort_metrics(bank, data, indices),
            rows=len(test),
            families=len({r["sid"] for r in test}),
            positive_rows=sum(bool(len(r.get("positive", []))) for r in test),
            fit=len(train),
            fit_families=len(set(ids)),
            cal=len(bank["cal"]),
            cal_families=len(set(bank["split_ids"]["cal"])),
            score_sha=stable(results[arm]),
        )
        print("R4 matched only", arm, table[arm], flush=True)
    return results, table
