"""Frozen schedules. Train examples and scored test calls have disjoint seeds."""

from time import perf_counter
import torch

from .intervene import natural, interventions
from .learn import examples_from_replay
from .phase import evaluate as phase_evaluate
from .tasks import examples, cells, VIEWS, STAGES


def names(studies, students, train=False):
    fields = ["base"]
    if "3" in studies or "4" in studies:
        fields += ["full", "replay"]
    if "4" in studies:
        fields += ["bridge"]
    if not train:
        if "3" in studies:
            fields += ["direct", "private", "hybrid", "sham", "replay110"]
        if "5" in studies:
            fields += ["phase_neg", "phase_pos", "adaptive", "phase_reverse",
                       "phase_other", "phase_digit"]
        fields += list(students)
    return fields


def one(ctx, sample, studies, students, train, step, eps):
    meta, ids, events, tasks = sample
    row = dict(meta=meta)
    if ctx is None:
        return row, []
    model = ctx.model
    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    started = perf_counter()
    counts = [0, 0]

    def tally(mod, args, kwargs):
        tokens = args[0] if args else kwargs["input_ids"]
        counts[0] += 1
        counts[1] += tokens.shape[-1]

    handle = model.register_forward_pre_hook(tally, with_kwargs=True)
    try:
        cut = meta["cut"]
        ctx.start(ids[0], cut)
        tails = [x[cut:] for x in ids]
        base, pair = zip(*(natural(ctx, t, events, task) for t, task in zip(tails, tasks)))
        baseline = counts.copy()
        row.update(eligible=bool(all(pair) and pair[0].pre == pair[1].pre),
                   boundaries=[len(x.pre) if x else None for x in pair])
        results = {"base": list(base)}
        data = []
        if "3" in studies or "4" in studies:
            arms = {k: [] for k in names(studies, students, train)
                    if k != "base" and not k.startswith("phase_") and k != "adaptive"}
            ok, examples_xy = interventions(ctx, tails, events, tasks, base, pair, arms, students)
            results.update(arms)
            if train and ok:
                data = examples_from_replay(base, arms, examples_xy, meta["family"])
        after_writes = counts.copy()
        if "5" in studies and not train:
            out, diag = phase_evaluate(ctx, tails, events, tasks, base, pair, step, eps)
            results.update(out)
            row["phase"] = diag
        if ctx.device.type == "cuda":
            torch.cuda.synchronize(ctx.device)
        row.update(arms=results, seconds=perf_counter() - started, base_cost=baseline,
                   writes_cost=[x-y for x, y in zip(after_writes, baseline)],
                   phase_cost=[x-y for x, y in zip(counts, after_writes)])
        return row, data
    finally:
        handle.remove()


def validate(batch, settings, split, i, students):
    train = split == "train"
    stage = settings["stage"]
    views = VIEWS[:2] if train else VIEWS
    keys = [(v, o, view) for v, o in cells(stage) for view in views]
    seed = STAGES[stage][1 if train else 3]
    if len(keys) != len(batch):
        raise ValueError("Missing cells")
    for row, key in zip(batch, keys):
        m = row["meta"]
        if (m["family"], m["seed"], m["v"], m["o"], m["view"]) != (i, seed, *key):
            raise ValueError("Wrong split, family, order or value")
        if settings["audit"]:
            continue
        arms = row["arms"]
        if set(arms) != set(names(settings["studies"], students, train)):
            raise ValueError("Missing or unexpected arm")
        for tag, pair in arms.items():
            if len(pair) != 2 or any(x["choice"] not in ("correct", "rival", "invalid", "other")
                                     for x in pair):
                raise ValueError("Incomplete call pair")
            if tag in ("full", "private", "direct", "sham", "hybrid", "replay", "bridge",
                       "replay110") and not row["eligible"] and pair != arms["base"]:
                raise ValueError("Ineligible paired intervention")
            if any(x["choice"] == "correct" and not (x["flag"] and x["mark"] and x["code"])
                   for x in pair):
                raise ValueError("Bad full-call outcome")
        if "adaptive" in arms:
            tag = {0: "base", settings["step"]: "phase_pos", -settings["step"]: "phase_neg"}
            d = row["phase"]["offset"]
            if arms["adaptive"] != arms[tag[d]] or arms["phase_reverse"] != arms[tag[-d]]:
                raise ValueError("Phase selection mismatch")


def collect_family(ctx, tok, settings, split, i, students):
    train = split == "train"
    seed = STAGES[settings["stage"]][1 if train else 3]
    batch, data = [], []
    for sample in examples(tok, seed, i, settings["stage"], train,
                           settings["limit"], settings["maxlen"]):
        row, xy = one(ctx, sample, settings["studies"], students, train,
                      settings["step"], settings["eps"])
        batch.append(row)
        data.extend(xy)
    validate(batch, settings, split, i, students)
    return batch, data
