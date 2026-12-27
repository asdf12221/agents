"""Compare HistoFlow transition and local MLP evidence on the same CP drafts."""

import argparse
import json
import sys
from pathlib import Path

import torch
import transformers

from ..c8_d5.cohort import family, grade, jsonl, prepare
from ..c8_d5.detector import MODELS, read_cache, train_c8
from ..c8_d5.fork_audit import Draft
from ..c8_d5.run import config, signature
from ..c8_d5.run_thermoloop import get_atomic_candidate_turns
from ..c8_d5.run_thermoloop_v3 import inputs, select
from ..d5_replay.legacy import collect_eos_ids
from ..d5_replay.protocol import digest, fingerprint, load_metrics, save
from .flow import Scorer
from .echo import echo
from .probe import trace
from .report import report


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--train", type=Path, help="CP training source matching the R4 cache"
    )
    p.add_argument("--model", choices=MODELS[:3], default=MODELS[0])
    p.add_argument(
        "--batch", choices=["pilot", "check", "fresh", "both"], default="pilot"
    )
    p.add_argument("--study", choices=["inherit", "amplify", "both"], default="both")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--fields", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="test cap, smoke only")
    p.add_argument(
        "--fit-limit", type=int, default=0, help="per clean split cap for smoke probes"
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if not (
        0 < args.delta <= 0.5
        and args.epochs > 0
        and 1 <= args.fields <= 12
        and min(args.limit, args.fit_limit) >= 0
    ):
        p.error("invalid dose, epoch count, field count, or limit")
    args.dataset = "cp"
    args.regimes = ["in"]
    args.compare = args.legacy_r6 = False
    return args


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def train_source(args, data, meta):
    if args.train:
        return args.train.resolve()
    path = meta.get("plan", {}).get("train_path")
    if path:
        old = Path(path)
        for cand in (args.root / old, data.parent / old.name):
            if cand.is_file():
                return cand.resolve()
    return data.parent / "val.jsonl"


def training_inputs(args, files, tokenizer, tests):
    # R4 embeds only clean feature arrays, not the prompt text. Rejoin by uid
    # and verify hash, family, role, token count and event lengths before use.
    raw = torch.load(files["cp"], map_location="cpu", weights_only=False)
    src = jsonl(files["train"])
    by_id = {r["id"]: r for r in src}
    if len(by_id) != len(src):
        raise ValueError("duplicate CP train id")
    held = {family("cp", r) for r in tests}
    hashes = {r["clean_hash"] for r in raw["records"] if r["split"] == "test"}
    seen = {}
    output = dict(fit=[], cal=[])
    for rec in raw["records"]:
        part = rec["split"]
        if part not in output:
            continue
        sid = str(rec["sid"])
        if (
            sid in held
            or seen.setdefault(sid, part) != part
            or rec["clean_hash"] in hashes
        ):
            raise ValueError("train/test overlap or duplicate history")
        hashes.add(rec["clean_hash"])
        if rec["uid"] not in by_id:
            raise ValueError(
                "R4 fit/cal history not found. Supply the matching --train JSONL."
            )
        row = by_id[rec["uid"]]
        prompt = prepare(tokenizer, "cp", row, "clean", rec)
        output[part].append((sid, row["id"], prompt))
    for part in output:
        output[part] = output[part][: args.fit_limit or None]
    return output


def cached(path, resume, sig, uid, compute):
    if resume and path.exists():
        data = read(path)
        if (data["signature"], data["id"]) != (sig, uid):
            raise ValueError("row provenance changed")
    else:
        data = dict(compute(), signature=sig, id=uid)
        save(path, data)
    return data


@torch.inference_mode()
def clean_trace(args, model, tok, eos, prompt):
    draft = Draft(model, tok, prompt, eos)
    turns = get_atomic_candidate_turns(prompt)
    return trace(draft, prompt, turns, args.study, args.fields, args.delta, args.seed)


def clean_bank(args, model, tok, eos, examples, tag):
    out = {}
    for part, prompts in examples.items():
        traces = []
        for i, (sid, uid, prompt) in enumerate(prompts):
            path = args.out / part / f"{i:06}.json"
            row = cached(
                path,
                args.resume,
                tag,
                uid,
                lambda: dict(
                    family=sid, trace=clean_trace(args, model, tok, eos, prompt)
                ),
            )
            traces.append(row["trace"])
            if i == 0 or (i + 1) % 10 == 0:
                print(part, i + 1, len(prompts), flush=True)
        out[part] = traces
    return out


def order_of(scores):
    return sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)


def predict(draft, prompt, scores, scorer, args):
    """One prompt only. No annotations, reference call, or clean twin."""
    turns = get_atomic_candidate_turns(prompt)
    arms = {"vanilla": dict(text=draft.native, triggered=False, unit=None)}
    annotations = [u for u, _ in turns]
    if scores is None or not turns:
        for name in ("c8", "strict", *scorer.names):
            arms[name] = dict(arms["vanilla"])
        return dict(
            trace=dict(stages=[], reason="unmatched"),
            arms=arms,
            turns=annotations,
            ranks={},
            audits={},
            signals={},
            c8=[],
            cost=dict(draft.cost),
        )
    if len(prompt.events) != len(scores):
        raise ValueError("C8 event count mismatch")
    by_msg = dict(zip(prompt.events, scores))
    c8 = [float(max(by_msg[i] for i in group)) for group in annotations]
    order = order_of(c8)
    tr = trace(draft, prompt, turns, args.study, args.fields, args.delta, args.seed)
    signals = scorer.score(tr)
    ranks = {"c8": order}
    audits = {}

    def consider(name, i):
        span = turns[i][1]
        if i not in audits:
            audits[i] = draft.audit((span,))
        a = audits[i]
        arms[name] = dict(
            text=draft.edit(a) if a["accept"] else draft.native,
            triggered=a["accept"],
            unit=i,
        )

    consider("c8", order[0])
    top = turns[order[0]][1]
    old = draft.legacy(top)
    passed = bool(old["any_flip"] and old["dH_pk"] <= 0)
    arms["strict"] = dict(
        text=draft.continuous((top,)) if passed else draft.native,
        triggered=passed,
        unit=order[0],
    )
    for name in scorer.names:
        if name not in signals:
            arms[name] = dict(arms["c8"])
            continue
        values = signals[name]["score"]
        ranks[name] = order_of(values)
        # Scores for all turns are for localization. Limit action changes to
        # C8's first two, with stable ties and never suppress both at once.
        choice = max(order[:2], key=values.__getitem__)
        consider(name, choice)
    return dict(
        trace=tr,
        turns=annotations,
        arms=arms,
        signals=signals,
        c8=c8,
        audits={str(i): a for i, a in audits.items()},
        ranks=ranks,
        cost=dict(draft.cost),
    )


@torch.inference_mode()
def evaluate(args, item, model, tok, eos, scorer, pred, metrics):
    idx, views, ix, ref, truth = item
    sides = {}
    for side in ("polluted", "clean"):
        prompt = views[side]
        draft = Draft(model, tok, prompt, eos)
        record = predict(
            draft, prompt, pred[side][ix] if ix is not None else None, scorer, args
        )
        record.update(
            aligned=prompt.token_match, boundary_changes=prompt.boundary_changes
        )
        sides[side] = record
        del draft
    # Only evaluation reads annotations. No generated tools are executed.
    natural = sides["polluted"]
    echo_info = echo(ref, truth, natural["turns"], natural["arms"]["vanilla"]["text"])
    for record in sides.values():
        for arm in record["arms"].values():
            text = arm.pop("text")
            arm.update(grade("cp", metrics, ref, text), text_hash=fingerprint(text))
    return dict(
        family=family("cp", ref),
        index=idx,
        matched=ix is not None,
        positive=truth,
        echo=echo_info,
        operator=(ref.get("source_span") or {}).get("operator"),
        views=sides,
    )


def main(argv=None):
    args = cli(argv)
    out = args.out
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(17043)
    files, weights, _, _ = config(args)
    bank = read_cache(files["cp"], args.model)
    files["train"] = train_source(args, files["data"], bank["meta"])
    if not files["train"].is_file():
        raise FileNotFoundError("supply CP --train JSONL used to create cp.pt")
    raw = jsonl(files["data"])
    indices = select("cp", raw, bank["test"], args.batch, args.limit)
    ids = [raw[i]["id"] for i in indices]
    meta = signature(args, files, weights, ids)
    meta["probe_files"] = {
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    tag = fingerprint(meta)
    if args.resume:
        if read(out / "manifest.json")["signature"] != tag:
            raise ValueError("resume refused: code, resources or options changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for sub in ("fit", "cal", "rows"):
            (out / sub).mkdir()
        save(out / "manifest.json", dict(signature=tag, run=meta, command=sys.argv))
    tok = transformers.AutoTokenizer.from_pretrained(
        weights, local_files_only=True, use_fast=True
    )
    data = training_inputs(args, files, tok, raw)
    kept, audit = inputs(args, tok, raw, indices, bank["test"], None)
    audit["reference"] = {k: len(v) for k, v in data.items()}
    print("Matched inputs", audit, flush=True)
    save(out / "audit.json", audit)
    if not kept or not any(r[2] is not None for r in kept):
        raise ValueError("no matched CP families")
    if args.audit:
        return
    _, fn = train_c8(bank["fit"], bank["cal"], args.seed, args.device, 90)
    scores = {side: fn(bank[side]) for side in ("polluted", "clean")}
    del fn
    c8_hash = fingerprint({k: [x.tolist() for x in v] for k, v in scores.items()})
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            weights,
            torch_dtype=torch.float32
            if args.device.startswith("cpu")
            else torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to(args.device)
        .eval()
    )
    if model.config.model_type not in ("qwen3", "llama") or getattr(
        model.config, "sliding_window", None
    ):
        raise ValueError("need full attention Qwen3 or Llama")
    eos = collect_eos_ids(tok)
    traces = clean_bank(args, model, tok, eos, data, tag)
    scorer = Scorer(traces["fit"], traces["cal"], args.study, args.seed, args.epochs)
    info = dict(
        c8_hash=c8_hash,
        stage_support=scorer.support,
        calibration=scorer.refs,
        score_hash=fingerprint([scorer.score(r) for r in traces["cal"]]),
    )
    if (
        args.resume
        and (out / "detector.json").exists()
        and fingerprint(read(out / "detector.json")) != fingerprint(info)
    ):
        raise ValueError("resume refused: scores changed")
    save(out / "detector.json", info)
    metrics = load_metrics(files["metrics"])
    rows = []
    for i, item in enumerate(kept, 1):
        idx = item[0]
        rec = cached(
            out / "rows" / f"{idx:06}.json",
            args.resume,
            tag,
            raw[idx]["id"],
            lambda: evaluate(args, item, model, tok, eos, scorer, scores, metrics),
        )
        rows.append(rec)
        if i == 1 or i % 8 == 0 or i == len(kept):
            print(f"evaluated {i}/{len(kept)}", flush=True)
    report(rows, out)
    save(out / "complete.json", dict(signature=tag, n=len(rows)))


if __name__ == "__main__":
    main()
