"""Inference for the pollution mechanism study. One atomic checkpoint per family."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

from binding_screen import classify, freeze, model_for, prefix
from cf_trace import prefill
from design import digest, file_hash
from measure import contribution
from pollution_design import batch
from pollution_intervene import attend, patch, rope, vectors


class Context:
    def __init__(self, model, tok, args):
        self.model, self.tok, self.args = model, tok, args
        self.device = model.device
        self.blocks = model.model.layers
        self.code, self.flag = [prefix(tok, key, False) for key in ("code", "flag")]
        self.eos = {tok.eos_token_id}
        if "<|im_end|>" in tok.get_vocab():
            self.eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
        self.proj = None
        if args.part == "trace":
            h = model.config.hidden_size
            gen = torch.Generator().manual_seed(421)
            self.proj = torch.randn(h, min(args.width, h), generator=gen).to(self.device) / h**0.5

    def start(self, ids, cut):
        self.cut = cut
        self.cache = None
        self.cache = prefill(self.model, ids[: cut + 1], self.args.chunk)
        if self.cache.get_seq_length() != cut:
            raise ValueError("bad prefill boundary")

    def forward(self, seq, cut=None, **opts):
        self.cache.crop(self.cut if cut is None else cut)
        return self.model(
            torch.tensor([seq], device=self.device),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            **opts,
        )

    def complete(self, y, task):
        tokens = []
        for _ in range(self.args.limit):
            v = int(y.argmax())
            if v in self.eos:
                break
            tokens.append(v)
            if len(tokens) == self.args.limit:
                break
            y = self.forward([v], self.cache.get_seq_length()).logits[0, -1]
        pred = classify(self.tok, tokens, task)
        v = None
        if pred["choice"] in ("correct", "foil", "other"):
            v = json.loads(pred["text"].split("<tool_call>")[1].split("</tool_call>")[0])["arguments"][
                "code"
            ]
        return dict(
            choice=pred["choice"], emitted=v, length=len(tokens), tokens=tokens, before=pred["before"]
        )

    def generate(self, tail, task):
        return self.complete(self.forward(tail).logits[0, -1], task)


def behavior(ctx, row):
    meta, ids, events, (a, b), task = row
    tail = ids[ctx.cut :]
    out = ctx.generate(tail, task)
    z = ctx.forward(tail + ctx.code).logits[0, -1].float()
    lp = z.log_softmax(-1)
    rec = dict(meta, **out, margin=float(z[a] - z[b]), gold_lp=float(lp[a]), foil_lp=float(lp[b]))
    if "third_id" in meta:
        rec["third_lp"] = float(lp[meta["third_id"]])
    return rec


def trace(ctx, row):
    meta, ids, events, pair, task = row
    tail = ids[ctx.cut :]
    pred = ctx.generate(tail, task)
    rec = dict(meta, **pred)
    hidden = None
    # For the time curve keep every position, not just endpoints.
    for key, p in (("code", ctx.code), ("flag", ctx.flag)):
        out = ctx.forward(tail + p, output_attentions=True, output_hidden_states=key == "code")
        mats = []
        for j, w in enumerate(out.attentions):
            w = w[:, :, -len(p) - 1 :, :]
            vals = [contribution(ctx.blocks[j].self_attn, w, ctx.cache, j, e)[0][0] for e in events]
            mats.append(torch.stack(vals).float().norm(dim=-1).clamp_min(1e-12).log())
        writes = torch.stack(mats)
        t, f, u, m = writes.unbind(1)
        rec[key] = dict(source=(t - f).cpu().tolist(), entity=((t + f - u - m) / 2).cpu().tolist())
        if key == "code":
            z = out.logits[0, -1].float()
            rec["margin"] = float(z[pair[0]] - z[pair[1]])
            # Same projection for all samples. Last layer includes the final norm.
            hidden = (
                (
                    torch.stack([x[0, [-len(p) - 1, -3, -1]] for x in out.hidden_states[1:]]).float()
                    @ ctx.proj
                )
                .half()
                .cpu()
                .numpy()
            )
        del out
    rec["natural"] = None
    if pred["before"] is not None:
        i = pred["before"]
        out = ctx.forward(tail + pred["tokens"][:i], output_attentions=True)
        rec["drift"] = int(out.logits[0, -1].argmax()) != pred["tokens"][i]
        if not rec["drift"]:
            mats = []
            for j, w in enumerate(out.attentions):
                mats.append(
                    torch.stack(
                        [
                            contribution(ctx.blocks[j].self_attn, w[:, :, -1:], ctx.cache, j, e)[0][0, 0]
                            for e in events[:2]
                        ]
                    )
                )
            vals = torch.stack(mats).float().norm(dim=-1).clamp_min(1e-12).log()
            rec["natural"] = (vals[:, 0] - vals[:, 1]).cpu().tolist()
    return rec, hidden


def groups(rows):
    # All histories in a family have the same length. Locate the last selector
    # by comparing identical history at depth 0 and 3, before any cue.
    m = rows[0][0]
    other = next(
        x
        for x in rows
        if x[0]["d"] == 3
        and all(m[k] == x[0][k] for k in ("o", "q", "v", "layout", "mode", "alt", "cue"))
    )
    diff = [i for i, (x, y) in enumerate(zip(rows[0][1], other[1])) if x != y]
    if len(diff) != 1:
        raise ValueError("unaligned query")
    cut = diff[0]
    by_history = defaultdict(list)
    for row in rows:
        if max(map(max, row[2])) >= cut:
            raise ValueError("event in suffix")
        by_history[tuple(row[1][:cut])].append(row)
    return cut, list(by_history.values())


@torch.inference_mode()
def run_family(ctx, rows):
    args = ctx.args
    cut, chunks = groups(rows)
    if len(rows[0][1]) + max(args.limit, len(ctx.code)) > ctx.model.config.max_position_embeddings:
        raise ValueError("context length")
    features, records, donors = [], [], {}
    if args.part == "patch":
        for chunk in chunks:
            ctx.start(chunk[0][1], cut)
            for m, ids, _, _, _ in chunk:
                tail = ids[cut:]
                seq = tail + ctx.code
                bank = vectors(ctx, seq, [0, len(tail) - 1, len(seq) - 3, len(seq) - 1], args.layers)
                # Match the natural prefill shape, even in reduced precision.
                bank["free"] = vectors(ctx, tail, [-1], [args.free_layer])[args.free_layer][0]
                donors[m["d"], m["q"], m["v"], m["o"], m["cue"]] = bank
    for chunk in chunks:
        ctx.start(chunk[0][1], cut)
        if args.part == "patch":
            records.extend(patch(ctx, chunk, donors, args.layers, args.free_layer))
            continue
        for row in chunk:
            if args.part == "trace":
                rec, hidden = trace(ctx, row)
                features.append(hidden)
            elif args.part == "write":
                rec = attend(ctx, row, args.layers, args)
            elif args.part == "rope":
                rec = rope(ctx, row, args.layers)
            else:
                rec = behavior(ctx, row)
            records.append(rec)
    ctx.cache = None
    return records, features


def ints(spec, size, default):
    if spec == "all":
        return list(range(size))
    if not spec:
        return default
    a = [int(k) for k in spec.split(",")]
    if len(set(a)) != len(a) or min(a) < 0 or max(a) >= size:
        raise ValueError("invalid indices: " + spec)
    return a


def settings(a, cfg):
    n = cfg.num_hidden_layers
    anchor = {28: 20, 36: 24}.get(n, 2 * n // 3)
    defaults = sorted({n // 4, n // 2, anchor, min(n - 1, anchor + 1), n - 1})
    a.layers = ints(a.layers, n, list(range(n)) if a.part == "rope" else defaults)
    a.heads = ints(a.heads, cfg.num_attention_heads, [])
    a.head_layers = ints(a.head_layers, n, [anchor, min(n - 1, anchor + 1)])
    a.free_layer = n // 2 if a.free_layer is None else a.free_layer
    if a.part == "patch" and a.free_layer not in a.layers:
        raise ValueError("--free-layer must be in --layers")
    if a.heads and not set(a.head_layers).issubset(a.layers):
        raise ValueError("--head-layers must be in --layers")
    if (
        min(a.n, a.chunk, a.width, a.limit) < 1
        or a.gap < 2
        or a.gap % 2
        or a.gap > 58
        or not 1 < a.factor <= 10
    ):
        raise ValueError("bad sizes, gap or intervention strength")
    return a


def checkpoint(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8")
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--part", choices="core cue order rival trace patch write rope".split(), required=True
    )
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--style", choices=["native", "plain"], default="native")
    p.add_argument("--seed", type=int, default=130901)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--gap", type=int, default=6)
    p.add_argument("--layers", default="")
    p.add_argument("--heads", default="")
    p.add_argument("--head-layers", default="")
    p.add_argument("--factor", type=float, default=2.0)
    p.add_argument("--free-layer", type=int)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    cfg = AutoConfig.from_pretrained(a.model, local_files_only=True)
    settings(a, cfg)
    files = (
        "pollution_run",
        "pollution_intervene",
        "pollution_design",
        "source_mechanism",
        "binding_screen",
        "binding_data",
        "cf_trace",
        "discovery_write",
        "discovery_carry",
        "datasets_h123",
        "measure",
        "design",
    )
    meta = dict(
        settings={k: v for k, v in vars(a).items() if k != "out"},
        torch=str(torch.__version__),
        hf=transformers.__version__,
        model_type=cfg.model_type,
        hashes={k: file_hash(Path(__file__).with_name(k + ".py")) for k in files},
        config=file_hash(Path(a.model) / "config.json"),
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
        positions={k: tok.convert_ids_to_tokens(prefix(tok, k, False)) for k in ("code", "flag")},
    )
    freeze(a.out, meta)
    ctx = None
    for i in range(a.n):
        path = a.out / f"{i:05d}.json"
        if path.exists():
            continue
        rows = batch(tok, a.seed, i, a.gap, a.part, a.style)
        groups(rows)
        if a.audit:
            records = [r[0] for r in rows]
        else:
            if ctx is None:
                ctx = Context(model_for(a.model, a.device), tok, a)
                if a.part in ("patch", "trace") and len(ctx.code) < 3:
                    raise ValueError("need an aligned pre-value prefix")
            records, feats = run_family(ctx, rows)
            if feats:
                np.save(path.with_suffix(".npy"), np.stack(feats), allow_pickle=False)
        checkpoint(path, records)
        print(a.part, i + 1, "/", a.n, flush=True)
    if not a.audit:
        from pollution_report import report

        report(a.out)


if __name__ == "__main__":
    main()
