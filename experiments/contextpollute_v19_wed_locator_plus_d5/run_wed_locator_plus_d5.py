#!/usr/bin/env python3
"""ContextPollute v19 — Controlled Ablation: Wednesday Dual-Gate v3 Locator + Current D5 RoPE.

Directly tests combining Wednesday's non-group-centered `ReceiptGate` + `DecisionGate`
(from `experiments/contextpollute_dual_gate_v3`) with current `D5` RoPE Virtual Aging (-4096)
on BOTH `polluted` and `clean` views of OOD-600.

5 Arms compared side-by-side (sharing 1 base KV prefill per sample/view):
  1. vanilla                 : Unprotected greedy decode
  2. wed_gate_soft_v         : Wednesday's exact method (ReceiptGate + Soft-V gamma=0.85)
  3. wed_gate_d5_neg4096     : Wednesday's ReceiptGate + Current D5 RoPE (-4096, soft-prob)
  4. wed_gate_d5_replay      : Wednesday's ReceiptGate + D5 RoPE tool-name + Prefix Replay on clean KV
  5. wed_gate_d5_plus_soft_v : Hybrid D5 (-4096) + mild Soft-V (gamma=0.85) for cross-family (e.g. Llama-3.1)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


# ---------------------------------------------------------------------------
# Exact In-Place RoPE & KV Cache Helpers (no inference_mode!)
# ---------------------------------------------------------------------------
def iter_kv_layers(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers"):
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache), "key_cache"
    return len(kv), "tuple"


def get_k_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].keys
    if mode == "key_cache":
        return kv.key_cache[li]
    return kv[li][0]


def free_kv(kv: Any) -> None:
    if kv is None:
        return
    if hasattr(kv, "layers"):
        for ly in kv.layers:
            ly.keys = None
            ly.values = None
    elif hasattr(kv, "key_cache"):
        kv.key_cache.clear()
        kv.value_cache.clear()
    del kv



def offload_kv_to_cpu(kv: Any) -> Any:
    if hasattr(kv, "layers"):
        for ly in kv.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(kv, "key_cache"):
        for i in range(len(kv.key_cache)):
            kv.key_cache[i] = kv.key_cache[i].detach().cpu()
            kv.value_cache[i] = kv.value_cache[i].detach().cpu()
    return kv


def clone_kv_to_device(src: Any, device: torch.device) -> Any:
    dst = copy.deepcopy(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device)
                ly.values = ly.values.to(device)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device)
                dst.value_cache[i] = dst.value_cache[i].to(device)
    return dst


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


@torch.no_grad()
def apply_d5_rope_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    use_soft_prob: bool = True,
) -> None:
    if not spans or abs(float(delta_pos)) < 1e-6:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, min(l0, n_layers - 1), mode).shape[-1]
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    for li in range(l0, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        freqs_dev = inv_freq.to(device=kt.device)
        for (ts, te), prob in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            shift = float(delta_pos) * (float(prob) if use_soft_prob else 1.0)
            if abs(shift) < 1e-6:
                continue
            angles = shift * freqs_dev
            emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            k_seg = kt[:, :, s:e, :].float()
            k_rot = k_seg * torch.cos(emb) + rotate_half(k_seg) * torch.sin(emb)
            kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


def collect_eos_ids(tokenizer: Any, model: Any) -> Set[int]:
    ids: Set[int] = set()
    for val in (getattr(tokenizer, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            ids.update(int(x) for x in val if x is not None)
    return ids


@torch.no_grad()
def greedy_decode_from_kv(model: Any, tokenizer: Any, last_id: int, kv: Any, max_new_tokens: int = 192) -> str:
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    cur_id = int(last_id)
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        out = model(input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev), past_key_values=kv, use_cache=True)
        nxt = int(torch.argmax(out.logits[0, -1, :]).item())
        kv = out.past_key_values
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur_id = nxt
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def decode_prefix_and_replay_on_clean_kv(
    model: Any,
    tokenizer: Any,
    last_id: int,
    aged_kv: Any,
    clean_kv: Any,
    *,
    max_probe_tokens: int = 36,
    max_new_tokens: int = 192,
) -> str:
    """Decode tool-name prefix under D5-aged KV, then teacher-force replay onto untouched KV for arguments."""
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    cur_id = int(last_id)
    prefix_ids: List[int] = []
    text_so_far = ""
    finished = False

    for _ in range(min(max_probe_tokens, max_new_tokens)):
        out = model(input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev), past_key_values=aged_kv, use_cache=True)
        nxt = int(torch.argmax(out.logits[0, -1, :]).item())
        aged_kv = out.past_key_values
        if nxt in eos_ids:
            finished = True
            break
        prefix_ids.append(nxt)
        text_so_far = tokenizer.decode(prefix_ids, skip_special_tokens=False)
        cur_id = nxt
        if _TOOL_NAME_RE.search(text_so_far) is not None:
            break

    if finished or not prefix_ids or len(prefix_ids)>=max_new_tokens:
        return tokenizer.decode(prefix_ids, skip_special_tokens=True)

    if _TOOL_NAME_RE.search(text_so_far) is None:
        # The probe never selected a name. Decode with the original history.
        prefix_ids = []
    free_kv(aged_kv)
    clean_kv = clone_kv_to_device(clean_kv, dev)
    seq = [int(last_id)] + prefix_ids
    out = model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), past_key_values=clean_kv, use_cache=True)
    kv = out.past_key_values
    nxt = int(torch.argmax(out.logits[0, -1, :]).item())
    gen_ids = list(prefix_ids)
    if nxt not in eos_ids:
        gen_ids.append(nxt)
        cur_id = nxt
        for _ in range(max(0, max_new_tokens - len(gen_ids))):
            out2 = model(input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev), past_key_values=kv, use_cache=True)
            nxt2 = int(torch.argmax(out2.logits[0, -1, :]).item())
            kv = out2.past_key_values
            if nxt2 in eos_ids:
                break
            gen_ids.append(nxt2)
            cur_id = nxt2
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], groups=None, n_boot: int = 10000, seed: int = 1221) -> Tuple[float, float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    mean_d = float(diff.mean()) if len(diff) else 0.0
    if len(diff) <= 1:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups if groups is not None else np.arange(len(diff)), return_inverse=True)
    size = np.bincount(inv)
    total = np.bincount(inv, weights=diff)
    idx = rng.integers(0, len(size), size=(n_boot, len(size)))
    means = total[idx].sum(axis=1) / size[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def summarize_v19(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> str:
    lines = ["=" * 110, title, "=" * 110]
    for vw in sorted({r["view"] for r in records}):
        sub = [r for r in records if r["view"] == vw]
        if not sub:
            continue
        lines.append(f"\n[View: {vw} | N={len(sub)}]")
        lines.append(
            f"{'Arm':<26} | {'BehAcc':>7} | {'dBeh vs Van [95% CI]':>24} | {'W/L':>7} | "
            f"{'ToolAcc':>7} | {'Arg|T':>6} | {'Trig%':>6}"
        )
        lines.append("-" * 102)
        ref = [float(r["arms"]["vanilla"]["behavior_correct"]) for r in sub]
        for arm in arms:
            if not all(arm in r["arms"] for r in sub):
                continue
            beh = [float(r["arms"][arm]["behavior_correct"]) for r in sub]
            tool = [float(r["arms"][arm].get("tool_name_correct", 0)) for r in sub]
            arg_cond = [
                float(r["arms"][arm].get("arg_exact_match", 0))
                for r in sub
                if r["arms"][arm].get("tool_name_correct", 0)
            ]
            trig = [float(r["arms"][arm].get("triggered", 0)) for r in sub]
            arg_str = f"{100.0*np.mean(arg_cond):5.1f}%" if arg_cond else "  --- "
            if arm == "vanilla":
                ci_s, wl_s = "---", "---"
            else:
                dm, lo, hi = paired_bootstrap(ref, beh, [r["seed_id"] for r in sub])
                ci_s = f"{dm*100:+6.2f} [{lo*100:+5.2f},{hi*100:+5.2f}]"
                w = sum(1 for a, b in zip(ref, beh) if b > a)
                l = sum(1 for a, b in zip(ref, beh) if b < a)
                wl_s = f"{w}/{l}"
            lines.append(
                f"{arm:<26} | {100.0*np.mean(beh):6.2f}% | {ci_s:>24} | {wl_s:>7} | "
                f"{100.0*np.mean(tool):6.2f}% | {arg_str:>6} | {100.0*np.mean(trig):5.1f}%"
            )
    text = "\n".join(lines)
    print(text, flush=True)
    return text



ARMS = ["vanilla", "wed_gate_soft_v", "wed_gate_d5_neg4096", "wed_gate_d5_replay", "wed_gate_d5_plus_soft_v"]


def evaluate_prediction(metrics_mod, sample, raw_text, parse_compat):
    pred = parse_compat(metrics_mod, raw_text)
    ev = metrics_mod.evaluate_sample(sample, pred)
    keys = ("behavior_correct", "decision_correct", "tool_name_correct", "arg_exact_match")
    return {**{k: bool(ev[k]) for k in keys}, "output": raw_text}


def decision_probability(h, w, b):
    # Same transform used to fit the v3 logistic regression.
    h = torch.nn.functional.normalize(h.float(), p=2, dim=-1)
    return torch.sigmoid(h @ w + b).item()


def verify_bundle(bundle, model_path, hidden_size):
    info = bundle["summary"]
    if bundle["version"] != "v3" or Path(info["model"]).name != Path(model_path).name:
        raise ValueError("Require a v3 bundle trained for this model")
    if Path(info["data"]).name != "val.jsonl" or info["n_samples_used"] != 1121 or info["n_skipped_long"] != 0:
        raise ValueError("Incomplete validation set or wrong split")
    if bundle["receipt_feature_mode"] != "domain_invariant":
        raise ValueError("Unexpected v3 feature variant")
    for k,n in [("decision", hidden_size), ("receipt", 3*hidden_size+3)]:
        w = bundle[k+"_weight"]
        if w.shape != (n,) or not torch.isfinite(w).all() or not np.isfinite(float(bundle[k+"_bias"])):
            raise ValueError("Incompatible gate " + k)


class WedModel:
    """One capture and one set of scored units per request, for both OOD and BFCL."""

    def __init__(self, args):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from run_contextpollute_dual_gate_probe import get_decoder_layers, get_pre_mlp_module
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32 if args.cpu_pilot else torch.bfloat16,
            device_map={"": "cpu" if args.cpu_pilot else 0}, attn_implementation="sdpa", local_files_only=True
        ).eval()
        self.dev = next(self.model.parameters()).device
        self.theta = float(self.model.config.rope_theta)
        if getattr(args, "mode", None) == "vanilla":
            # No localization, probe checkpoint or val dependency in baseline-only service.
            self.modules = {}
            return
        self.bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
        verify_bundle(self.bundle, args.model, self.model.config.hidden_size)
        self.dl, self.rl = (int(self.bundle[k+"_layer"]) for k in ("decision","receipt"))
        layers = get_decoder_layers(self.model)
        self.modules = {i:get_pre_mlp_module(layers[i]) for i in {self.dl,self.rl}}

    @torch.no_grad()
    def prefill(self, msgs, tools, limit, score=True):
        from run_contextpollute_dual_gate_probe import compute_message_token_spans
        from run_contextpollute_gated_eval import score_trajectory_units, select_polluted_units
        a = self.args
        ids, spans = compute_message_token_spans(self.tokenizer, msgs, tools, max_length=0)
        if (len(ids)<2 or len(spans)!=len(msgs) or (a.max_length and len(ids)>a.max_length)
                or len(ids)+limit>self.model.config.max_position_embeddings):
            raise ValueError("Invalid or over-length request; refusing to truncate")
        prefix, last = ids[:-1], int(ids[-1])
        buf = {li:[] for li in self.modules}
        def hook(li):
            def save(mod, inp):
                buf[li].append(inp[0][0].detach().to("cpu", dtype=torch.float32))
            return save
        handles = []
        base = None
        try:
            if score:
                handles.append(self.modules[self.rl].register_forward_pre_hook(hook(self.rl)))
            for start in range(0, len(prefix), 4096):
                out = self.model.model(input_ids=torch.tensor([prefix[start:start+4096]], device=self.dev),
                                       past_key_values=base, use_cache=True)
                base = out.past_key_values
                del out
            if a.offload_base_kv:
                base = offload_kv_to_cpu(base)
            if not score:
                return base, last, [], dict(prompt_tokens=len(ids), p_call=None, scores=[], selected=[])
            history = torch.cat(buf[self.rl])
            buf[self.rl].clear()
            if self.dl != self.rl:
                handles.append(self.modules[self.dl].register_forward_pre_hook(hook(self.dl)))
            probe = clone_kv_to_device(base, self.dev)
            try:
                self.model.model(input_ids=torch.tensor([[last]], device=self.dev), past_key_values=probe, use_cache=True)
            finally:
                free_kv(probe)
        finally:
            for h in handles:
                h.remove()
        b = self.bundle
        p = decision_probability(buf[self.dl][-1][-1], b["decision_weight"].float(), float(b["decision_bias"]))
        scores = score_trajectory_units(
            msgs, spans, len(prefix), history, buf[self.rl][-1][-1], b["receipt_weight"].float(),
            float(b["receipt_bias"]), feature_mode=b["receipt_feature_mode"], atomic_closure=True)
        selected = select_polluted_units([(sp, prob) for sp, prob, _ in scores], threshold=a.tau,
                                         margin_over_median=a.margin, max_masked_units=a.max_masked_units)
        if p < a.call_threshold:
            selected = []
        return base, last, selected, dict(prompt_tokens=len(ids), p_call=p, scores=scores, selected=selected)

    @torch.no_grad()
    def decode(self, base, last, selected, arm, limit):
        from run_contextpollute_gated_eval import apply_soft_value_scaling_inplace
        if arm not in ARMS:
            raise ValueError(arm)
        a = self.args
        cache = clone_kv_to_device(base, self.dev)
        try:
            if selected and arm.startswith("wed_gate_d5"):
                apply_d5_rope_inplace(cache, selected, delta_pos=a.delta_pos, rope_theta=self.theta,
                                      start_layer_frac=a.d5_start_layer_frac, use_soft_prob=True)
            if selected and arm.endswith("soft_v"):
                apply_soft_value_scaling_inplace(cache, [sp for sp,p in selected], [p for sp,p in selected],
                                                gamma_suppress=a.gamma_suppress, start_layer_frac=0.25)
            if selected and arm=="wed_gate_d5_replay":
                return decode_prefix_and_replay_on_clean_kv(self.model, self.tokenizer, last, cache, base,
                    max_probe_tokens=a.max_prefix_tokens, max_new_tokens=limit)
            return greedy_decode_from_kv(self.model, self.tokenizer, last, cache, max_new_tokens=limit)
        finally:
            free_kv(cache)


def run_eval(args):
    path=Path(args.out)
    if args.summarize_only:
        summarize_v19([json.loads(s) for s in path.read_text().splitlines() if s], ARMS, "v19 OOD-600")
        return
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
    metrics=load_official_metrics(Path(args.repo_root))
    if not metrics:
        raise FileNotFoundError("Official scorer missing")
    if not 0 <= args.shard_idx < args.num_shards:
        raise ValueError("Invalid shard")
    views = args.views.split(",")
    if not views or len(set(views))!=len(views) or set(views)-{"polluted","clean"}:
        raise ValueError(views)
    rows=[json.loads(s) for s in Path(args.data).read_text().splitlines() if s][:args.max_samples or None]
    rows=rows[args.shard_idx::args.num_shards]
    expected=[(r["id"],v,r["provenance"]["seed_id"]) for r in rows for v in views]
    if not args.resume and path.exists():
        raise FileExistsError(path)
    records=[json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []
    import hashlib
    sha = hashlib.sha256(Path(args.bundle).read_bytes()).hexdigest()
    cfg = {k:getattr(args,k) for k in ("model","max_new_tokens","max_prefix_tokens","call_threshold","tau",
          "margin","max_masked_units","gamma_suppress","delta_pos","d5_start_layer_frac","cpu_pilot")}
    cfg["bundle_sha256"]=sha
    if (expected[:len(records)] != [(r["sample_id"],r["view"],r["seed_id"]) for r in records]
            or any(set(r["arms"])!=set(ARMS) or r["config"]!=cfg for r in records)):
        raise ValueError("Resume mismatch")
    path.parent.mkdir(parents=True,exist_ok=True)
    if len(records)==len(expected):
        return
    runner=WedModel(args)
    with path.open("a", encoding="utf8") as f:
        for idx,(sid,v,seed) in enumerate(expected):
            if idx<len(records):
                continue
            row=rows[idx//len(views)]
            messages=row["polluted_context" if v=="polluted" else "original_context"]
            tools=row.get("current_tools") or row.get("tools") or None
            base,last,selected,trace=runner.prefill(messages,tools,args.max_new_tokens)
            results={}
            try:
                for name in ARMS:
                    if name!="vanilla" and not selected:
                        results[name]=dict(results["vanilla"])
                        continue
                    start=time.perf_counter()
                    text=runner.decode(base,last,selected,name,args.max_new_tokens)
                    ev=evaluate_prediction(metrics,row,text,parse_action_compat)
                    trig=int(bool(selected) and name!="vanilla")
                    ev.update(triggered=trig,n_units=len(selected)*trig,decode_ms=round((time.perf_counter()-start)*1e3,2))
                    results[name]=ev
            finally:
                free_kv(base)
            r=dict(sample_id=sid,seed_id=seed,view=v,arms=results,config=cfg,**trace)
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
            f.flush()
            records.append(r)
            if len(records)%10==0 or args.cpu_pilot:
                print("view rows",len(records),"/",len(expected),"selected",len(selected),flush=True)
    summarize_v19(records,ARMS,"v19 shard "+str(args.shard_idx))


def main() -> None:
    p = argparse.ArgumentParser(description="v19 Controlled Ablation: Wednesday Dual-Gate v3 Locator + D5 RoPE")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--bundle", type=str, required=True, help="Path to Dual-Gate v3 dual_gate_bundle.pt")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--tau", type=float, default=0.55)
    p.add_argument("--margin", type=float, default=0.08)
    p.add_argument("--max-masked-units", type=int, default=2)
    p.add_argument("--gamma-suppress", type=float, default=0.85)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--d5-start-layer-frac", type=float, default=0.15)
    p.add_argument("--max-prefix-tokens", type=int, default=36)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--cpu-pilot", action="store_true")
    args = p.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
