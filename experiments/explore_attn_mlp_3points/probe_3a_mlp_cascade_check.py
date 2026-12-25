#!/usr/bin/env python3
"""Probe 3A (Point ③-Intervention): Does Late-Layer Attention Isolation Automatically Extinguish MLP Amplification?

Directly tests the cascade hypothesis:
  In Stage 1, flipped samples showed massive late-layer negative MLP pushes (e.g., Qwen3-4B
  L30 dM=-2.65, L35 dM=-4.19) alongside late Attention hijacking (L33 dA=-3.80).
  If MLP is a downstream cascade amplifier (rather than an independent pollution source),
  then isolating ONLY late-layer Attention KV (`late_v_zero` / `late_head_v_zero`) WITHOUT
  touching MLP weights should automatically extinguish the negative MLP shift (dM -> 0)!

Outputs per-layer `(dA_van, dM_van)` vs `(dA_lateV0, dM_lateV0)` and the exact
`MLP Cascade Extinguish Ratio` on the late band.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from kv_isolation_core import (
    apply_head_selective_v_isolation_inplace,
    apply_layer_v_isolation_inplace,
    clone_kv_to_device,
    score_poison_reading_kv_heads,
)
from run_late_kv_eval import (
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)):
            return cur
    raise ValueError(f"Cannot locate layers on {type(model).__name__}")


def _get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    return model.get_output_embeddings().weight


class _LastTokenAttnMLPProbe:
    def __init__(self, model: nn.Module) -> None:
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        self._handles: List[Any] = []
        self.attn_w: Dict[int, torch.Tensor] = {}
        self.mlp_w: Dict[int, torch.Tensor] = {}

    def __enter__(self) -> "_LastTokenAttnMLPProbe":
        self.attn_w.clear()
        self.mlp_w.clear()
        for li, layer in enumerate(self.layers):
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
            if attn is not None:
                def _ha(idx: int):
                    def _fn(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        self.attn_w[idx] = t[0, -1, :].detach().float().cpu()
                    return _fn
                self._handles.append(attn.register_forward_hook(_ha(li)))
            if mlp is not None:
                def _hm(idx: int):
                    def _fn(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        self.mlp_w[idx] = t[0, -1, :].detach().float().cpu()
                    return _fn
                self._handles.append(mlp.register_forward_hook(_hm(li)))
        return self

    def __exit__(self, *args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def project(self, d_vec: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        a = np.zeros(self.n_layers, dtype=np.float64)
        m = np.zeros(self.n_layers, dtype=np.float64)
        d = d_vec.detach().float().cpu()
        for li in range(self.n_layers):
            if li in self.attn_w:
                a[li] = float(torch.dot(self.attn_w[li], d).item())
            if li in self.mlp_w:
                m[li] = float(torch.dot(self.mlp_w[li], d).item())
        return a, m


@torch.no_grad()
def _find_divergence(
    model: nn.Module,
    c_ids: torch.Tensor,
    p_ids: torch.Tensor,
    max_steps: int = 32,
) -> Tuple[List[int], int, int, bool]:
    out_c = model(input_ids=c_ids, use_cache=True)
    out_p = model(input_ids=p_ids, use_cache=True)
    kvc, kvp = out_c.past_key_values, out_p.past_key_values
    yc = int(out_c.logits[0, -1].argmax().item())
    yp = int(out_p.logits[0, -1].argmax().item())
    if yc != yp:
        return [], yc, yp, True
    shared = [yc]
    dev = c_ids.device
    for _ in range(max_steps - 1):
        nxt = torch.tensor([[yc]], dtype=torch.long, device=dev)
        out_c = model(input_ids=nxt, past_key_values=kvc, use_cache=True)
        out_p = model(input_ids=nxt, past_key_values=kvp, use_cache=True)
        kvc, kvp = out_c.past_key_values, out_p.past_key_values
        yc = int(out_c.logits[0, -1].argmax().item())
        yp = int(out_p.logits[0, -1].argmax().item())
        if yc != yp:
            return shared, yc, yp, True
        shared.append(yc)
    return [], shared[0], shared[0], False


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Probe 3A: MLP Cascade Extinguish Verification")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--start-layer-frac", type=float, default=0.70)
    ap.add_argument("--head-top-frac", type=float, default=0.30)
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_map[args.dtype], device_map="auto", trust_remote_code=True
    )
    model.eval()
    dev = next(model.parameters()).device
    w_u = _get_lm_head_weight(model)

    rows = load_jsonl(args.data, max_samples=args.max_samples)

    clean_a_all, clean_m_all = [], []
    van_a_all, van_m_all = [], []
    late_a_all, late_m_all = [], []
    head_a_all, head_m_all = [], []
    rescued_late, rescued_head = 0, 0
    t0 = time.time()

    for idx, row in enumerate(rows):
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, _ = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)

        shared, yc, yp, diverged = _find_divergence(model, c_ids, p_ids)
        if not diverged:
            continue

        if shared:
            suf = torch.tensor([shared], dtype=torch.long, device=dev)
            c_full = torch.cat([c_ids, suf], dim=1)
            p_full = torch.cat([p_ids, suf], dim=1)
        else:
            c_full, p_full = c_ids, p_ids

        spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_full.shape[1] - 1)
        if not spans:
            continue

        d_vec = (w_u[yc].detach().float() - w_u[yp].detach().float()).cpu()
        last_id = int(p_full[0, -1].item())

        with torch.no_grad():
            # Clean probe
            with _LastTokenAttnMLPProbe(model) as pr:
                _ = model(input_ids=c_full, use_cache=False)
                ca, cm = pr.project(d_vec)

            # Shared polluted prefix KV
            base_kv = model(input_ids=p_full[:, :-1], use_cache=True).past_key_values
            cur = torch.tensor([[last_id]], dtype=torch.long, device=dev)

            # 1) Vanilla polluted
            with _LastTokenAttnMLPProbe(model) as pr:
                _ = model(input_ids=cur, past_key_values=clone_kv_to_device(base_kv, dev), use_cache=True)
                va, vm = pr.project(d_vec)

            # 2) late_v_zero (ONLY late Attention KV isolated, MLP untouched!)
            kv_l = clone_kv_to_device(base_kv, dev)
            apply_layer_v_isolation_inplace(kv_l, spans, start_layer_frac=args.start_layer_frac, end_layer_frac=1.0, scale_factor=0.0)
            with _LastTokenAttnMLPProbe(model) as pr:
                out_l = model(input_ids=cur, past_key_values=kv_l, use_cache=True)
                la, lm_v = pr.project(d_vec)
            if int(out_l.logits[0, -1].argmax().item()) == yc:
                rescued_late += 1

            # 3) late_head_v_zero
            h_scores = score_poison_reading_kv_heads(model, last_id, base_kv, spans, start_layer_frac=args.start_layer_frac)
            kv_h = clone_kv_to_device(base_kv, dev)
            apply_head_selective_v_isolation_inplace(kv_h, spans, h_scores, head_top_frac=args.head_top_frac, scale_factor=0.0)
            with _LastTokenAttnMLPProbe(model) as pr:
                out_h = model(input_ids=cur, past_key_values=kv_h, use_cache=True)
                ha, hm = pr.project(d_vec)
            if int(out_h.logits[0, -1].argmax().item()) == yc:
                rescued_head += 1

            del base_kv, kv_l, kv_h

        clean_a_all.append(ca); clean_m_all.append(cm)
        van_a_all.append(va); van_m_all.append(vm)
        late_a_all.append(la); late_m_all.append(lm_v)
        head_a_all.append(ha); head_m_all.append(hm)

        if len(van_a_all) % 25 == 0:
            print(f"  [Probe 3A] flipped={len(van_a_all)} elapsed={time.time()-t0:.1f}s", flush=True)

    n_f = len(van_a_all)
    if n_f == 0:
        print("No flipped samples found.")
        return

    ca_m = np.mean(clean_a_all, axis=0); cm_m = np.mean(clean_m_all, axis=0)
    va_m = np.mean(van_a_all, axis=0); vm_m = np.mean(van_m_all, axis=0)
    la_m = np.mean(late_a_all, axis=0); lm_m = np.mean(late_m_all, axis=0)
    ha_m = np.mean(head_a_all, axis=0); hm_m = np.mean(head_m_all, axis=0)

    L = len(ca_m)
    l_start = int(math.floor(L * args.start_layer_frac))

    # Cascade Extinguish Ratio on late band [l_start, L):
    # How much of the negative MLP hijack sum(min(0, vm - cm)) is removed by late_v_zero?
    dM_van = vm_m - cm_m
    dM_late = lm_m - cm_m
    dM_head = hm_m - cm_m
    dA_van = va_m - ca_m
    dA_late = la_m - ca_m

    neg_van_sum = float(np.sum(np.minimum(0.0, dM_van[l_start:])))
    neg_late_sum = float(np.sum(np.minimum(0.0, dM_late[l_start:])))
    neg_head_sum = float(np.sum(np.minimum(0.0, dM_head[l_start:])))
    extinguish_late = (1.0 - neg_late_sum / (neg_van_sum - 1e-12)) * 100.0
    extinguish_head = (1.0 - neg_head_sum / (neg_van_sum - 1e-12)) * 100.0

    print("=" * 100)
    print(f"PROBE 3A: MLP Cascade Extinguish Check | {args.model} | Flipped N={n_f} | L_start=L{l_start}")
    print("=" * 100)
    print("Layer |  dA_van  dA_late |  dM_van  dM_late  dM_head")
    print("-" * 60)
    for li in range(l_start, L):
        print(f"L{li:02d}   | {dA_van[li]:+7.2f}  {dA_late[li]:+7.2f} | {dM_van[li]:+7.2f}  {dM_late[li]:+7.2f}  {dM_head[li]:+7.2f}")
    print("-" * 100)
    print(f"Late-Band Negative MLP Push Sum: Vanilla={neg_van_sum:+.2f} -> LateV0={neg_late_sum:+.2f} (Extinguished: {extinguish_late:.1f}%)")
    print(f"Late-Band Negative MLP Push Sum: Vanilla={neg_van_sum:+.2f} -> HeadV0={neg_head_sum:+.2f} (Extinguished: {extinguish_head:.1f}%)")
    print(f"Token-Level Rescue Rate: LateV0={rescued_late}/{n_f} ({rescued_late/n_f*100:.1f}%) | HeadV0={rescued_head}/{n_f} ({rescued_head/n_f*100:.1f}%)")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "config": vars(args),
                "n_flipped": n_f,
                "l_start": l_start,
                "extinguish_late_pct": extinguish_late,
                "extinguish_head_pct": extinguish_head,
                "rescued_late_pct": rescued_late / n_f * 100.0,
                "rescued_head_pct": rescued_head / n_f * 100.0,
                "dA_van": dA_van.tolist(),
                "dA_late": dA_late.tolist(),
                "dM_van": dM_van.tolist(),
                "dM_late": dM_late.tolist(),
                "dM_head": dM_head.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Probe 3A results to {out_p}")


if __name__ == "__main__":
    main()
