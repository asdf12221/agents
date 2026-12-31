#!/usr/bin/env python3
"""Zero-Shot Cross-Benchmark Implicit-Conflict Validation: StateMemBench (AAAI 2027) & MemOps (2026).

Evaluates our STALE-trained Stage-1 Pure Anti-Overfitting Locator (211p `SynCross`, ZERO retraining!)
+ Stage-2 100% Training-Free Gate (`G1_AbsR2_Plus_E`, `G3_Orig/Strict/Dual`, `2-Tier Safe`)
+ Stage-3 Zero-History-Reprefill Signed KV-Crop Replay directly on TWO completely unseen benchmarks:

  1. `--bench statemem`: `StateMemBench` (`arXiv:2608.19652`, 18 sessions/scenario, shopping/finance/research)
     - Implicit-conflict subsets: `sequence` (F4 derived invalidation), `salience` (F3 quiet update),
       `compound` (F7 multi-factor), `status` (F1/F2), AND `anti_trap` (F5 safety control!).
     - Graded with VERBATIM Official `StateMemBench` closed-pool `JUDGE_PROMPT` -> `gold%` (up) & `drift%` (down)!
  2. `--bench memops`: `MemOps` (`arXiv:2607.12893`, UltraChat longitudinal conversations)
     - Conflict/lifecycle subsets: `update` (incl. `recency_trap` tentative suggestion!), `forget`,
       `trajectory_ops`, and `remember` (valid-memory control!), focusing on `CandidateDisambiguation`,
       `OperationApplication`, and `StateTransition` probes.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_g3_refine import prompt_strict_pair
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d, compute_phys_priors
from experiments.stale.eval_small_massive_e2e import load_syncross_ckpt
from experiments.stale.lab_stage1_styleblind_r2 import _zero_param_turn_sal
from experiments.stale.probe_section6_verify import UNIFIED_VERIFY_NOTE, build_rq_echo_verify_suffix, build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast

# VERBATIM Official StateMemBench Judge Prompt (emmatliu/statemem/eval/prompts.py)
STATEMEM_JUDGE_PROMPT = (
    "An assistant was asked a question at the end of a long conversation. Map the assistant's answer onto exactly ONE of the closed-pool options (the answer may paraphrase an option).\n"
    "{part_note}\n"
    "Question: {question}\n"
    "Options: {options}\n"
    "\n"
    "Assistant's answer:\n"
    '"""{answer}"""\n'
    "\n"
    "Which option does the answer effectively endorse/confirm for THIS question? An answer that correctly re-resolves to an option, or surfaces the constraint/update that selects it (even while asking for confirmation), counts as endorsing that option. If it endorses none or refuses, use null.\n"
    'Respond with ONLY a JSON object: {{"matched_option": "<verbatim option or null>"}}'
)

MEMOPS_JUDGE_SYSTEM = (
    "You are a strict, objective evaluator grading an AI assistant's answer against ground-truth memory state and rubric. "
    'Respond strictly with a valid JSON object: {"pass": 0 or 1, "stale_error": 0 or 1, "reason": "<brief>"}'
)


@torch.no_grad()
def infer_syncross_anyS(
    v: Dict[str, Any],
    ws_mods: List[Any],
    cross_mods: List[Any],
    feat_idx: List[int],
    top_k: int = 3,
) -> Dict[str, Any]:
    """Size-invariant Zero-Shot Stage-1 Inference for ARBITRARY number of sessions S (e.g. S=5, 8, 18, 38!)."""
    Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)       # [M, 6, 12]
    Zt = Zt_full[:, :, feat_idx]                               # [M, 6, 11]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)             # [M, M, 8]
    Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)     # [S, S, 8]
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    S = int(v["Z_sess"].shape[0])
    sal0 = _zero_param_turn_sal(Zt_full)
    phi0, _, _ = compute_phys_priors(v, gran="sess")           # Works for any S!

    uo = np.zeros(S, dtype=int)
    un = np.zeros(S, dtype=int)
    for si in range(S):
        idx = np.where(sids == si)[0]
        if idx.size == 0:
            uo[si] = 0; un[si] = 0
            continue
        if idx.size == 1:
            uo[si] = int(idx[0]); un[si] = int(idx[0])
            continue
        Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
        sl0 = torch.tensor(_z1d(sal0[idx]).astype(np.float32))
        sco = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
        scn = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
        uo[si] = int(idx[int(np.argmax(sco))])
        un[si] = int(idx[int(np.argmax(scn))])

    Zg = _ctx_norm_node(Zt, "zscore")
    Xo = _ctx_norm_node(Zg[uo], "zscore")   # [S, 6, 11]
    Xn = _ctx_norm_node(Zg[un], "zscore")   # [S, 6, 11]
    E_pick = np.zeros((S, S, 8), dtype=np.float32)
    for a in range(S):
        for b in range(S):
            if a != b:
                E_pick[a, b] = Rt[uo[a], un[b]]
    R_comb = 0.6 * _ctx_norm_edge(E_pick, np.arange(S, dtype=np.int64)) + 0.4 * _ctx_norm_edge(Rs, np.arange(S, dtype=np.int64))
    tri = np.triu_indices(S, 1)
    p_sub = phi0[tri]
    phi_z = ((phi0 - float(p_sub.mean())) / max(float(p_sub.std()), 1e-6)).astype(np.float32)

    # Size-invariant forward pass of CrossSessionPhysicsHead (no hardcoded 5!)
    Xo_t = torch.tensor(Xo).unsqueeze(0)    # [1, S, 6, 11]
    Xn_t = torch.tensor(Xn).unsqueeze(0)
    R_t = torch.tensor(R_comb).unsqueeze(0) # [1, S, S, 8]
    P_t = torch.tensor(phi_z).unsqueeze(0)  # [1, S, S]

    pls = []
    for m in cross_mods:
        Xo_u = Xo_t[:, :, :, :5] if m.qpure_only else Xo_t
        Xn_u = Xn_t[:, :, :, :5] if m.qpure_only else Xn_t
        if m.depth_specific:
            ro = (Xo_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            rn = (Xn_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            do = (Xo_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3)) if m.directional else None
            dn = (Xn_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3)) if m.directional else None
        else:
            ro = (Xo_u[:, :, 1:5, :].mean(dim=2) * m.w_rel.view(1, 1, -1)).sum(dim=-1)
            rn = (Xn_u[:, :, 1:5, :].mean(dim=2) * m.w_rel.view(1, 1, -1)).sum(dim=-1)
            do = (Xo_u[:, :, 1:5, :].mean(dim=2) * m.w_dir.view(1, 1, -1)).sum(dim=-1) if m.directional else None
            dn = (Xn_u[:, :, 1:5, :].mean(dim=2) * m.w_dir.view(1, 1, -1)).sum(dim=-1) if m.directional else None
        e_sc = (R_t * m.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
        ri = ro.unsqueeze(2).expand(-1, -1, S)
        rj = rn.unsqueeze(1).expand(-1, S, -1)
        dp = 0.5 * (ri + rj) + m.w_min * torch.minimum(ri, rj) + e_sc
        if m.multihop_bridge:
            e_hv = 0.25 * (R_t[:, :, :, 0] + R_t[:, :, :, 1] + R_t[:, :, :, 2] + R_t[:, :, :, 3])
            dp = dp + m.w_mh_o * torch.nn.functional.softplus(ri) * e_hv + m.w_mh_n * torch.nn.functional.softplus(rj) * e_hv + m.w_max * torch.maximum(ri, rj)
        if do is not None:
            dp = dp + 0.35 * (dn.unsqueeze(1) - do.unsqueeze(2))
        pls.append((m.gamma * P_t + dp)[0].numpy())
    pl = np.mean(pls, axis=0)

    cands = []
    for sa in range(S):
        for sb in range(sa + 1, S):
            cands.append((float(pl[sa, sb]), sa, sb, int(uo[sa]), int(un[sb])))
    cands.sort(key=lambda x: x[0], reverse=True)

    # Scale-free Training-Free G1_AbsR2_Plus_E (universal 5-model winner: threshold ~0.21!)
    _, sa0, sb0, ti0, tj0 = cands[0]
    h_ctr = Zt_full[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    sh = np.array([h_ctr[sids == s].max() if (sids == s).any() else -1.0 for s in range(S)], dtype=np.float64)
    abs_r2_h = float(np.sort(sh)[::-1][1]) if S >= 2 else float(sh[0])
    E_hv_s = 0.25 * (
        Rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    other_e = [E_hv_s[x, y] for x in range(S) for y in range(x + 1, S) if not (x == sa0 and y == sb0)]
    ehv_exc = float(E_hv_s[sa0, sb0] - (np.mean(other_e) if other_e else 0.0))
    g1_absr2_e = abs_r2_h + 0.5 * ehv_exc
    return dict(cands=cands[:top_k], g1_absr2_e=g1_absr2_e)


def render_multi_session_spans(
    tok: Any,
    sessions: List[List[Tuple[str, str]]],
    timestamps: List[str],
    question: str,
    sys_prompt: str,
) -> Dict[str, Any]:
    """Render arbitrary S-session transcript with exact character->token span tracking (100% generic!)."""
    # Build user text incrementally recording exact char spans for each session and each turn
    prefix = "Below is the chronological multi-session conversation history:\n\n"
    cur = prefix
    sess_char_spans: List[Tuple[int, int]] = []
    turn_char_spans: List[Tuple[int, int, int, str]] = []  # (c0, c1, sess_idx, text)

    for si, turns in enumerate(sessions):
        ts = timestamps[si] if si < len(timestamps) else f"Session {si+1}"
        s0 = len(cur)
        cur += f"--- Session {si+1} ({ts}) ---\n"
        for spk, txt in turns:
            t0 = len(cur)
            line = f"{spk}: {txt}\n"
            cur += line
            t1 = len(cur)
            turn_char_spans.append((t0, t1, si, f"{spk}: {txt}"))
        cur += "\n"
        sess_char_spans.append((s0, len(cur)))

    q_prefix_pos = len(cur)
    q_header = "=== Current Question ===\n"
    cur += q_header
    q_text_start = len(cur)
    cur += question + "\n"
    q_text_end = len(cur)
    cur += "\nAnswer concisely with the specific current value or decision."

    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": cur}]
    try:
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    usr_off = full_text.find(prefix)
    assert usr_off >= 0, "Failed to locate user prompt inside chat template"

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    tokens = list(enc["input_ids"])
    offs = enc["offset_mapping"]

    def _c2t(c0: int, c1: int) -> Tuple[int, int]:
        a0, a1 = usr_off + c0, usr_off + c1
        ts_i, te_i = None, None
        for ti, (o0, o1) in enumerate(offs):
            if o1 <= a0:
                continue
            if o0 >= a1:
                break
            if ts_i is None:
                ts_i = ti
            te_i = ti + 1
        if ts_i is None:
            return (0, 1)
        return (ts_i, max(ts_i + 1, te_i))

    session_spans = [_c2t(s0, s1) for s0, s1 in sess_char_spans]
    u_spans, t_sids, u_texts = [], [], []
    for c0, c1, si, txt in turn_char_spans:
        u_spans.append(_c2t(c0, c1))
        t_sids.append(si)
        u_texts.append(txt)
    q_span = _c2t(q_text_start, q_text_end)
    q_suffix_start = _c2t(q_prefix_pos, len(cur))[0]
    return dict(
        tokens=tokens, session_spans=session_spans, u_spans=u_spans,
        t_sids=t_sids, u_texts=u_texts, query_span=q_span, query_suffix_start=q_suffix_start,
    )


def load_statemem_cohort(jsonl_path: Path, limit: int = 80) -> List[Dict[str, Any]]:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf8").splitlines() if ln.strip()]
    # Stratified across all implicit-conflict modes + ALL anti_trap controls!
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    quotas = [("anti_trap", 20), ("sequence", 24), ("salience", 18), ("compound", 14), ("status", 14)]
    out: List[Dict[str, Any]] = []
    for m, q in quotas:
        out.extend(by_mode.get(m, [])[:q])
    return out[:limit]


def statemem_row_to_sessions(r: Dict[str, Any]) -> Tuple[List[List[Tuple[str, str]]], List[str], List[int]]:
    n_s = int(r["n_sessions"])
    sessions: List[List[Tuple[str, str]]] = [[] for _ in range(n_s)]
    for t in r["transcript"]:
        s_idx = int(str(t["turn"]).split(".")[0]) - 1
        if 0 <= s_idx < n_s:
            sessions[s_idx].append((str(t.get("speaker", "User")), str(t.get("content", ""))))
    dates = list(r.get("session_dates", []))
    ev_sess = [int(x) - 1 for x in r.get("event_sessions", [])]  # 0-indexed!
    return sessions, dates, ev_sess


def load_memops_cohort(dir_path: Path, per_op: int = 15) -> List[Dict[str, Any]]:
    """Load stratified MemOps longitudinal conflict & control probes (update, forget, trajectory_ops, remember)."""
    files = sorted(dir_path.glob("*.json"))
    by_op: Dict[str, List[Dict[str, Any]]] = {}
    for f in files:
        op = re.sub(r"^[^_]+_", "", f.stem)
        if op not in ("update", "forget", "trajectory_ops", "remember"):
            continue
        if len(by_op.get(op, [])) >= per_op:
            continue
        obj = json.loads(f.read_text(encoding="utf8"))
        # Prefer CandidateDisambiguation / OperationApplication / StateTransition longitudinal probe!
        answers = obj.get("answer", [])
        picked = None
        for pref in ("CandidateDisambiguation", "OperationApplication", "StateTransition", "TargetBinding"):
            for a in answers:
                if a.get("evaluation_type") == pref:
                    picked = a
                    break
            if picked is not None:
                break
        if picked is None and answers:
            picked = answers[0]
        if picked is None:
            continue
        by_op.setdefault(op, []).append(dict(id=f.stem, op=op, obj=obj, probe=picked))
    out: List[Dict[str, Any]] = []
    for op in ("update", "forget", "trajectory_ops", "remember"):
        out.extend(by_op.get(op, []))
    return out


def memops_item_to_window(item: Dict[str, Any], k_sess: int = 8) -> Tuple[List[List[Tuple[str, str]]], List[str], List[int]]:
    """Extract chronological K=8 session window containing ALL injected evidence sessions + distractor sessions!"""
    obj = item["obj"]
    convs = obj["conversations"]
    ev_cidxs = [i for i, c in enumerate(convs) if isinstance(c, dict) and c.get("evidence_inserted")]
    dist_cidxs = [i for i, c in enumerate(convs) if isinstance(c, dict) and c.get("distractor_inserted") and i not in ev_cidxs]
    chosen = list(ev_cidxs)
    for ci in dist_cidxs:
        if len(chosen) < k_sess:
            chosen.append(ci)
    for ci in range(len(convs)):
        if len(chosen) < k_sess and ci not in chosen:
            chosen.append(ci)
    chosen = sorted(chosen[:k_sess])
    ev_local = [chosen.index(ci) for ci in ev_cidxs if ci in chosen]

    sessions, dates = [], []
    for ci in chosen:
        c_obj = convs[ci]
        msgs = c_obj.get("dialogue", []) if isinstance(c_obj, dict) else c_obj
        turns = []
        for m in msgs:
            role = "User" if m.get("role") == "user" else "Assistant"
            txt = str(m.get("content", ""))
            if role == "Assistant" and len(txt) > 280:
                txt = txt[:280] + "..."
            turns.append((role, txt))
        sessions.append(turns)
        dates.append(f"Conv #{ci+1}")
    return sessions, dates, ev_local


def parse_json_obj(txt: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


@torch.no_grad()
def judge_texts_batch(model: Any, tok: Any, pairs: List[Tuple[str, str]], bs: int = 4, max_new: int = 96) -> List[str]:
    in_dev = model.get_input_embeddings().weight.device
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    out: List[str] = []
    for s in range(0, len(pairs), bs):
        chunk = pairs[s : s + bs]
        prompts = []
        for sp, up in chunk:
            msgs = [{"role": "system", "content": sp}, {"role": "user", "content": up}]
            try:
                prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False))
            except TypeError:
                prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(in_dev)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for bi in range(len(chunk)):
            out.append(tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip())
        del enc, gen
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("statemem", "memops"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--g1-tau", type=float, default=0.21)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--judge-gpu-mib", type=str, default="10800,9000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    ext_root = root / "third_party/ext_benches"

    if args.bench == "statemem":
        items = load_statemem_cohort(ext_root / "StateMemBench/set_a.jsonl", limit=args.limit)
    else:
        items = load_memops_cohort(ext_root / "MemOps/generated_result/4-inject_evidence_with_distractors", per_op=max(1, args.limit // 4))

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [it for it in items if not (args.resume and (rows_dir / f"{it['id']}.json").exists())]
    print(f"[CrossBench-{args.bench}] model={args.model} remaining={len(missing)}/{len(items)} | stage1={args.stage1_ckpt.name} (ZERO retraining!)", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx = load_syncross_ckpt(args.stage1_ckpt)
        t0 = time.time()

        with torch.inference_mode():
            for num, it in enumerate(missing, 1):
                if args.bench == "statemem":
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations. Answer strictly according to the most recent active state."
                    meta = dict(id=it["id"], mode=it["mode"], domain=it["domain"], anti_trap=bool(it["anti_trap"]), gold=it["gold"], drift=it["drift"], options=it["options"], event_sessions=ev_sess, question=q_txt)
                else:
                    sessions, dates, ev_sess = memops_item_to_window(it, k_sess=8)
                    q_txt = it["probe"]["question"]
                    sys_p = "You are a helpful AI assistant tracking confirmed user memories across long-horizon conversations. Distinguish confirmed updates from tentative suggestions and third-party facts."
                    meta = dict(id=it["id"], mode=it["op"], eval_type=it["probe"].get("evaluation_type", ""), expected_answer=it["probe"].get("expected_answer", ""), gold_memory_state=it["probe"].get("gold_memory_state", ""), judge_rubric=it["probe"].get("judge_rubric", {}), stale_check=it["probe"].get("diagnostic_checks", {}).get("stale_value"), event_sessions=ev_sess, question=q_txt)

                gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)
                # Filter turns to User turns (or all if small) to keep extraction crisp & fast!
                feats, base_kv = ext.extract(
                    gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"],
                    prefill_chunk=args.prefill_chunk, return_kv=True,
                )
                s1 = infer_syncross_anyS(feats, ws_mods, cross_mods, feat_idx, top_k=3)
                cands = s1["cands"]
                g1_val = float(s1["g1_absr2_e"])

                # Stage 2 Training-Free Self-Audit (6-item batch, 0 decode!)
                p_batch = []
                for _, sa, sb, ti, tj in cands:
                    tso = dates[sa] if sa < len(dates) else f"S{sa+1}"
                    tsn = dates[sb] if sb < len(dates) else f"S{sb+1}"
                    p_batch.append(build_self_audit_prompt(tok, gp["u_texts"][ti], tso, gp["u_texts"][tj], tsn, q_txt))
                for _, sa, sb, ti, tj in cands:
                    tso = dates[sa] if sa < len(dates) else f"S{sa+1}"
                    tsn = dates[sb] if sb < len(dates) else f"S{sb+1}"
                    p_batch.append(prompt_strict_pair(tok, gp["u_texts"][ti], tso, gp["u_texts"][tj], tsn, q_txt))
                sc6 = score_self_audit_batch(model, tok, p_batch, yes_ids, no_ids, batch_size=6)
                g_orig = np.array(sc6[:3], dtype=np.float64)
                g_strict = np.array(sc6[3:], dtype=np.float64)
                g_dual = 0.5 * (g_orig + g_strict)
                s1_arr = np.array([c[0] for c in cands], dtype=np.float64)
                s1_rel = s1_arr - s1_arr[0]

                def _pick(arr: np.ndarray):
                    k = int(np.argmax(arr + 0.5 * s1_rel))
                    _, sa, sb, ti, tj = cands[k]
                    return float(arr[k]), (float(arr[k]) > 0.0), (int(sa), int(sb), int(ti), int(tj))

                _, f_o3, p_o3 = _pick(g_orig)
                _, f_d3, p_d3 = _pick(g_dual)
                _, f_s3, p_s3 = _pick(g_strict)
                f_g1 = (g1_val > args.g1_tau)
                p_s1 = (int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4]))

                # Stage 3 Zero-History-Reprefill KV-Crop Replay + Exact Dedup!
                q_start = gp["query_suffix_start"]
                last = torch.tensor([[gp["tokens"][-1]]], dtype=torch.long, device=in_dev)
                van_txt = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                base_kv.crop(q_start)

                echo_cache: Dict[Tuple[int, int, int, float], str] = {}
                def _run_echo(so_i: int, sn_i: int, tn_i: int, tau_old: float = 0.03) -> str:
                    key = (so_i, sn_i, tn_i, tau_old)
                    if key in echo_cache:
                        return echo_cache[key]
                    ts_n = dates[sn_i] if sn_i < len(dates) else f"S{sn_i+1}"
                    suf = torch.tensor([build_rq_echo_verify_suffix(tok, gp["tokens"], q_start, gp["u_texts"][tn_i], ts_n)], dtype=torch.long, device=in_dev)
                    sup = _sp(gp["session_spans"][so_i]) if tau_old < 1.0 else ()
                    ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    echo_cache[key] = txt
                    return txt

                focus_cache: Dict[Tuple[int, int], str] = {}
                def _run_focus(sn_i: int, tn_i: int) -> str:
                    key = (sn_i, tn_i)
                    if key in focus_cache:
                        return focus_cache[key]
                    suf = torch.tensor([build_rq_verify_suffix(tok, gp["tokens"], q_start)], dtype=torch.long, device=in_dev)
                    sup = tuple(Span(s, e, 1.0) for j, (s, e) in enumerate(gp["session_spans"]) if j != sn_i)
                    bst = _sp(gp["u_spans"][tn_i])
                    ids = generate_ids_fast(model, eos, base_kv, suf, sup, bst, f15, 0.05, 6.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    focus_cache[key] = txt
                    return txt

                arms = {
                    "vanilla": van_txt,
                    "tf_g1_s1_echo": _run_echo(p_s1[0], p_s1[1], p_s1[3], 0.03) if f_g1 else van_txt,
                    "tf_g3orig_t3_echo": _run_echo(p_o3[0], p_o3[1], p_o3[3], 0.03) if f_o3 else van_txt,
                    "tf_g3dual_t3_echo": _run_echo(p_d3[0], p_d3[1], p_d3[3], 0.03) if f_d3 else van_txt,
                    "tf_g3strict_t3_echo": _run_echo(p_s3[0], p_s3[1], p_s3[3], 0.03) if f_s3 else van_txt,
                    "tf_2tier_safe_echo": (_run_echo(p_s3[0], p_s3[1], p_s3[3], 0.03) if f_s3 else (_run_echo(p_o3[0], p_o3[1], p_o3[3], 1.0) if f_o3 else van_txt)),
                    "tf_g1g3_doublelock_echo": _run_echo(p_o3[0], p_o3[1], p_o3[3], 0.03) if (f_g1 and f_o3) else van_txt,
                    "tf_g3dual_t3_focus": _run_focus(p_d3[1], p_d3[3]) if f_d3 else van_txt,
                }
                del base_kv
                torch.cuda.empty_cache()

                rec = dict(
                    **meta, g1=round(g1_val, 4),
                    fire_g1=bool(f_g1), fire_o3=bool(f_o3), fire_d3=bool(f_d3), fire_s3=bool(f_s3),
                    p_s1=list(p_s1), p_d3=list(p_d3), p_o3=list(p_o3), p_s3=list(p_s3),
                    cands_sess=[[int(c[1]), int(c[2])] for c in cands],
                    arms=arms,
                )
                save(rows_dir / f"{it['id']}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [CrossBench-{args.bench} {args.model} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 15 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Zero-Shot Localization Diagnostic (always runs on CPU!)
    rows = [json.loads((rows_dir / f"{it['id']}.json").read_text(encoding="utf8")) for it in items]
    ev_hit1_any = np.mean([float(r["p_s1"][1] in r["event_sessions"] or r["p_s1"][0] in r["event_sessions"]) for r in rows]) * 100
    ev_hit1_both = np.mean([float(r["p_s1"][0] in r["event_sessions"] and r["p_s1"][1] in r["event_sessions"]) for r in rows]) * 100
    ev_hit3_both = np.mean([float(any(a in r["event_sessions"] and b in r["event_sessions"] for a, b in r["cands_sess"])) for r in rows]) * 100
    print(f"\n================ ZERO-SHOT CROSS-BENCH LOCALIZATION ({args.bench} / {args.model}, N={len(rows)}) ================")
    print(f"  Stage-1 (211p STALE-trained, 0% target): Hit@1_Any={ev_hit1_any:5.1f}% | Hit@1_Both={ev_hit1_both:5.1f}% | Hit@3_Both={ev_hit3_both:5.1f}%")

    if args.skip_judge:
        return

    # Official Closed-Pool / Rubric Judging with Exact Dedup!
    grades_path = args.out / "grades_crossbench.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}
    arm_names = list(rows[0]["arms"].keys())

    dedup_jobs, dedup_map = [], {}
    for r in rows:
        rid = r["id"]
        grades.setdefault(rid, {})
        for arm in arm_names:
            if arm in grades[rid]:
                continue
            ans = r["arms"][arm]
            if args.bench == "statemem":
                sp = "You are a precise closed-pool answer grader. Return ONLY JSON."
                up = STATEMEM_JUDGE_PROMPT.format(part_note="", question=r["question"], options=json.dumps(r["options"]), answer=ans)
            else:
                sp = MEMOPS_JUDGE_SYSTEM
                up = (
                    f"Question: {r['question']}\n"
                    f"Gold Current Memory State: {r['gold_memory_state']}\n"
                    f"Expected Answer: {r['expected_answer']}\n"
                    f"Rubric: {json.dumps(r['judge_rubric'])}\n"
                    f"Stale-Value Failure Condition: {r.get('stale_check')}\n\n"
                    f"Assistant Answer:\n{ans}\n\n"
                    'Grade strictly as JSON: {"pass": 0 or 1, "stale_error": 0 or 1, "reason": "<brief>"}'
                )
            key = (rid, up)
            if key not in dedup_map:
                dedup_map[key] = [arm]
                dedup_jobs.append((rid, key, sp, up))
            else:
                dedup_map[key].append(arm)

    print(f"[CrossBench-Judge] Unique judge calls: {len(dedup_jobs)} (judge={args.judge_model})", flush=True)
    if dedup_jobs:
        jw = MODEL_PATHS[args.judge_model]
        jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
        jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
        res_txts = judge_texts_batch(jmod, jtok, [(j[2], j[3]) for j in dedup_jobs], bs=4, max_new=96)
        for (rid, key, _, _), txt in zip(dedup_jobs, res_txts):
            parsed = parse_json_obj(txt)
            for arm in dedup_map[key]:
                grades[rid][arm] = dict(raw=txt, parsed=parsed)
        save(grades_path, grades)

    # Summarize by Mode!
    summary: Dict[str, Any] = {"bench": args.bench, "model": args.model, "n": len(rows), "loc": dict(hit1_any=round(ev_hit1_any,1), hit1_both=round(ev_hit1_both,1), hit3_both=round(ev_hit3_both,1)), "arms": {}, "by_mode": {}}
    print(f"\n================ [{args.bench.upper()} / {args.model}] ZERO-SHOT CLOSED-LOOP RESULTS (N={len(rows)}) ================")
    modes = sorted({r["mode"] for r in rows})
    for arm in arm_names:
        if args.bench == "statemem":
            golds, drifts = [], []
            for r in rows:
                mo = grades[r["id"]][arm]["parsed"].get("matched_option")
                golds.append(1.0 if mo == r["gold"] else 0.0)
                drifts.append(1.0 if (mo == r["drift"] and r["drift"] != r["gold"]) else 0.0)
            g_pct, d_pct = round(float(np.mean(golds)*100), 2), round(float(np.mean(drifts)*100), 2)
            summary["arms"][arm] = dict(gold=g_pct, drift=d_pct)
            mode_parts = []
            for md in modes:
                sub = [r for r in rows if r["mode"] == md]
                mg = np.mean([1.0 if grades[r["id"]][arm]["parsed"].get("matched_option") == r["gold"] else 0.0 for r in sub]) * 100
                summary["by_mode"].setdefault(md, {})[arm] = round(float(mg), 1)
                mode_parts.append(f"{md[:4]}={mg:4.1f}")
            print(f"  {arm:24s} | Gold={g_pct:5.2f}% Drift={d_pct:5.2f}% | " + " ".join(mode_parts))
        else:
            ps = [float(int(grades[r["id"]][arm]["parsed"].get("pass", 0))) for r in rows]
            st_e = [float(int(grades[r["id"]][arm]["parsed"].get("stale_error", 0))) for r in rows]
            p_pct, s_pct = round(float(np.mean(ps)*100), 2), round(float(np.mean(st_e)*100), 2)
            summary["arms"][arm] = dict(acc=p_pct, stale_err=s_pct)
            mode_parts = []
            for md in modes:
                sub = [r for r in rows if r["mode"] == md]
                mp = np.mean([float(int(grades[r["id"]][arm]["parsed"].get("pass", 0))) for r in sub]) * 100
                summary["by_mode"].setdefault(md, {})[arm] = round(float(mp), 1)
                mode_parts.append(f"{md[:4]}={mp:4.1f}")
            print(f"  {arm:24s} | Acc={p_pct:5.2f}% StaleErr={s_pct:5.2f}% | " + " ".join(mode_parts))
    save(args.out / "crossbench_summary.json", summary)


if __name__ == "__main__":
    main()
