"""Core Common Utilities for the HistoFlow ICML Experiment Suite (Modules R, D, H).

Provides:
  - Canonical deterministic feature assembly (28d / 36d / 71d) with SHA256 cache auditing (Module R)
  - Strict seed_id-grouped splitting & split-conformal deployment calibration (Module D)
  - Event/trajectory metrics (EvAUC, EvAUPRC, TrAUC, TPR@1/5/10% FPR, Hit@1/3)
  - 10,000-resample seed_id-clustered paired bootstrap CI, Holm-Bonferroni correction,
    one-sided 95% Clopper-Pearson upper bound, E4 Delta-U(pi) curve, and audit manifests (Module H)
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Module R: Canonical Feature Assembly & Cache Integrity Hashing
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha(cwd: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def assemble_canonical_features(
    cache: Dict[str, Any],
    prefix: str,
    mode: str,
) -> Tuple[np.ndarray, List[List[int]], List[str]]:
    """Canonical feature ordering resolving V10 vs D8 column-order discrepancy.

    Canonical layouts:
      - '71d': [0:14 struct | 14:26 dyn_v2 | 26:42 pca16 | 42:53 r1_3 | 53:57 r2_1 | 57:62 r2_5 | 62:66 r3_2 | 66:71 r3_5]
               3 physical blocks: struct=[0..13], dyn_phys=[14..25, 42..70], pca=[26..41]
      - '36d': [0:14 struct | 14:26 dyn_v2 | 26:31 r3_5 | 31:36 pca5]
               3 physical blocks: struct=[0..13], dyn_phys=[14..30], pca=[31..35]
      - '28d': [0:12 dyn_v2 | 12:23 r1_3 | 23:28 r3_5] (pure frozen-LLM internal physics)
               2 physical blocks: dyn_v2=[0..11], phys_new=[12..27]
      - '42d': [0:14 struct | 14:26 dyn_v2 | 26:42 pca16]
               3 physical blocks: struct=[0..13], dyn_v2=[14..25], pca=[26..41]
    """
    b = cache[f"{prefix}_base_v2"].astype(np.float32)
    assert b.shape[1] == 42, f"Expected base_v2 dim=42, got {b.shape[1]}"
    struct = b[:, 0:14]
    dyn_v2 = b[:, 14:26]
    pca16 = b[:, 26:42]
    pca5 = b[:, 26:31]
    r1_3 = cache[f"{prefix}_f_r1_3"].astype(np.float32)
    r2_1 = cache[f"{prefix}_f_r2_1"].astype(np.float32)
    r2_5 = cache[f"{prefix}_f_r2_5"].astype(np.float32)
    r3_2 = cache[f"{prefix}_f_r3_2"].astype(np.float32)
    r3_5 = cache[f"{prefix}_f_r3_5"].astype(np.float32)

    if mode == "71d":
        X = np.concatenate([struct, dyn_v2, pca16, r1_3, r2_1, r2_5, r3_2, r3_5], axis=1)
        blocks = [list(range(0, 14)), list(range(14, 26)) + list(range(42, 71)), list(range(26, 42))]
        names = ["struct(14)", "dyn_phys(41)", "pca16(16)"]
    elif mode == "36d":
        X = np.concatenate([struct, dyn_v2, r3_5, pca5], axis=1)
        blocks = [list(range(0, 14)), list(range(14, 31)), list(range(31, 36))]
        names = ["struct(14)", "dyn_r35(17)", "pca5(5)"]
    elif mode == "28d":
        X = np.concatenate([dyn_v2, r1_3, r3_5], axis=1)
        blocks = [list(range(0, 12)), list(range(12, 28))]
        names = ["dyn_v2(12)", "r13_r35(16)"]
    elif mode == "42d":
        X = np.concatenate([struct, dyn_v2, pca16], axis=1)
        blocks = [list(range(0, 14)), list(range(14, 26)), list(range(26, 42))]
        names = ["struct(14)", "dyn_v2(12)", "pca16(16)"]
    else:
        raise ValueError(f"Unsupported canonical mode: {mode}")
    return X.astype(np.float32), blocks, names


def extract_seed_id(seed):
    if seed is None or not str(seed).strip():
        raise ValueError("missing canonical seed_id")
    return str(seed)


def read_rows(path):
    import json
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            if line.strip():
                row = json.loads(line)
                sid = str(row.get("id", f"row_{i}"))
                seed = row.get("seed_id")
                if seed is None or seed == "":
                    seed = (row.get("provenance") or {}).get("seed_id")
                yield sid, extract_seed_id(seed), row


def load_v3_cache(cache_path: Path):
    import os
    # Only use trusted v3 caches (object arrays).
    with np.load(cache_path, allow_pickle=True) as npz:
        data = {k: npz[k] for k in npz.files}
    seen = set()
    for prefix, choices, env, default in [
        ("tr", ("fit","train","tr"), "TRAIN_JSONL","val.jsonl"),
        ("cal", ("cal",), "TRAIN_JSONL","val.jsonl"),
        ("te", ("test","te"), "TEST_JSONL","test_ood_600.jsonl")]:
        src = next((k for k in choices if k+"_base_v2" in data), None)
        if not src:
            raise KeyError(f"missing split {choices}")
        for k,v in list(data.items()):
            if k.startswith(src+"_"):
                data[prefix+k[len(src):]] = v
        ids = data[prefix+"_sample_ids"].astype(str)
        key = prefix+"_seed_ids"
        path = Path(os.environ.get(env, "third_party/Contextpollute/data/"+default))
        if path.exists():
            mapping = {}
            for sid,seed,row in read_rows(path):
                if sid in mapping:
                    raise ValueError(f"duplicate sample id: {sid}")
                mapping[sid] = seed
            actual = np.asarray([mapping[s] for s in ids])
            if key in data and not np.array_equal(actual, data[key].astype(str)):
                raise ValueError("cache / JSONL seed mismatch")
            data[key] = actual
        if key not in data:
            raise ValueError(f"provide {env} or {src}_seed_ids")
        seeds = [extract_seed_id(v) for v in data[key]]
        if len(ids)!=len(seeds) or len(ids)!=len(data[prefix+"_base_v2"]):
            raise ValueError("misaligned cache")
        if len(set(zip(ids,seeds))) != len(set(ids)):
            raise ValueError("sample maps to multiple seeds")
        if seen.intersection(seeds):
            raise ValueError(f"seed overlap in {prefix}")
        seen.update(seeds)
        if prefix != "te" and set(data[prefix+"_views"].astype(str)) != {"clean"}:
            raise ValueError("non-clean reference data")
    return data


# ---------------------------------------------------------------------------
# Module D: Strict seed_id-Grouped Conformal Calibration
# ---------------------------------------------------------------------------
def split_by_seed_id(
    sample_ids: Sequence[str],
    *,
    frac_a: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic disjoint boolean masks grouped strictly by seed_id."""
    seeds = [extract_seed_id(s) for s in sample_ids]
    uniq = sorted(set(seeds))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_a = max(1, min(len(uniq) - 1, int(round(len(uniq) * frac_a)))) if len(uniq) > 1 else len(uniq)
    set_a = {uniq[i] for i in perm[:n_a]}
    mask_a = np.array([sd in set_a for sd in seeds], dtype=bool)
    return mask_a, ~mask_a


def trajectory_max_by_seed(
    scores: np.ndarray,
    sample_ids: Sequence[str],
    views: Sequence[str],
    *,
    view_filter: Optional[str] = None,
) -> Dict[str, float]:
    """Group-level max score per unique seed_id (independent calibration units)."""
    out: Dict[str, float] = {}
    for sc, sid, vw in zip(scores, sample_ids, views):
        if view_filter is not None and str(vw) != view_filter:
            continue
        k = extract_seed_id(str(sid))
        v = float(sc)
        if k not in out or v > out[k]:
            out[k] = v
    return out


def conformal_threshold_from_clean_units(
    clean_unit_scores: Sequence[float],
    alpha: float,
) -> Dict[str, Any]:
    """Split-conformal deployment threshold guaranteeing marginal trigger <= alpha under exchangeability.

    p(x) = (1 + #{j : S_j >= S(x)}) / (n + 1). Trigger iff p(x) <= alpha.
    """
    arr = np.sort(np.asarray(clean_unit_scores, dtype=np.float64))
    n = int(len(arr))
    min_p = 1.0 / (n + 1.0)
    feasible = bool(alpha >= min_p)
    if n == 0 or not feasible:
        return {
            "alpha": float(alpha),
            "n_units": n,
            "min_attainable_p": float(min_p),
            "feasible": False,
            "threshold": None,
        }
    # Largest k such that (1 + k) / (n + 1) <= alpha => k = floor(alpha*(n+1)) - 1
    # Trigger iff #{S_j >= S(x)} <= k => S(x) > arr[n - 1 - k] (or >= if ties)
    k = int(math.floor(alpha * (n + 1.0))) - 1
    k = max(0, min(n - 1, k))
    thr = float(arr[n - 1 - k])
    return {
        "alpha": float(alpha),
        "n_units": n,
        "min_attainable_p": float(min_p),
        "feasible": True,
        "threshold": thr,
    }


def evaluate_conformal_deployment(
    cal_clean_scores: np.ndarray,
    cal_sample_ids: Sequence[str],
    cal_views: Sequence[str],
    test_scores: np.ndarray,
    test_sample_ids: Sequence[str],
    test_views: Sequence[str],
    alphas: Sequence[float] = (0.01, 0.05, 0.10),
) -> Dict[str, Dict[str, Any]]:
    """Lock threshold on independent clean calibration units and evaluate test trigger rates."""
    cal_units = list(trajectory_max_by_seed(cal_clean_scores, cal_sample_ids, cal_views).values())
    te_clean = trajectory_max_by_seed(test_scores, test_sample_ids, test_views, view_filter="clean")
    te_pol = trajectory_max_by_seed(test_scores, test_sample_ids, test_views, view_filter="polluted")

    cal_arr = np.sort(np.asarray(cal_units, dtype=np.float64))
    n_cal = len(cal_arr)
    out: Dict[str, Dict[str, Any]] = {}
    for a in alphas:
        info = conformal_threshold_from_clean_units(cal_arr, a)
        if not info["feasible"]:
            out[f"alpha_{int(round(a * 100)):02d}"] = {
                **info,
                "clean_trigger_rate": None,
                "polluted_trigger_rate": None,
            }
            continue
        # Exact p-value check: p(x) = (1 + #{S_j >= x}) / (n_cal + 1) <= alpha
        def _trig_rate(vals: Sequence[float]) -> float:
            if not vals:
                return 0.0
            v = np.asarray(vals, dtype=np.float64)
            idx = np.searchsorted(cal_arr, v, side="left")
            pvals = (1.0 + (n_cal - idx)) / (n_cal + 1.0)
            return float(np.mean(pvals <= a))

        out[f"alpha_{int(round(a * 100)):02d}"] = {
            **info,
            "clean_trigger_rate": _trig_rate(list(te_clean.values())),
            "polluted_trigger_rate": _trig_rate(list(te_pol.values())),
        }
    return out


# ---------------------------------------------------------------------------
# Standard Detection & Localization Metrics (with TPR@1%, 5%, 10% FPR)
# ---------------------------------------------------------------------------
def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for u_idx in np.where(cnts > 1)[0]:
            mask = inv == u_idx
            ranks[mask] = ranks[mask].mean()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((ranks[y == 1].sum() - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s)
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s)-1]
    tp = np.cumsum(y[order] == 1)[ends]
    return float(np.sum(np.diff(np.r_[0,tp]) * tp/(ends+1)) / n_pos)


def evaluate_detector_full(
    scores: np.ndarray,
    labels: np.ndarray,
    sample_ids: Sequence[str],
    views: Sequence[str],
    pollution_types: Sequence[str],
    *,
    ptype_filter: Optional[str] = None,
) -> Dict[str, Any]:
    n = len(scores)
    mask = np.ones(n, dtype=bool)
    if ptype_filter is not None:
        mask = np.array(
            [(str(v) == "clean") or (str(pt) == ptype_filter) for v, pt in zip(views, pollution_types)],
            dtype=bool,
        )
    sc, lb = scores[mask], labels[mask]
    sids = [str(sample_ids[i]) for i in range(n) if mask[i]]
    vws = [str(views[i]) for i in range(n) if mask[i]]

    traj_max: Dict[Tuple[str, str], float] = {}
    traj_events: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for s_val, y_val, sid, vw in zip(sc, lb, sids, vws):
        key = (sid, vw)
        if key not in traj_max or s_val > traj_max[key]:
            traj_max[key] = float(s_val)
        if vw == "polluted":
            traj_events[sid].append((float(s_val), int(y_val)))

    t_y, t_s, clean_max, poll_max = [], [], [], []
    for (_, vw), mx in traj_max.items():
        if vw == "polluted":
            t_y.append(1)
            t_s.append(mx)
            poll_max.append(mx)
        else:
            t_y.append(0)
            t_s.append(mx)
            clean_max.append(mx)

    def _tpr_at(fpr: float) -> float:
        if not clean_max or not poll_max:
            return 0.0
        q = float(np.quantile(clean_max, 1.0 - fpr))
        return float(np.mean([1.0 if x > q else 0.0 for x in poll_max]))

    per_sid_hit1: Dict[str, int] = {}
    h1, h3 = [], []
    for sid, evs in traj_events.items():
        if not any(y == 1 for _, y in evs):
            continue
        evs_s = sorted(evs, key=lambda x: x[0], reverse=True)
        hit = 1 if evs_s[0][1] == 1 else 0
        per_sid_hit1[sid] = hit
        h1.append(float(hit))
        h3.append(1.0 if any(y == 1 for _, y in evs_s[:3]) else 0.0)

    return {
        "event_auroc": _auroc(lb, sc),
        "event_auprc": _auprc(lb, sc),
        "traj_auroc": _auroc(np.array(t_y), np.array(t_s)),
        "tpr_at_01fpr": _tpr_at(0.01),
        "tpr_at_05fpr": _tpr_at(0.05),
        "tpr_at_10fpr": _tpr_at(0.10),
        "hit1": float(np.mean(h1)) if h1 else 0.0,
        "hit3": float(np.mean(h3)) if h3 else 0.0,
        "n_polluted_trajs": len(h1),
        "per_sid_hit1": per_sid_hit1,
    }


# ---------------------------------------------------------------------------
# Module H & E4: Clustered Paired Bootstrap (10,000), Holm, Clopper-Pearson
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    seed_ids: Sequence[str],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Clustered paired bootstrap for (vals_a - vals_b) grouped by seed_id."""
    groups: Dict[str, List[float]] = defaultdict(list)
    for a, b, sid in zip(vals_a, vals_b, seed_ids):
        groups[extract_seed_id(str(sid))].append(float(a) - float(b))
    if len(vals_a)!=len(vals_b) or len(vals_a)!=len(seed_ids) or not groups:
        raise ValueError("empty or unpaired bootstrap")
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    unit_means = sums / counts
    n_u = len(unit_means)
    if n_u == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0, "n_units": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_resamples, n_u))
    boot = sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    mean_d = float(sums.sum()/counts.sum())
    p_two = (1+np.sum(np.abs(boot-mean_d)>=abs(mean_d)))/(n_resamples+1)
    return {
        "mean_diff": mean_d,
        "ci_low": lo,
        "ci_high": hi,
        "p_two_sided": min(1.0, p_two),
        "n_units": n_u,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_i in enumerate(order):
        val = float(p_values[orig_i]) * (m - rank)
        running_max = max(running_max, val)
        adj[orig_i] = min(1.0, running_max)
    return adj.tolist()


def clopper_pearson_upper(k_harm: int, n_total: int, alpha: float = 0.05) -> float:
    """One-sided (1-alpha) Clopper-Pearson upper bound on binomial harm rate (exact for k=0)."""
    if n_total <= 0:
        return 1.0
    if k_harm == 0:
        return float(1.0 - (alpha ** (1.0 / n_total)))
    if k_harm >= n_total:
        return 1.0
    # Beta quantile via simple bisection on regularized incomplete beta / binomial tail
    # P(Bin(n, p) <= k) = alpha
    lo, hi = k_harm / n_total, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        # Sum_{j=0..k} C(n, j) p^j (1-p)^(n-j) in log-space for stability
        cdf = 0.0
        for j in range(k_harm + 1):
            log_pmf = (
                math.lgamma(n_total + 1) - math.lgamma(j + 1) - math.lgamma(n_total - j + 1)
                + j * math.log(max(mid, 1e-15)) + (n_total - j) * math.log(max(1.0 - mid, 1e-15))
            )
            cdf += math.exp(log_pmf)
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


def compute_e4_pollution_ratio_curve(
    pol_method: Sequence[int],
    pol_vanilla: Sequence[int],
    cln_method: Sequence[int],
    cln_vanilla: Sequence[int],
    seed_ids: Sequence[str],
    pis: Sequence[float] = (0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.80, 1.00),
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    """E4: Delta U(pi) = pi * dA_pol + (1 - pi) * dA_cln with paired clustered bootstrap CI."""
    d_pol = np.asarray(pol_method, dtype=np.float64) - np.asarray(pol_vanilla, dtype=np.float64)
    d_cln = np.asarray(cln_method, dtype=np.float64) - np.asarray(cln_vanilla, dtype=np.float64)
    da_pol = float(d_pol.mean())
    da_cln = float(d_cln.mean())
    breakeven = None
    if da_pol > 0 and da_cln < 0:
        breakeven = float((-da_cln) / (da_pol - da_cln))

    curve = []
    for pi in pis:
        comb_a = pi * np.asarray(pol_method, dtype=np.float64) + (1.0 - pi) * np.asarray(cln_method, dtype=np.float64)
        comb_b = pi * np.asarray(pol_vanilla, dtype=np.float64) + (1.0 - pi) * np.asarray(cln_vanilla, dtype=np.float64)
        ci = paired_bootstrap_ci(comb_a, comb_b, seed_ids, n_resamples=n_resamples)
        curve.append({"pi": float(pi), **ci})
    return {
        "dA_polluted": da_pol,
        "dA_clean": da_cln,
        "breakeven_pi": breakeven,
        "curve": curve,
    }


def build_audit_manifest(
    *,
    exp_name: str,
    cache_path: Optional[Path] = None,
    seeds: Sequence[int] = (42,),
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    import torch

    manifest: Dict[str, Any] = {
        "exp_name": exp_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": list(seeds),
    }
    if cache_path is not None and cache_path.exists():
        manifest["cache_path"] = str(cache_path)
        manifest["cache_sha256"] = sha256_file(cache_path)
    if extra:
        manifest.update(extra)
    return manifest

