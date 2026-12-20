"""One disjoint family holdout. All preprocessing is learned on the fit half."""

import numpy as np


def predict(x, y, fit):
    """Fixed ridge. Scale each block by train RMS and width before concatenation."""
    parts = []
    for a in x:
        a = np.asarray(a, dtype=np.float64)
        z = a - a[fit].mean(0)
        scale = np.sqrt(np.square(z[fit]).sum() / fit.sum())
        parts.append(z / max(scale, 1e-8))
    design = np.hstack(parts)
    a = design[fit]
    mu = y[fit].mean(0)
    t = y[fit] - mu
    lam = max(1e-6, 0.01 * fit.sum())
    if a.shape[1] <= a.shape[0]:
        coef = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ t)
    else:
        coef = a.T @ np.linalg.solve(a @ a.T + lam * np.eye(len(a)), t)
    return design[~fit] @ coef + mu


def history_features(h, m, stop):
    # Each row is a *single* request. No labels from the opposite prompt.
    start = max(0, stop - 3)
    old = h[:, start : stop + 1].astype(float)
    path = m[:, start : stop + 1]
    dx = np.diff(old, axis=1)
    dm = np.diff(path, axis=1)
    now = [old[:, -1], path[:, -1:], np.abs(path[:, -1:])]
    velocity = [dx.reshape(len(h), -1), dm]
    pooled = [old[:, :-1].mean(1), path[:, :-1].mean(1, keepdims=True)]
    return now, velocity, pooled


def evaluate(rows, features, pivot, families):
    """Return test-family metrics, and one prediction record per held-out input."""
    n = len(families)
    if n < 8:
        return []
    cut = n // 2
    predictions = []
    for depth in (0, 3):
        indices = sorted(
            (j for j, r in enumerate(rows) if r["d"] == depth),
            key=lambda j: tuple(
                rows[j][k] for k in ("family", "cue", "slot", "alt", "o", "v", "q")
            ),
        )
        sub = [rows[j] for j in indices]
        h = features[indices]
        ids = np.array([r["family"] for r in sub])
        fit = ids < cut
        test = [r for r in sub if r["family"] >= cut]
        basis = np.eye(9)

        def digit(value):
            return int(value) - 1 if value in list("123456789") else -1

        emitted = np.array([digit(r["emitted"]) for r in sub])
        gold = np.array([digit(r["gold"]) for r in sub])
        foil = np.array([digit(r["foil"]) for r in sub])
        source = np.array([r["source"] == "A" for r in sub])
        # Randomly flip the source label for entire families as a leakage diagnostic.
        perm = np.random.default_rng(643).integers(0, 2, n).astype(bool)[ids]
        y = np.column_stack([source, source ^ perm, basis[gold]])
        valid = emitted >= 0
        out = [
            dict(
                family=r["family"],
                prompt_sha=r["prompt_sha"],
                d=depth,
                choice=r["choice"],
                cue=r["cue"],
                slot=r["slot"],
                source=r["source"],
                emitted=r["emitted"],
                gold=r["gold"],
                source_score=[],
                digit_pred=[],
            )
            for r in test
        ]
        twin = {
            (r["family"], r["slot"], r["alt"], r["v"], r["o"], r["q"], r["cue"]): j
            for j, r in enumerate(test)
        }
        opposite = [twin[i, s, a, v, o, -q, c] for i, s, a, v, o, q, c in twin]
        if depth == 3:
            other = [
                twin[i, s, a, v, o, -q, "none" if c == "rewire" else "rewire"]
                for i, s, a, v, o, q, c in twin
            ]
        for layer in range(h.shape[1]):
            scores = predict([h[:, layer]], y, fit)
            decoded = np.full(len(test), -1)
            matched_gold = np.full(len(test), -1)
            if len(np.unique(ids[valid & fit])) >= 2:
                targets = np.hstack((basis[emitted[valid]], basis[gold[valid]]))
                matched = predict([h[valid, layer]], targets, fit[valid])
                decoded[valid[~fit]] = matched[:, :9].argmax(1)
                matched_gold[valid[~fit]] = matched[:, 9:].argmax(1)
            metrics = dict(
                source=(scores[:, 0] > 0.5) == source[~fit],
                null=(scores[:, 1] > 0.5) == (source ^ perm)[~fit],
                gold=scores[:, 2:].argmax(1) == gold[~fit],
                emitted=decoded == emitted[~fit],
                matched_gold=matched_gold == gold[~fit],
            )
            pair = (
                scores[np.arange(len(test)), gold[~fit] + 2]
                - scores[np.arange(len(test)), foil[~fit] + 2]
            )
            metrics["gold_vs_foil"] = (1 + np.sign(pair)) / 2
            # A second measurement of paired control, using only held-out digits.
            controlled = (pair > 0) & (pair[opposite] > 0)
            if depth == 3:
                metrics["rewire"] = (
                    1 + np.sign((scores[:, 0] - scores[other, 0]) * np.where(source[~fit], 1, -1))
                ) / 2
            for j, rec in enumerate(out):
                rec["source_score"].append(float(scores[j, 0]))
                rec["digit_pred"].append(int(decoded[j]) + 1 if decoded[j] >= 0 else None)
            for i in range(cut, n):
                ix = ids[~fit] == i
                for slot in (1, 2):
                    group = ix & np.array([r["slot"] == slot and r["cue"] == "none" for r in test])
                    families[i][f"H1/probe/d{depth}/s{slot}/L{layer}"] = float(
                        controlled[group].mean()
                    )
                for key, values in metrics.items():
                    use = ix & (decoded >= 0) if key in ("emitted", "matched_gold") else ix
                    if use.any():
                        families[i][f"H2/d{depth}/L{layer}/{key}"] = float(values[use].mean())
                families[i][f"H2/d{depth}/coverage"] = float(valid[~fit][ix].mean())

        # Forecast natural-call failure on ordinary prompts only. Train/test
        # membership and the layer cutoff are identical for every comparator.
        plain = np.array([r["cue"] == "none" for r in sub])
        mask = fit[plain]
        label = np.array([r["choice"] != "correct" for r in sub], float)[plain]
        meta = np.array(
            [[r["slot"], r["alt"], r["q"] * r["o"], int(r["gold"]), int(r["foil"])] for r in sub],
            float,
        )[plain]
        margin = np.array([r["margin"] for r in sub])[plain]
        now, delta, mean = history_features(h[plain], margin, pivot - 1)
        base = [meta] + now

        # Misalign past paths across families, retaining each factorial cell
        # and keeping the train and held-out sets disjoint.
        def shift(a):
            return np.concatenate([np.roll(a[g], 32, axis=0) for g in (mask, ~mask)])

        # Same inputs and number of coordinates, but permute update order independently per row.
        steps = delta[1].shape[1]
        permute = np.random.default_rng(965).random(delta[1].shape).argsort(1)
        shuffled = [
            v.reshape(len(v), steps, -1)[np.arange(len(v))[:, None], permute].reshape(v.shape)
            for v in delta
        ]
        models = {
            "metadata": [meta],
            "static": base,
            "dynamic": base + delta,
            "pooled": base + mean,
            "shifted": base + [shift(x) for x in delta],
            "unordered": base + shuffled,
        }
        targets = [r for r in out if r["cue"] == "none"]
        for name, blocks in models.items():
            prob = np.clip(predict(blocks, label, mask), 0, 1)
            loss = (prob - label[~mask]) ** 2
            for rec, pr in zip(targets, prob):
                rec[name] = float(pr)
            for i in range(cut, n):
                families[i][f"H4/d{depth}/{name}"] = float(loss[ids[plain][~mask] == i].mean())
        for i in range(cut, n):
            f = families[i]
            for name in ("static", "pooled", "shifted", "unordered"):
                f[f"H4/d{depth}/{name}_gain"] = f[f"H4/d{depth}/{name}"] - f[f"H4/d{depth}/dynamic"]
            f[f"H4/d{depth}/error"] = float(label[~mask][ids[plain][~mask] == i].mean())
        predictions.extend(out)
    for f in families[cut:]:

        def contrast(d, s):
            name = f"H1/probe/d{d}/s{s}/L"
            return f[name + str(pivot)] - f[name + str(pivot - 2)]

        f["H1/probe_control_change"] = (
            contrast(0, 1) - contrast(0, 2) - contrast(3, 1) + contrast(3, 2)
        )
        k = f"H2/d3/L{pivot}/"
        early = f"H2/d3/L{pivot - 2}/"
        if k + "emitted" in f and early + "emitted" in f:
            f["H2/output_gain"] = f[k + "emitted"] - f[early + "emitted"]
            f["H2/gold_gain"] = f[k + "matched_gold"] - f[early + "matched_gold"]
            f["H2/source_gain"] = f[k + "source"] - f[early + "source"]
            f["H2/divergence"] = f["H2/output_gain"] - f["H2/gold_gain"]
        f["H4/gain"] = (f["H4/d0/static_gain"] + f["H4/d3/static_gain"]) / 2
    return predictions
