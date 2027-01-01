"""FlatChain Main: dynamic evidence retrieval on cached turn features."""
import numpy as np


def _z(x):
    return (x - x.mean()) / max(x.std(), 1e-8)


def locate(graph, Z_turn):
    """Return chronological zero-based turn indices using the frozen Main policy.

    graph contains the lower-triangular M3_lag and D_re arrays produced by
    compute_ultrametric_features. No session IDs or labels are used.
    """
    z = np.asarray(Z_turn, dtype=float)
    if z.ndim != 3 or not z.shape[1] or z.shape[2] < 11:
        raise ValueError("expected [turns, depths, >=11 features]")
    x = z.mean(axis=1)
    n = len(x)
    if n <= 1:
        return list(range(n))
    q = (_z(x[:, 0]) + _z(x[:, 2])) / 2
    write = (_z(x[:, 6]) + _z(x[:, 10])) / 2
    lag = np.asarray(graph["M3_lag"])
    delta = np.asarray(graph["D_re"])
    if lag.shape != (n, n) or delta.shape != (n, n):
        raise ValueError("graph and turn count disagree")
    if not all(np.isfinite(v).all() for v in (lag, delta, q, write)):
        raise ValueError("non-finite input")

    # Discount nodes with strong connections to many other turns.
    lag = lag + lag.T
    allowed = (delta + delta.T) > 0
    top = np.sort(np.where(allowed, lag, -np.inf), axis=1)[:, ::-1][:, :10]
    center = np.where(np.isfinite(top), top, 0.0).mean(axis=1)
    links = lag - (center[:, None] + center[None, :])

    chain = [int(q.argmax())]
    gains = []
    while len(chain) < min(12, n):
        valid = allowed[:, chain].all(axis=1)
        valid[chain] = False
        if not valid.any():
            break
        edges = links[:, chain]
        score = q + 0.5 * (edges.max(axis=1) + edges.mean(axis=1))
        i = int(np.argmax(np.where(valid, score, -np.inf)))
        # Write features influence prefix length only, never the ranking.
        gain = score[i] + 2 * center.mean() + write[i] - 1.625 * np.sqrt(len(chain))
        gains.append(gain)
        chain.append(i)

    # Always keep the seed. A single negative gain need not end the chain.
    k = 1 + int(np.argmax(np.r_[0, np.cumsum(gains)]))
    return sorted(chain[:k])
