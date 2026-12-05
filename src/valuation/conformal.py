"""Conformalized quantile regression (Romano et al. 2019), Mondrian by liquidity bucket,
plus adaptive conformal inference (Gibbs & Candes 2021) for drift. Written by hand on purpose.

Guarantee: if calibration and test bonds of a bucket are exchangeable, the interval covers the
true spread with probability >= 1 - alpha in that bucket, whatever the model's quality.
"""
import numpy as np


def nonconformity(q_lo, q_hi, y):
    """How far y falls outside [q_lo, q_hi]; negative when it is inside."""
    return np.maximum(q_lo - y, y - q_hi)


def fit_calibrator(buckets, q_lo, q_hi, y) -> dict[str, np.ndarray]:
    """Sorted nonconformity scores of the calibration set, one array per liquidity bucket."""
    scores = nonconformity(q_lo, q_hi, y)
    return {b: np.sort(scores[buckets == b]) for b in np.unique(buckets)}


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """The k-th smallest score with k = ceil((n + 1)(1 - alpha)).

    The +1 counts the test point itself; that is what makes coverage hold in finite samples.
    The 1e-9 stops float error turning an exact integer like 19.000000000000004 into 20.
    k > n means the exact answer is +inf; we cap at the largest score to keep outputs finite.
    Only adaptive updating can push alpha that low (alpha < 1/(n+1)); fixed 0.10 / 0.05 never do.
    """
    n = len(sorted_scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-9))
    return float(sorted_scores[min(max(k, 1), n) - 1])


def bucket_margin(calibrator, buckets, alpha):
    """Per-bond conformal margin Q, looked up by the bond's liquidity bucket.
    `alpha` is one level for every bucket, or a {bucket: level} dict from adaptive updating."""
    levels = alpha if isinstance(alpha, dict) else dict.fromkeys(calibrator, alpha)
    margin = {b: conformal_quantile(s, levels[b]) for b, s in calibrator.items()}
    missing = set(np.unique(buckets)) - set(margin)
    if missing:
        raise ValueError(f"no calibration data for liquidity buckets {sorted(missing)}")
    return np.array([margin[b] for b in buckets])


def interval(q, margin):
    """[q_lo - Q, q_hi + Q], widened if needed to contain the point q_mid.

    Q can be negative when the base quantiles over-cover; widening to the point only
    enlarges the interval, so it cannot reduce coverage.
    """
    lo, mid, hi = q[:, 0] - margin, q[:, 1], q[:, 2] + margin
    return np.minimum(lo, mid), np.maximum(hi, mid)


def adaptive_alpha(q, buckets, y, calibrator, alpha, target_miss, gamma):
    """Adaptive conformal inference: walk through feedback points in time order; after each, move
    that bucket's working alpha by alpha_t+1 = alpha_t + gamma * (target - miss_t). A miss lowers
    alpha_t (wider intervals), a hit raises it, so the long-run miss rate is pushed to the target
    even under drift: |miss rate - target| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T).

    Feedback here is noisy trade prints, which miss even a calibrated interval more often than
    alpha, so `target_miss` ({bucket: rate}) is the miss rate the same prints show in calm markets.
    Returns the final {bucket: alpha_t}, used to value today's bonds.
    """
    alpha_t = dict.fromkeys(calibrator, alpha)
    for i, b in enumerate(buckets):
        lo, hi = interval(q[i:i + 1], np.array([conformal_quantile(calibrator[b], alpha_t[b])]))
        missed = not (lo[0] <= y[i] <= hi[0])
        alpha_t[b] += gamma * (target_miss[b] - missed)
    return alpha_t
