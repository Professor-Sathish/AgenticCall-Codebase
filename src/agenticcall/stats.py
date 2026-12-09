"""Paired statistical comparison (main paper Section 6, Supplementary S3).

* class-stratified paired bootstrap (default 5,000 replicates) for 95% CIs of
  the difference M(ours) - M(baseline) on the same test calls;
* paired permutation test (default 10,000 permutations) that swaps the two
  systems' scores per call;
* Holm-Bonferroni correction across comparisons.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def _stratified_indices(y, rng):
    idx = []
    for c in (0, 1):
        members = np.flatnonzero(y == c)
        idx.append(rng.choice(members, size=len(members), replace=True))
    return np.concatenate(idx)


def paired_bootstrap(metric: Callable, y_true, scores_ours, scores_base, n_boot=5000, alpha=0.05, seed=0):
    """Return (observed difference, ci_low, ci_high, bootstrap differences)."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_ours, dtype=float)
    b = np.asarray(scores_base, dtype=float)
    rng = np.random.default_rng(seed)
    observed = metric(y, a) - metric(y, b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        k = _stratified_indices(y, rng)
        diffs[i] = metric(y[k], a[k]) - metric(y[k], b[k])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(observed), float(lo), float(hi), diffs


def paired_permutation_test(metric: Callable, y_true, scores_ours, scores_base, n_perm=10000, seed=0):
    """Two-sided p-value for H0: both systems are exchangeable per call."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_ours, dtype=float)
    b = np.asarray(scores_base, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(metric(y, a) - metric(y, b))
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < 0.5
        pa = np.where(swap, b, a)
        pb = np.where(swap, a, b)
        if abs(metric(y, pa) - metric(y, pb)) >= observed - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def holm_bonferroni(p_values: Sequence[float], alpha=0.05):
    """Holm step-down adjusted p-values and rejection decisions."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted, adjusted <= alpha


def seed_summary(values: Sequence[float]):
    """Mean and sample standard deviation over training seeds."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
