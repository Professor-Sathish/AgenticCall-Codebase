"""Detection and calibration metrics (main paper Section 6, Supplementary S3).

Conventions: label 1 = AI agent (positive), 0 = human. Scores are the
calibrated probability that the participant is an AI agent.
"""
from __future__ import annotations

import numpy as np


def _check(y_true, scores):
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same length")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("labels must be 0 (human) or 1 (AI agent)")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("both classes must be present")
    return y, s


def far_frr(y_true, scores, threshold):
    """False acceptance rate (humans flagged) and false rejection rate (agents missed)."""
    y, s = _check(y_true, scores)
    far = np.mean(s[y == 0] >= threshold)
    frr = np.mean(s[y == 1] < threshold)
    return float(far), float(frr)


def roc_curve(y_true, scores):
    """Return FPR, TPR and thresholds for all distinct score values (descending)."""
    y, s = _check(y_true, scores)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (1 + distinct) - tps
    tpr = np.r_[0.0, tps / y.sum()]
    fpr = np.r_[0.0, fps / (len(y) - y.sum())]
    thr = np.r_[np.inf, s[distinct]]
    return fpr, tpr, thr


def roc_auc(y_true, scores):
    """Area under the ROC curve (equivalent to the Mann-Whitney statistic, ties count 1/2)."""
    y, s = _check(y_true, scores)
    pos, neg = s[y == 1], s[y == 0]
    ranks = _rankdata(np.r_[pos, neg])
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i: j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def eer(y_true, scores):
    """Equal error rate and its threshold (FAR = FRR), interpolated on the ROC curve."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    k = int(np.argmax(diff >= 0))
    if k == 0:
        return float(fpr[0]), float(thr[0])
    # linear interpolation between points k-1 and k
    d0, d1 = diff[k - 1], diff[k]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    rate = fpr[k - 1] + w * (fpr[k] - fpr[k - 1])
    t = thr[k] if np.isinf(thr[k - 1]) else thr[k - 1] + w * (thr[k] - thr[k - 1])
    return float(rate), float(t)


def threshold_at_fpr(y_true, scores, target_fpr=0.01):
    """Smallest threshold whose FPR does not exceed target_fpr (select on validation data)."""
    y, s = _check(y_true, scores)
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(target_fpr * len(neg)))
    # threshold just above the (k+1)-th highest human score
    if k >= len(neg):
        return float(neg[-1])
    return float(np.nextafter(neg[k], np.inf))


def tpr_at_threshold(y_true, scores, threshold):
    y, s = _check(y_true, scores)
    return float(np.mean(s[y == 1] >= threshold))


def fpr_at_tpr(y_true, scores, target_tpr=0.90):
    """FPR at the first operating point reaching the target TPR."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    k = int(np.argmax(tpr >= target_tpr))
    return float(fpr[k])


def confusion(y_true, scores, threshold):
    y, s = _check(y_true, scores)
    pred = (s >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return tp, fp, tn, fn


def precision_recall_f1(y_true, scores, threshold):
    tp, fp, tn, fn = confusion(y_true, scores, threshold)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def expected_calibration_error(y_true, probs, n_bins=10):
    """ECE with equal-width bins over the predicted-class confidence."""
    y, p = _check(y_true, probs)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def summarize(y_true, scores, threshold_1fpr=None):
    """All headline metrics. threshold_1fpr should come from validation data."""
    e, t_eer = eer(y_true, scores)
    out = {"eer": e, "roc_auc": roc_auc(y_true, scores), "fpr_at_90tpr": fpr_at_tpr(y_true, scores, 0.90)}
    out["f1"] = precision_recall_f1(y_true, scores, t_eer)[2]
    if threshold_1fpr is not None:
        out["tpr_at_1fpr"] = tpr_at_threshold(y_true, scores, threshold_1fpr)
    return out
