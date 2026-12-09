"""Compute the paper's metrics and paired tests from per-call predictions.

Input: a CSV with columns  call_id,label,<system_1>,<system_2>,...
where label is 1 for an AI agent and 0 for a human, and each system column
holds that system's calibrated call-level score. An optional validation file
with the same columns fixes each system's threshold for TPR at 1% FPR.

    python scripts/evaluate_predictions.py --test test_scores.csv \
        --val val_scores.csv --ours AgenticCall --baseline "AVT late fusion"
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from agenticcall import metrics, stats  # noqa: E402


def load(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows])
    systems = [c for c in rows[0] if c not in ("call_id", "label")]
    return y, {s: np.array([float(r[s]) for r in rows]) for s in systems}


def compare(name, fn_ours, fn_base, y, a, b, n_boot, n_perm, seed=0):
    """Paired class-stratified bootstrap CI and permutation p-value for fn_ours(a) - fn_base(b)."""
    rng = np.random.default_rng(seed)
    obs = fn_ours(y, a) - fn_base(y, b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        k = stats._stratified_indices(y, rng)
        diffs[i] = fn_ours(y[k], a[k]) - fn_base(y[k], b[k])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < 0.5
        pa, pb = np.where(swap, b, a), np.where(swap, a, b)
        if abs(fn_ours(y, pa) - fn_base(y, pb)) >= abs(obs) - 1e-12:
            count += 1
    return name, obs, lo, hi, (count + 1) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--val")
    ap.add_argument("--ours")
    ap.add_argument("--baseline")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()

    y, sc = load(a.test)
    thr = {}
    if a.val:
        yv, sv = load(a.val)
        thr = {s: metrics.threshold_at_fpr(yv, sv[s], 0.01) for s in sv}

    print("system,eer_pct,roc_auc,f1,tpr_at_1fpr_pct,fpr_at_90tpr_pct")
    for s, v in sc.items():
        m = metrics.summarize(y, v, thr.get(s))
        tpr = f"{100 * m['tpr_at_1fpr']:.1f}" if "tpr_at_1fpr" in m else ""
        print(f"{s},{100 * m['eer']:.2f},{m['roc_auc']:.3f},{m['f1']:.3f},{tpr},{100 * m['fpr_at_90tpr']:.1f}")

    if not (a.ours and a.baseline):
        return
    eer = lambda yy, ss: 100 * metrics.eer(yy, ss)[0]  # noqa: E731
    rows = [compare("eer_pct", eer, eer, y, sc[a.ours], sc[a.baseline], a.n_boot, a.n_perm),
            compare("roc_auc", metrics.roc_auc, metrics.roc_auc, y, sc[a.ours], sc[a.baseline], a.n_boot, a.n_perm)]
    if a.ours in thr and a.baseline in thr:
        to, tb = thr[a.ours], thr[a.baseline]
        rows.append(compare("tpr_at_1fpr_pct",
                            lambda yy, ss: 100 * metrics.tpr_at_threshold(yy, ss, to),
                            lambda yy, ss: 100 * metrics.tpr_at_threshold(yy, ss, tb),
                            y, sc[a.ours], sc[a.baseline], a.n_boot, a.n_perm))
    adjusted, _ = stats.holm_bonferroni([r[4] for r in rows])
    print(f"\n{a.ours} vs {a.baseline}")
    print("metric,difference,ci95_low,ci95_high,p_raw,p_holm")
    for (name, d, lo, hi, p), ph in zip(rows, adjusted):
        print(f"{name},{d:+.4f},{lo:+.4f},{hi:+.4f},{p:.4g},{ph:.4g}")


if __name__ == "__main__":
    main()
