"""Streaming decision logic (main paper Section 4, Algorithm 1).

* sliding windows: W = 3 s analysis window, H = 1 s hop;
* temperature-scaled probability p_t = sigmoid(z_t / T*);
* exponential smoothing p_bar_t = lambda * p_t + (1 - lambda) * p_bar_{t-1};
* alert when p_bar_t >= 0.80 for k = 3 consecutive windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List

import numpy as np


def num_windows(duration_s: float, window_s: float = 3.0, hop_s: float = 1.0) -> int:
    """N_w = floor((T - W) / H) + 1 decision windows for a call of duration T."""
    if duration_s < window_s:
        return 0
    return int(np.floor((duration_s - window_s) / hop_s + 1e-9)) + 1


def window_bounds(duration_s: float, window_s: float = 3.0, hop_s: float = 1.0):
    """(start, end) times in seconds of every decision window."""
    return [(k * hop_s, k * hop_s + window_s) for k in range(num_windows(duration_s, window_s, hop_s))]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def fit_temperature(logits, labels, t_min=0.05, t_max=20.0, iters=200):
    """Temperature T* minimising validation negative log-likelihood (golden-section search on log T)."""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=float)

    def nll(log_t):
        p = np.clip(sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    a, b = np.log(t_min), np.log(t_max)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(iters):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


@dataclass
class StreamingDetector:
    """Online alert rule applied to the per-window logits of one participant."""
    temperature: float = 1.0
    smoothing: float = 0.6
    threshold: float = 0.80
    consecutive: int = 3
    initial: float = 0.5
    p_bar: float = field(init=False)
    run: int = field(init=False, default=0)
    history: List[dict] = field(init=False, default_factory=list)

    def __post_init__(self):
        self.p_bar = self.initial

    def update(self, logit: float) -> dict:
        p = float(sigmoid(logit / self.temperature))
        self.p_bar = self.smoothing * p + (1 - self.smoothing) * self.p_bar
        self.run = self.run + 1 if self.p_bar >= self.threshold else 0
        out = {"step": len(self.history), "p": p, "p_bar": self.p_bar, "alert": self.run >= self.consecutive}
        self.history.append(out)
        return out

    def run_call(self, logits: Iterable[float]):
        return [self.update(z) for z in logits]


def time_to_first_alert(alerts: Iterable[bool], window_s: float = 3.0, hop_s: float = 1.0):
    """Call time (s) at which the first alert is issued, or None if no alert."""
    for k, a in enumerate(alerts):
        if a:
            return window_s + k * hop_s
    return None
