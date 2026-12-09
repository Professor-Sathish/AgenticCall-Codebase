"""Latency, real-time factor and throughput (main paper Section 3, Eq. 2).

    RTF = T_process / T_stream,   Throughput_streams = floor(1 / RTF)

Latency percentiles are taken over decision windows after warm-up.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np


def rtf(process_ms: float, stream_s: float) -> float:
    return (process_ms / 1000.0) / stream_s


def throughput_streams(rtf_value: float) -> int:
    """Theoretical concurrent streams on one device, ignoring scheduling and I/O overhead."""
    return int(math.floor(1.0 / rtf_value + 1e-9))


def is_real_time(rtf_value: float) -> bool:
    return rtf_value < 1.0


def measure_latency(fn: Callable[[], object], n_runs=200, warmup=20, sync: Callable[[], None] | None = None):
    """Time fn() and return p50/p95/p99 latency in milliseconds.

    Pass sync=torch.cuda.synchronize when timing GPU work.
    """
    for _ in range(warmup):
        fn()
        if sync:
            sync()
    times = np.empty(n_runs)
    for i in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "mean_ms": float(times.mean())}


def critical_path_latency(stage_ms: dict, paths: list[list[str]]) -> float:
    """Nominal compute latency: the longest of several parallel stage chains."""
    return max(sum(stage_ms[s] for s in p) for p in paths)
