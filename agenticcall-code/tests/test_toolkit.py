"""Unit tests for the evaluation toolkit:  python -m pytest tests"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from agenticcall import metrics, stats, streaming, rtc, timing  # noqa: E402


# ------------------------------------------------------------- metrics ----
def test_perfect_separation():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert metrics.roc_auc(y, s) == 1.0
    assert metrics.eer(y, s)[0] == pytest.approx(0.0, abs=1e-9)


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + 0.4 * y
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert metrics.roc_auc(y, s) == pytest.approx(brute)


def test_eer_balances_far_and_frr():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(2000), np.ones(2000)].astype(int)
    s = np.r_[rng.normal(0, 1, 2000), rng.normal(2, 1, 2000)]
    e, t = metrics.eer(y, s)
    far, frr = metrics.far_frr(y, s, t)
    assert abs(far - frr) < 0.01
    assert e == pytest.approx(0.1587, abs=0.015)  # Phi(-1) for d' = 2


def test_threshold_at_fpr_respects_budget():
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    s = np.r_[rng.random(1000), rng.random(1000) + 0.5]
    t = metrics.threshold_at_fpr(y, s, 0.01)
    assert metrics.far_frr(y, s, t)[0] <= 0.01


def test_ece_zero_for_calibrated_extremes():
    assert metrics.expected_calibration_error([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) == pytest.approx(0.0)


# --------------------------------------------------------------- stats ----
def test_holm_bonferroni():
    adj, rej = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert list(rej) == [True, False, False, True]


def test_paired_bootstrap_detects_better_system():
    rng = np.random.default_rng(4)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    good = rng.normal(0, 1, 400) + 2.0 * y
    weak = rng.normal(0, 1, 400) + 0.5 * y
    d, lo, hi, _ = stats.paired_bootstrap(metrics.roc_auc, y, good, weak, n_boot=300)
    assert d > 0 and lo > 0
    p = stats.paired_permutation_test(metrics.roc_auc, y, good, weak, n_perm=300)
    assert p < 0.05


# ----------------------------------------------------------- streaming ----
@pytest.mark.parametrize("duration,expected", [(5, 3), (10, 8), (15, 13), (20, 18), (30, 28), (60, 58), (2, 0)])
def test_num_windows_matches_paper(duration, expected):
    assert streaming.num_windows(duration) == expected


def test_alert_needs_three_consecutive_windows():
    det = streaming.StreamingDetector(temperature=1.0)
    out = det.run_call([8, 8, 8, 8, 8])
    p_bar = [o["p_bar"] for o in out]
    first = next(i for i, v in enumerate(p_bar) if v >= 0.8)
    alerts = [o["alert"] for o in out]
    assert alerts.index(True) == first + 2
    assert streaming.time_to_first_alert(alerts) == 3 + alerts.index(True)


def test_alert_resets_after_low_window():
    det = streaming.StreamingDetector()
    out = det.run_call([8, 8, -8, 8, 8])
    assert not any(o["alert"] for o in out)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(5)
    z_true = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < streaming.sigmoid(z_true)).astype(int)
    t = streaming.fit_temperature(3.0 * z_true, y)
    assert t == pytest.approx(3.0, rel=0.15)


# ----------------------------------------------------------- rtc/timing ---
def test_rtc_sampling_ranges():
    rng = np.random.default_rng(6)
    for _ in range(100):
        p = rtc.sample_params(rng)
        assert 8 <= p.bitrate_kbps <= 32 and 0 <= p.packet_loss_pct <= 10
        assert -80 <= p.av_offset_ms <= 80 and p.codec in ("opus", "amr-wb", "g722")


def test_noise_snr():
    rng = np.random.default_rng(7)
    x = np.sin(np.linspace(0, 2000, 48000))
    y = rtc.add_noise(x, 10, rng)
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert snr == pytest.approx(10, abs=0.3)


def test_packet_loss_rate():
    rng = np.random.default_rng(8)
    y = rtc.packet_loss(np.ones(16000 * 60), 10, rng)
    assert np.mean(y == 0) == pytest.approx(0.10, abs=0.02)


def test_rtf_and_throughput():
    assert timing.rtf(150, 3.0) == pytest.approx(0.05)
    assert timing.throughput_streams(0.05) == 20
    assert timing.is_real_time(0.186)


def test_critical_path_of_paper():
    stages = {"logmel": 8, "audio": 38, "asr": 30, "text": 27, "inter": 2, "face": 25, "vis": 35,
              "fusion": 25, "gru": 12, "cls": 3}
    paths = [["logmel", "audio", "asr", "text", "inter", "fusion", "gru", "cls"],
             ["face", "vis", "fusion", "gru", "cls"]]
    assert timing.critical_path_latency(stages, paths) == 145
