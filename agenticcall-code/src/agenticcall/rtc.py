"""Real-time-communication degradations (Supplementary Table S3).

Signal-level transforms are implemented with NumPy; codec transcoding
(Opus, AMR-WB, G.722) uses the ffmpeg command-line tool when available.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict

import numpy as np

SR = 16000


@dataclass
class RTCParams:
    codec: str
    bitrate_kbps: float
    packet_loss_pct: float
    jitter_ms: float
    snr_db: float
    noise_suppression: bool
    av_offset_ms: float
    frame_rate_fps: float

    def as_dict(self):
        return asdict(self)


def sample_params(rng: np.random.Generator) -> RTCParams:
    """Draw rho ~ P_RTC with the ranges used for training augmentation."""
    return RTCParams(
        codec=str(rng.choice(["opus", "amr-wb", "g722"])),
        bitrate_kbps=float(rng.uniform(8, 32)),
        packet_loss_pct=float(rng.uniform(0, 10)),
        jitter_ms=float(rng.uniform(0, 40)),
        snr_db=float(rng.uniform(5, 25)),
        noise_suppression=bool(rng.random() < 0.5),
        av_offset_ms=float(rng.uniform(-80, 80)),
        frame_rate_fps=float(rng.uniform(10, 30)),
    )


def add_noise(x, snr_db, rng):
    """Additive white Gaussian noise at the requested SNR."""
    x = np.asarray(x, dtype=float)
    p_signal = np.mean(x ** 2) + 1e-12
    noise = rng.standard_normal(len(x)) * np.sqrt(p_signal / 10 ** (snr_db / 10))
    return x + noise


def packet_loss(x, loss_pct, rng, frame_ms=20, sr=SR):
    """Drop 20-ms packets independently and conceal them with zeros."""
    x = np.asarray(x, dtype=float).copy()
    n = int(sr * frame_ms / 1000)
    for start in range(0, len(x), n):
        if rng.random() < loss_pct / 100.0:
            x[start: start + n] = 0.0
    return x


def jitter(x, jitter_ms, rng, frame_ms=20, sr=SR):
    """Delay packets by a random amount up to jitter_ms; late packets overwrite later audio."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    n = int(sr * frame_ms / 1000)
    for start in range(0, len(x), n):
        d = int(rng.uniform(0, jitter_ms) * sr / 1000)
        seg = x[start: start + n]
        s = min(start + d, len(x))
        out[s: s + len(seg)] = seg[: max(0, len(x) - s)]
    return out


def av_offset(frames_times_s, offset_ms):
    """Shift video frame timestamps relative to audio."""
    return np.asarray(frames_times_s, dtype=float) + offset_ms / 1000.0


def resample_frame_indices(n_frames, src_fps, dst_fps):
    """Indices of source frames kept when reducing the frame rate."""
    t = np.arange(0, n_frames / src_fps, 1.0 / dst_fps)
    return np.minimum((t * src_fps).astype(int), n_frames - 1)


def transcode(x, codec, bitrate_kbps, sr=SR):
    """Round-trip audio through a speech codec with ffmpeg (Opus, AMR-WB or G.722)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for codec transcoding")
    enc = {"opus": ("libopus", "ogg", ["-b:a", f"{bitrate_kbps}k"]),
           "amr-wb": ("libvo_amrwbenc", "amr", ["-b:a", "12.65k", "-ar", "16000"]),
           "g722": ("g722", "wav", [])}[codec]
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "in.f32")
        mid = os.path.join(d, "mid." + enc[1])
        out = os.path.join(d, "out.f32")
        np.asarray(x, dtype=np.float32).tofile(raw)
        fmt = ["-f", "f32le", "-ar", str(sr), "-ac", "1"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *fmt, "-i", raw, "-c:a", enc[0], *enc[2], mid],
                       check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mid, *fmt, out], check=True)
        y = np.fromfile(out, dtype=np.float32)
    y = y[: len(x)]
    return np.pad(y, (0, len(x) - len(y)))


def degrade_audio(x, params: RTCParams, rng, use_codec=True):
    """Apply the audio part of one sampled RTC degradation."""
    y = np.asarray(x, dtype=float)
    if use_codec and shutil.which("ffmpeg"):
        y = transcode(y, params.codec, params.bitrate_kbps)
    y = add_noise(y, params.snr_db, rng)
    y = jitter(y, params.jitter_ms, rng)
    y = packet_loss(y, params.packet_loss_pct, rng)
    return y
