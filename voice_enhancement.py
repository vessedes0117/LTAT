"""
voice_enhancement.py — Bandpass filter + pre-emphasis + mid boost (scipy)
"""

import numpy as np
from scipy import signal as sp_signal


def enhance_voice(
    audio: np.ndarray,
    sr: int,
    level: str = "Mid",          # "Low" | "Mid" | "High"
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    filter_order: int = 5,
    pre_emphasis_coef: float = 0.97,
) -> np.ndarray:
    """
    Voice enhancement pipeline:
      1. Pre-emphasis (high-shelf boost)
      2. Bandpass filter (voice band 300–3400 Hz)
      3. Mid-frequency boost via peaking EQ

    Parameters
    ----------
    audio           : float32 array mono or stereo
    sr              : sample rate
    level           : enhancement strength preset
    low_hz / high_hz: voice band edges
    filter_order    : Butterworth filter order
    pre_emphasis_coef: α for first-order high-pass pre-emphasis

    Returns
    -------
    float32 array, same shape as input
    """
    level_gains = {"Low": 1.5, "Mid": 3.0, "High": 5.0}
    gain_db = level_gains.get(level, 3.0)

    original_dtype = audio.dtype
    audio = audio.astype(np.float64)
    stereo = audio.ndim > 1

    def _process_mono(x: np.ndarray) -> np.ndarray:
        # 1. Pre-emphasis
        pe = np.zeros_like(x)
        pe[0] = x[0]
        pe[1:] = x[1:] - pre_emphasis_coef * x[:-1]

        # 2. Bandpass filter (Butterworth)
        nyq = sr / 2.0
        lo = max(0.01, low_hz / nyq)
        hi = min(0.99, high_hz / nyq)
        b, a = sp_signal.butter(filter_order, [lo, hi], btype="band")
        filtered = sp_signal.lfilter(b, a, pe)

        # 3. Peaking EQ at 1.5 kHz for mid clarity
        filtered = _peaking_eq(filtered, sr, center_hz=1500.0, gain_db=gain_db, Q=1.0)

        return filtered

    if stereo:
        channels = [_process_mono(audio[:, ch]) for ch in range(audio.shape[1])]
        out = np.stack(channels, axis=1)
    else:
        out = _process_mono(audio)

    # Normalize to avoid clipping
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out /= peak

    return out.astype(original_dtype)


def _peaking_eq(
    x: np.ndarray,
    sr: int,
    center_hz: float,
    gain_db: float,
    Q: float,
) -> np.ndarray:
    """
    Second-order peaking EQ (Audio EQ Cookbook).
    """
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * center_hz / sr
    alpha = np.sin(w0) / (2 * Q)

    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])

    return sp_signal.lfilter(b, a, x)
