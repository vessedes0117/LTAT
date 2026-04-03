"""
agc.py — Auto Gain Control (self-implemented, numpy only)
"""

import numpy as np


def auto_gain_control(
    signal: np.ndarray,
    sr: int,
    target_rms_db: float = -18.0,
    attack_ms: float = 10.0,
    release_ms: float = 100.0,
    frame_ms: float = 10.0,
    max_gain_db: float = 30.0,
    limiter_threshold_db: float = -1.0,
) -> np.ndarray:
    """
    Apply Auto Gain Control with smooth attack/release envelope.

    Parameters
    ----------
    signal               : float32 array (mono or stereo)
    sr                   : sample rate
    target_rms_db        : desired output RMS level in dBFS
    attack_ms            : gain increase time constant
    release_ms           : gain decrease time constant
    frame_ms             : analysis frame in ms
    max_gain_db          : maximum allowed gain
    limiter_threshold_db : hard limiter ceiling before output

    Returns
    -------
    float32 array, same shape
    """
    original_dtype = signal.dtype
    stereo = signal.ndim > 1

    if stereo:
        mono = signal.mean(axis=1).astype(np.float64)
    else:
        mono = signal.astype(np.float64)

    n = len(mono)
    frame_len = max(1, int(sr * frame_ms / 1000))

    target_rms = 10 ** (target_rms_db / 20.0)
    max_gain = 10 ** (max_gain_db / 20.0)
    limiter_thresh = 10 ** (limiter_threshold_db / 20.0)

    # Per-frame RMS
    n_frames = max(1, (n + frame_len - 1) // frame_len)
    frame_gains = np.ones(n_frames, dtype=np.float64)

    for i in range(n_frames):
        chunk = mono[i * frame_len : (i + 1) * frame_len]
        rms = np.sqrt(np.mean(chunk ** 2) + 1e-12)
        desired_gain = target_rms / rms
        desired_gain = min(desired_gain, max_gain)
        frame_gains[i] = desired_gain

    # Smooth gain with attack / release
    attack_coef = np.exp(-1.0 / (sr * attack_ms / 1000.0 / frame_len + 1e-9))
    release_coef = np.exp(-1.0 / (sr * release_ms / 1000.0 / frame_len + 1e-9))

    smooth_gain = np.ones(n_frames)
    current = 1.0
    for i, g in enumerate(frame_gains):
        if g > current:
            coef = attack_coef
        else:
            coef = release_coef
        current = coef * current + (1 - coef) * g
        smooth_gain[i] = current

    # Upsample gain to sample level
    gain_samples = np.interp(
        np.arange(n),
        np.arange(n_frames) * frame_len + frame_len // 2,
        smooth_gain,
    )

    # Apply gain
    if stereo:
        out = signal.astype(np.float64).copy()
        for ch in range(out.shape[1]):
            out[:, ch] *= gain_samples
    else:
        out = mono * gain_samples

    # Hard limiter (brick-wall)
    out = np.clip(out, -limiter_thresh, limiter_thresh)

    return out.astype(original_dtype)
