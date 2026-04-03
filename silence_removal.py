"""
silence_removal.py — Energy-based silence removal (self-implemented)
"""

import numpy as np


def remove_silence(
    signal: np.ndarray,
    sr: int,
    threshold_db: float = -35.0,
    frame_ms: int = 20,
    min_silence_ms: int = 300,
    fade_ms: int = 10,
) -> np.ndarray:
    """
    Remove silent segments from signal.

    Parameters
    ----------
    signal          : float32 array (mono or stereo)
    sr              : sample rate
    threshold_db    : energy threshold in dBFS; frames below this are silent
    frame_ms        : analysis frame length in ms
    min_silence_ms  : minimum silence duration to remove
    fade_ms         : cross-fade length at cut boundaries

    Returns
    -------
    float32 array with silence removed
    """
    original_ndim = signal.ndim
    if signal.ndim > 1:
        mono = signal.mean(axis=1)
    else:
        mono = signal.copy()

    mono = mono.astype(np.float64)
    n = len(mono)
    frame_len = int(sr * frame_ms / 1000)
    min_silence_frames = max(1, int(min_silence_ms / frame_ms))
    fade_len = int(sr * fade_ms / 1000)

    threshold_linear = 10 ** (threshold_db / 20.0)

    # ----- Compute per-frame RMS energy ----------------------------------
    n_frames = max(1, n // frame_len)
    is_voiced = np.zeros(n_frames, dtype=bool)

    for i in range(n_frames):
        chunk = mono[i * frame_len : (i + 1) * frame_len]
        rms = np.sqrt(np.mean(chunk ** 2) + 1e-12)
        is_voiced[i] = rms >= threshold_linear

    # ----- Smooth: keep voiced regions; remove silent runs >= min_silence -
    # Mark frames to keep
    keep = is_voiced.copy()

    # Find runs of silent frames
    i = 0
    while i < n_frames:
        if not keep[i]:
            j = i
            while j < n_frames and not is_voiced[j]:
                j += 1
            run_len = j - i
            if run_len < min_silence_frames:
                # Short silence → keep (don't remove)
                keep[i:j] = True
            i = j
        else:
            i += 1

    # ----- Build sample-level mask ----------------------------------------
    sample_mask = np.zeros(n, dtype=bool)
    for i in range(n_frames):
        if keep[i]:
            sample_mask[i * frame_len : (i + 1) * frame_len] = True
    # Remainder
    if n_frames * frame_len < n:
        # Attach remainder to last frame's decision
        sample_mask[n_frames * frame_len :] = keep[-1]

    # ----- Extract voiced segments with fade-in / fade-out ----------------
    voiced_indices = np.where(sample_mask)[0]
    if len(voiced_indices) == 0:
        # Nothing to keep — return a short silence
        return np.zeros(sr // 10, dtype=signal.dtype)

    # Split into contiguous runs
    breaks = np.where(np.diff(voiced_indices) > 1)[0] + 1
    segments_idx = np.split(voiced_indices, breaks)

    fade_in = np.linspace(0, 1, fade_len)
    fade_out = np.linspace(1, 0, fade_len)

    def apply_fades(seg_1d: np.ndarray) -> np.ndarray:
        seg = seg_1d.copy()
        l = len(seg)
        fi = min(fade_len, l // 2)
        fo = min(fade_len, l // 2)
        seg[:fi] *= fade_in[:fi]
        seg[l - fo :] *= fade_out[fade_len - fo :]
        return seg

    if signal.ndim == 1:
        pieces = []
        for seg_idx in segments_idx:
            chunk = mono[seg_idx]
            pieces.append(apply_fades(chunk).astype(np.float32))
        return np.concatenate(pieces)
    else:
        pieces = []
        for seg_idx in segments_idx:
            chunk = signal[seg_idx]
            # Apply fade per channel
            for ch in range(chunk.shape[1]):
                chunk[:, ch] = apply_fades(chunk[:, ch])
            pieces.append(chunk.astype(np.float32))
        return np.concatenate(pieces, axis=0)
