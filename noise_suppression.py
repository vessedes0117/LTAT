"""
noise_suppression.py — Spectral Subtraction (self-implemented, numpy only)
"""

import numpy as np


def suppress_noise(
    signal: np.ndarray,
    sr: int,
    strength: float = 0.8,          # 0.0 – 1.0
    noise_estimate_sec: float = 0.5,
    frame_ms: int = 25,
    hop_ms: int = 10,
    over_subtraction: float = 2.0,
    spectral_floor: float = 0.02,
) -> np.ndarray:
    """
    Spectral subtraction noise suppressor.

    Parameters
    ----------
    signal            : float32 mono array
    sr                : sample rate
    strength          : 0 = no effect, 1 = maximum suppression
    noise_estimate_sec: seconds at start used for noise estimation
    frame_ms          : STFT frame length in ms
    hop_ms            : STFT hop in ms
    over_subtraction  : over-subtraction factor (α)
    spectral_floor    : minimum spectral floor (β) to avoid musical noise

    Returns
    -------
    float32 mono array, same length as input
    """
    # Flatten to 1-D mono
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    signal = signal.astype(np.float64)
    n = len(signal)

    frame_len = int(sr * frame_ms / 1000)
    hop_len = int(sr * hop_ms / 1000)

    # Pad so last frame is complete
    pad = (frame_len - (n % hop_len)) % hop_len
    sig_pad = np.concatenate([signal, np.zeros(pad)])

    window = np.hanning(frame_len)

    # ---- Estimate noise from first `noise_estimate_sec` seconds ----------
    noise_frames = max(1, int(noise_estimate_sec * sr / hop_len))
    noise_spectrum = np.zeros(frame_len // 2 + 1)
    count = 0
    for i in range(noise_frames):
        start = i * hop_len
        if start + frame_len > len(sig_pad):
            break
        frame = sig_pad[start : start + frame_len] * window
        mag = np.abs(np.fft.rfft(frame))
        noise_spectrum += mag
        count += 1
    if count:
        noise_spectrum /= count

    # Scale suppression by strength
    alpha = over_subtraction * (0.5 + strength * 1.5)   # range ~1.0 – 4.0
    beta = spectral_floor * (1.0 - strength * 0.8)       # floor lowers with strength

    # ---- Process each frame via spectral subtraction ---------------------
    # Collect OLA output
    output = np.zeros(len(sig_pad))
    norm = np.zeros(len(sig_pad))

    # Smooth noise estimate across frames (1-pole IIR)
    smooth_noise = noise_spectrum.copy()
    smooth_alpha = 0.9  # smoothing coefficient

    for i in range((len(sig_pad) - frame_len) // hop_len + 1):
        start = i * hop_len
        end = start + frame_len
        if end > len(sig_pad):
            break

        frame = sig_pad[start:end] * window
        spectrum = np.fft.rfft(frame)
        mag = np.abs(spectrum)
        phase = np.angle(spectrum)

        # Update noise estimate (min-statistics approximation)
        smooth_noise = smooth_alpha * smooth_noise + (1 - smooth_alpha) * mag
        noise_est = np.minimum(smooth_noise, noise_spectrum * 1.5)

        # Spectral subtraction
        mag_clean = mag - alpha * noise_est
        # Apply spectral floor
        mag_clean = np.maximum(mag_clean, beta * mag)

        # Reconstruct complex spectrum
        spectrum_clean = mag_clean * np.exp(1j * phase)
        frame_clean = np.fft.irfft(spectrum_clean)[:frame_len]
        frame_clean *= window

        output[start:end] += frame_clean
        norm[start:end] += window ** 2

    # Normalize OLA
    nonzero = norm > 1e-8
    output[nonzero] /= norm[nonzero]

    output = output[:n].astype(np.float32)

    # Clip to valid range
    output = np.clip(output, -1.0, 1.0)
    return output
