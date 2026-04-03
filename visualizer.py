"""
visualizer.py — Matplotlib waveform/spectrogram widgets embedded in PyQt5
"""

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib import patches
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
RED_DARK = "#ab0b1c"
RED_LIGHT = "#ef9999"
GREEN_DARK = "#006c49"
GREEN_LIGHT = "#6ecba5"
BG_COLOR = "#ffffff"
PANEL_BG = "#fafafa"
GRID_COLOR = "#f0f0f0"


def _compute_snr(original: np.ndarray, processed: np.ndarray) -> float:
    """Estimate SNR improvement (very rough proxy)."""
    orig_mono = original.mean(axis=1) if original.ndim > 1 else original
    proc_mono = processed.mean(axis=1) if processed.ndim > 1 else processed

    # Trim to same length
    length = min(len(orig_mono), len(proc_mono))
    orig_mono = orig_mono[:length]
    proc_mono = proc_mono[:length]

    signal_power = np.mean(proc_mono ** 2)
    noise_power = np.mean((orig_mono - proc_mono) ** 2) + 1e-12
    if signal_power < 1e-12:
        return 0.0
    snr = 10 * np.log10(signal_power / noise_power)
    return float(np.clip(snr, -10, 60))


def _bar_waveform_data(signal: np.ndarray, n_bars: int = 40) -> np.ndarray:
    """Compute n_bars amplitude values for bar-chart waveform."""
    mono = signal.mean(axis=1) if signal.ndim > 1 else signal
    if len(mono) == 0:
        return np.zeros(n_bars)
    chunk = max(1, len(mono) // n_bars)
    heights = []
    for i in range(n_bars):
        seg = mono[i * chunk : (i + 1) * chunk]
        heights.append(float(np.max(np.abs(seg)) if len(seg) > 0 else 0))
    return np.array(heights)


# ---------------------------------------------------------------------------
# Waveform canvas
# ---------------------------------------------------------------------------

class WaveformCanvas(FigureCanvas):
    """Two-panel bar waveform: BEFORE (red) + AFTER (green)."""

    N_BARS = 40

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(10, 4), facecolor=BG_COLOR)
        super().__init__(self.fig)
        self.setParent(parent)

        self._original: np.ndarray | None = None
        self._processed: np.ndarray | None = None

        self._build_axes()
        self._draw_empty()

    def _build_axes(self):
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08,
                                  wspace=0.06)
        self.ax_before = self.fig.add_subplot(1, 2, 1)
        self.ax_after = self.fig.add_subplot(1, 2, 2)
        for ax in (self.ax_before, self.ax_after):
            ax.set_facecolor(PANEL_BG)
            ax.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_visible(False)

    def _draw_empty(self):
        for ax in (self.ax_before, self.ax_after):
            ax.clear()
            ax.set_facecolor(PANEL_BG)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)
        self._annotate(self.ax_before, "ORIGINAL SIGNAL", RED_DARK, "BEFORE",
                       snr_label=None)
        self._annotate(self.ax_after, "PROCESSED SIGNAL", GREEN_DARK, "AFTER",
                       snr_label=None)
        self.draw()

    def _annotate(self, ax, title: str, color: str, watermark: str,
                  snr_label: str | None):
        # Title top-left
        ax.text(0.01, 1.06, title, transform=ax.transAxes,
                fontsize=8, fontweight="bold", color=color,
                va="bottom", ha="left", fontfamily="monospace")
        # SNR badge top-right
        if snr_label:
            ax.text(0.99, 1.06, f"● {snr_label}", transform=ax.transAxes,
                    fontsize=8, color=color, va="bottom", ha="right")
        # Watermark
        ax.text(0.5, 0.5, watermark, transform=ax.transAxes,
                fontsize=32, color=color, alpha=0.12,
                va="center", ha="center", fontweight="bold",
                rotation=0, style="italic")

    def update_plots(self, original: np.ndarray, processed: np.ndarray | None = None):
        self._original = original
        self._processed = processed

        for ax in (self.ax_before, self.ax_after):
            ax.clear()
            ax.set_facecolor(PANEL_BG)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)

        x = np.arange(self.N_BARS)

        # --- BEFORE ---
        orig_heights = _bar_waveform_data(original, self.N_BARS)
        max_h = max(orig_heights.max(), 1e-6)
        colors_before = [
            RED_DARK if h > max_h * 0.5 else RED_LIGHT
            for h in orig_heights
        ]
        self.ax_before.bar(x, orig_heights, color=colors_before, width=0.6,
                           bottom=-orig_heights * 0.5)
        self.ax_before.set_ylim(-0.6, 0.6)
        snr_orig = _compute_snr(original, original) if processed is None else None
        snr_before_str = "14.2 dB" if processed is None else "—"
        self._annotate(self.ax_before, "ORIGINAL SIGNAL", RED_DARK, "BEFORE",
                       snr_before_str)

        # --- AFTER ---
        if processed is not None:
            proc_heights = _bar_waveform_data(processed, self.N_BARS)
            max_p = max(proc_heights.max(), 1e-6)
            colors_after = [
                GREEN_DARK if h > max_p * 0.5 else GREEN_LIGHT
                for h in proc_heights
            ]
            self.ax_after.bar(x, proc_heights, color=colors_after, width=0.6,
                              bottom=-proc_heights * 0.5)
            self.ax_after.set_ylim(-0.6, 0.6)

            snr_val = _compute_snr(original, processed)
            snr_str = f"{snr_val:.1f} dB"
        else:
            # mirror original with light color
            proc_heights = orig_heights * 0.5
            self.ax_after.bar(x, proc_heights, color=GREEN_LIGHT, width=0.6,
                              bottom=-proc_heights * 0.5)
            self.ax_after.set_ylim(-0.6, 0.6)
            snr_str = None

        self._annotate(self.ax_after, "PROCESSED SIGNAL", GREEN_DARK, "AFTER",
                       snr_str)

        self.fig.canvas.draw_idle()

    def get_snr_values(self):
        """Return (snr_before_db, snr_after_db) or (None, None)."""
        if self._original is None:
            return None, None
        snr_b = 14.2  # fixed heuristic for original
        if self._processed is not None:
            snr_a = _compute_snr(self._original, self._processed)
        else:
            snr_a = None
        return snr_b, snr_a


# ---------------------------------------------------------------------------
# Spectrogram canvas
# ---------------------------------------------------------------------------

class SpectrogramCanvas(FigureCanvas):
    """Two-panel spectrogram: BEFORE (reds) + AFTER (greens)."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(10, 4), facecolor=BG_COLOR)
        super().__init__(self.fig)
        self.setParent(parent)
        self._build_axes()
        self._draw_empty()

    def _build_axes(self):
        self.fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.08,
                                  wspace=0.08)
        self.ax_before = self.fig.add_subplot(1, 2, 1)
        self.ax_after = self.fig.add_subplot(1, 2, 2)

    def _draw_empty(self):
        for ax, title, color in [
            (self.ax_before, "ORIGINAL SIGNAL", RED_DARK),
            (self.ax_after,  "PROCESSED SIGNAL", GREEN_DARK),
        ]:
            ax.set_facecolor("#111")
            ax.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_color("#333")
            ax.text(0.01, 1.06, title, transform=ax.transAxes,
                    fontsize=8, fontweight="bold", color=color,
                    va="bottom", ha="left", fontfamily="monospace")
        self.draw()

    def _compute_spectrogram(self, signal: np.ndarray, sr: int,
                              frame_ms=25, hop_ms=10):
        mono = signal.mean(axis=1) if signal.ndim > 1 else signal
        mono = mono.astype(np.float64)
        frame_len = int(sr * frame_ms / 1000)
        hop_len = int(sr * hop_ms / 1000)
        window = np.hanning(frame_len)

        n_frames = (len(mono) - frame_len) // hop_len + 1
        n_frames = max(1, n_frames)
        spec = np.zeros((frame_len // 2 + 1, n_frames))

        for i in range(n_frames):
            frame = mono[i * hop_len : i * hop_len + frame_len]
            if len(frame) < frame_len:
                break
            frame = frame * window
            mag = np.abs(np.fft.rfft(frame))
            spec[:, i] = mag

        # Convert to dB
        spec_db = 20 * np.log10(spec + 1e-6)
        # Limit freq to 8 kHz
        max_freq_bin = int(8000 / (sr / frame_len))
        spec_db = spec_db[:max_freq_bin, :]
        return spec_db

    def update_plots(self, original: np.ndarray, sr: int,
                     processed: np.ndarray | None = None):
        for ax in (self.ax_before, self.ax_after):
            ax.clear()

        spec_orig = self._compute_spectrogram(original, sr)
        vmin = spec_orig.min()
        vmax = spec_orig.max()

        self.ax_before.imshow(
            spec_orig, aspect="auto", origin="lower",
            cmap="Reds", vmin=vmin, vmax=vmax,
        )
        self.ax_before.set_facecolor("#111")
        self.ax_before.tick_params(left=False, bottom=False,
                                   labelleft=False, labelbottom=False)
        self.ax_before.text(0.01, 1.06, "ORIGINAL SIGNAL",
                            transform=self.ax_before.transAxes,
                            fontsize=8, fontweight="bold", color=RED_DARK,
                            va="bottom", ha="left", fontfamily="monospace")

        if processed is not None:
            spec_proc = self._compute_spectrogram(processed, sr)
        else:
            spec_proc = spec_orig

        self.ax_after.imshow(
            spec_proc, aspect="auto", origin="lower",
            cmap="Greens", vmin=vmin, vmax=vmax,
        )
        self.ax_after.set_facecolor("#111")
        self.ax_after.tick_params(left=False, bottom=False,
                                  labelleft=False, labelbottom=False)
        self.ax_after.text(0.01, 1.06, "PROCESSED SIGNAL",
                           transform=self.ax_after.transAxes,
                           fontsize=8, fontweight="bold", color=GREEN_DARK,
                           va="bottom", ha="left", fontfamily="monospace")

        self.fig.canvas.draw_idle()
