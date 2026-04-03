"""
audio_input.py — File loading and microphone recording
Supports .wav, .mp3, .flac
"""

import os
import numpy as np
import soundfile as sf
import sounddevice as sd
import tempfile
import threading
import time
from pathlib import Path


def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """
    Load audio from .wav / .mp3 / .flac.
    Returns (samples_float32, sample_rate).
    Samples are always float32, shape (N,) for mono or (N,2) for stereo.
    """
    ext = Path(filepath).suffix.lower()

    if ext in (".mp3", ".flac"):
        # Use pydub to decode to raw PCM, then hand off to soundfile via tempfile
        from pydub import AudioSegment

        seg = AudioSegment.from_file(filepath)
        # Export to temp WAV
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        seg.export(tmp.name, format="wav")
        tmp.close()
        data, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
        os.unlink(tmp.name)
    else:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)

    # Collapse multi-channel beyond stereo → mono
    if data.ndim > 1 and data.shape[1] > 2:
        data = data[:, :2]

    return data, sr


def get_file_info(filepath: str, data: np.ndarray, sr: int) -> dict:
    """Return metadata dict for display."""
    size_bytes = os.path.getsize(filepath)
    size_mb = size_bytes / (1024 * 1024)

    n_samples = data.shape[0]
    duration_sec = n_samples / sr

    mins = int(duration_sec // 60)
    secs = int(duration_sec % 60)
    duration_str = f"{mins:02d}:{secs:02d}"

    channels = 1 if data.ndim == 1 else data.shape[1]
    ch_label = "Mono" if channels == 1 else "Stereo"

    return {
        "filename": Path(filepath).name,
        "duration_sec": duration_sec,
        "duration_str": duration_str,
        "sample_rate": sr,
        "channels": channels,
        "channels_label": ch_label,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "size_str": f"{size_mb:.1f} MB",
    }


# ---------------------------------------------------------------------------
# Microphone recording
# ---------------------------------------------------------------------------

class Recorder:
    """Simple microphone recorder using sounddevice."""

    def __init__(self, sample_rate: int = 44100, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._recording = False
        self._thread: threading.Thread | None = None

    def start(self):
        self._frames = []
        self._recording = True

        def _record():
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
            ):
                while self._recording:
                    time.sleep(0.05)

        self._thread = threading.Thread(target=_record, daemon=True)
        self._thread.start()

    def _callback(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())

    def stop(self) -> tuple[np.ndarray, int]:
        self._recording = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._frames:
            audio = np.concatenate(self._frames, axis=0)
            if self.channels == 1:
                audio = audio[:, 0]
        else:
            audio = np.zeros(self.sample_rate, dtype="float32")
        return audio, self.sample_rate

    def save(self, audio: np.ndarray, sr: int, filepath: str):
        sf.write(filepath, audio, sr)


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------

class Player:
    """Non-blocking audio playback with position tracking."""

    def __init__(self):
        self._stream: sd.OutputStream | None = None
        self._data: np.ndarray | None = None
        self._sr: int = 44100
        self._pos: int = 0
        self._playing = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def load(self, data: np.ndarray, sr: int):
        self.stop()
        with self._lock:
            # Ensure float32
            self._data = data.astype("float32")
            self._sr = sr
            self._pos = 0

    def play(self, start_sec: float = 0.0):
        self.stop()
        with self._lock:
            if self._data is None:
                return
            self._pos = int(start_sec * self._sr)
            self._playing = True

        channels = 1 if self._data.ndim == 1 else self._data.shape[1]

        def _callback(outdata, frames, time_info, status):
            with self._lock:
                if not self._playing or self._data is None:
                    outdata[:] = 0
                    raise sd.CallbackStop()

                chunk = self._data[self._pos : self._pos + frames]
                n = len(chunk)
                if n == 0:
                    outdata[:] = 0
                    self._playing = False
                    raise sd.CallbackStop()

                if self._data.ndim == 1:
                    out = chunk.reshape(-1, 1)
                else:
                    out = chunk

                if n < frames:
                    pad = np.zeros((frames - n, outdata.shape[1]), dtype="float32")
                    out = np.vstack([out, pad])
                    self._playing = False

                # Mono → stereo duplication if needed
                if out.shape[1] == 1 and outdata.shape[1] == 2:
                    out = np.hstack([out, out])

                outdata[:] = out[: outdata.shape[0]]
                self._pos += frames

        self._stream = sd.OutputStream(
            samplerate=self._sr,
            channels=channels if channels <= 2 else 2,
            dtype="float32",
            callback=_callback,
        )
        self._stream.start()

    def pause(self):
        with self._lock:
            self._playing = False
        if self._stream:
            self._stream.stop()

    def stop(self):
        with self._lock:
            self._playing = False
            self._pos = 0
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def seek(self, sec: float):
        with self._lock:
            if self._data is not None:
                self._pos = max(0, min(int(sec * self._sr), len(self._data) - 1))

    @property
    def position_sec(self) -> float:
        with self._lock:
            return self._pos / self._sr if self._sr else 0.0

    @property
    def is_playing(self) -> bool:
        return self._playing
