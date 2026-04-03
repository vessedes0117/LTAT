# Trợ Lý Âm Thanh — Audio Assistant
## Setup & Run

### 1. Install dependencies
```bash
pip install PyQt5 soundfile sounddevice pydub numpy scipy matplotlib
```

On **Linux**, also install system dependencies:
```bash
sudo apt-get install python3-pyqt5 portaudio19-dev libsndfile1 ffmpeg
```

On **macOS**:
```bash
brew install portaudio libsndfile ffmpeg
```

On **Windows**: all dependencies should install via pip. Install [FFmpeg](https://ffmpeg.org/download.html) for MP3 export support.

### 2. Run
```bash
python main.py
```

## File Structure
```
TroLyAmThanh/
├── main.py               # Entry point
├── audio_input.py        # File loading, mic recording, playback
├── noise_suppression.py  # Spectral subtraction (numpy)
├── silence_removal.py    # Energy-threshold silence removal (numpy)
├── voice_enhancement.py  # Bandpass filter + EQ (scipy)
├── agc.py                # Auto Gain Control (numpy)
├── visualizer.py         # Matplotlib waveform/spectrogram canvases
├── main_window.py        # Full PyQt5 UI
└── README.md
```

## Features
- Open .wav / .mp3 / .flac files
- Record from microphone
- Noise Suppression (spectral subtraction)
- Silence Removal (energy threshold)
- Voice Enhancement (bandpass + peaking EQ)
- Auto Gain Control
- Waveform and Spectrogram visualization
- Playback Before/After with seek bar
- Export processed audio as .wav or .mp3
