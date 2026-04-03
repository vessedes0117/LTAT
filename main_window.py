"""
main_window.py — Full PyQt5 UI matching the design reference
"""

import os
import threading
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QScrollArea,
    QFileDialog, QFrame, QSizePolicy, QProgressBar,
    QStackedWidget, QButtonGroup, QAbstractButton,
    QMessageBox, QAction, QToolBar,
)
from PyQt5.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QSize,
)
from PyQt5.QtGui import (
    QColor, QFont, QPalette, QIcon, QPixmap, QCursor,
)

from audio_input import load_audio, get_file_info, Recorder, Player
from visualizer import WaveformCanvas, SpectrogramCanvas

# ── palette ────────────────────────────────────────────────────────────────
BLUE     = "#2563EB"
RED_D    = "#ab0b1c"
RED_L    = "#EF4444"
GREEN_D  = "#006c49"
GREEN_L  = "#10B981"
BG       = "#f7f9fb"
WHITE    = "#ffffff"
SIDEBAR  = "#f2f4f6"
TEXT     = "#191c1e"
TEXT2    = "#64748B"
BORDER   = "#e2e8f0"

FONT_H   = "Segoe UI Semibold"
FONT_B   = "Segoe UI"


def _font(size: int = 10, bold: bool = False, family: str = FONT_B) -> QFont:
    f = QFont(family, size)
    f.setBold(bold)
    return f


# ── Toggle Switch ───────────────────────────────────────────────────────────
class ToggleSwitch(QAbstractButton):
    toggled_custom = pyqtSignal(bool)

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self._checked = checked
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(42, 22)
        self.clicked.connect(self._on_click)
        self.setCursor(QCursor(Qt.PointingHandCursor))

    def _on_click(self):
        self._checked = not self._checked
        self.toggled_custom.emit(self._checked)
        self.update()

    def isOn(self):
        return self._checked

    def setOn(self, val: bool):
        self._checked = val
        self.update()

    def paintEvent(self, event):
        from PyQt5.QtGui import QPainter, QBrush, QPen, QColor
        from PyQt5.QtCore import QRectF
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        radius = h / 2

        track_color = QColor(BLUE) if self._checked else QColor("#CBD5E1")
        p.setBrush(QBrush(track_color))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 0, w, h), radius, radius)

        # Thumb
        margin = 2
        thumb_x = w - h + margin if self._checked else margin
        p.setBrush(QBrush(QColor("white")))
        p.drawEllipse(QRectF(thumb_x, margin, h - 2 * margin, h - 2 * margin))
        p.end()


# ── File List Item ──────────────────────────────────────────────────────────
class FileItem(QFrame):
    clicked_signal = pyqtSignal(int)

    def __init__(self, idx: int, filename: str, duration: str, size: str,
                 active: bool = False, parent=None):
        super().__init__(parent)
        self.idx = idx
        self._active = active
        self.setFixedHeight(62)
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self._build(filename, duration, size)
        self._style()

    def _build(self, filename, duration, size):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)

        icon = QLabel("🎵")
        icon.setFont(_font(14))
        icon.setFixedWidth(20)
        layout.addWidget(icon)

        info = QVBoxLayout()
        info.setSpacing(2)

        self.name_label = QLabel(filename)
        self.name_label.setFont(_font(9, bold=True))
        self.name_label.setWordWrap(False)
        info.addWidget(self.name_label)

        meta = QHBoxLayout()
        dur = QLabel(duration)
        dur.setFont(_font(8))
        dur.setStyleSheet(f"color: {TEXT2}")
        sz = QLabel(size)
        sz.setFont(_font(8))
        sz.setStyleSheet(f"color: {TEXT2}")
        meta.addWidget(dur)
        meta.addStretch()
        meta.addWidget(sz)
        info.addLayout(meta)

        layout.addLayout(info)

    def _style(self):
        if self._active:
            self.setStyleSheet(f"""
                FileItem {{
                    background: {WHITE};
                    border-left: 3px solid {BLUE};
                    border-radius: 6px;
                    margin: 2px 4px;
                }}
            """)
            self.name_label.setStyleSheet(f"color: {BLUE}")
        else:
            self.setStyleSheet(f"""
                FileItem {{
                    background: transparent;
                    border-left: 3px solid transparent;
                    border-radius: 6px;
                    margin: 2px 4px;
                }}
                FileItem:hover {{
                    background: {WHITE};
                }}
            """)
            self.name_label.setStyleSheet(f"color: {TEXT}")

    def set_active(self, val: bool):
        self._active = val
        self._style()

    def mousePressEvent(self, event):
        self.clicked_signal.emit(self.idx)


# ── Processing Worker Thread ────────────────────────────────────────────────
class ProcessingWorker(QThread):
    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, audio, sr, settings):
        super().__init__()
        self.audio = audio
        self.sr = sr
        self.settings = settings

    def run(self):
        try:
            result = self.audio.copy()

            if self.settings.get("noise_suppression"):
                from noise_suppression import suppress_noise
                mono_in = result.mean(axis=1) if result.ndim > 1 else result
                strength = self.settings.get("noise_strength", 0.8)
                mono_out = suppress_noise(mono_in, self.sr, strength=strength)
                if result.ndim > 1:
                    result = np.stack([mono_out, mono_out], axis=1)
                else:
                    result = mono_out

            if self.settings.get("silence_removal"):
                from silence_removal import remove_silence
                threshold = self.settings.get("silence_threshold", -35.0)
                result = remove_silence(result, self.sr,
                                        threshold_db=threshold)

            if self.settings.get("voice_enhancement"):
                from voice_enhancement import enhance_voice
                level = self.settings.get("voice_level", "Mid")
                result = enhance_voice(result, self.sr, level=level)

            if self.settings.get("agc"):
                from agc import auto_gain_control
                result = auto_gain_control(result, self.sr)

            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ═══════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Trợ Lý Âm Thanh")
        self.resize(1280, 820)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(f"background: {BG}; font-family: '{FONT_B}';")

        # ── state ──
        self._files: list[dict] = []          # {path, audio, sr, info}
        self._active_idx: int = -1
        self._processed_audio: np.ndarray | None = None
        self._player_before = Player()
        self._player_after  = Player()
        self._current_player: Player | None = None
        self._player_which: str = ""          # "before" | "after"
        self._recorder = Recorder()
        self._is_recording = False
        self._worker: ProcessingWorker | None = None

        self._build_ui()
        self._setup_timer()

    # ───────────────────────────── Build UI ────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Header
        root_layout.addWidget(self._build_header())

        # Middle (sidebar + main + right panel)
        middle = QHBoxLayout()
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(0)
        middle.addWidget(self._build_sidebar(), 0)
        middle.addWidget(self._build_main(), 1)
        middle.addWidget(self._build_right_panel(), 0)

        mid_widget = QWidget()
        mid_widget.setLayout(middle)
        root_layout.addWidget(mid_widget, 1)

        # Bottom player bar
        root_layout.addWidget(self._build_player_bar())

    # ── Header ──────────────────────────────────────────────────────────────
    def _build_header(self) -> QWidget:
        hdr = QFrame()
        hdr.setFixedHeight(56)
        hdr.setStyleSheet(f"background: {WHITE}; border-bottom: 1px solid {BORDER};")
        lay = QHBoxLayout(hdr)
        lay.setContentsMargins(20, 0, 20, 0)

        logo = QLabel("〰  Trợ Lý Âm Thanh")
        logo.setFont(_font(13, bold=True, family=FONT_H))
        logo.setStyleSheet(f"color: {TEXT}")
        lay.addWidget(logo)
        lay.addStretch()

        for icon_text in ("❓", "⚙️"):
            btn = QPushButton(icon_text)
            btn.setFixedSize(36, 36)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent; border: none;
                    color: {TEXT2}; font-size: 16px;
                    border-radius: 18px;
                }}
                QPushButton:hover {{ background: {BG}; }}
            """)
            lay.addWidget(btn)

        open_btn = QPushButton("Mở file")
        open_btn.setFixedHeight(36)
        open_btn.setStyleSheet(f"""
            QPushButton {{
                border: 1.5px solid {TEXT};
                border-radius: 8px;
                padding: 0 16px;
                color: {TEXT}; background: transparent;
                font-size: 10px;
            }}
            QPushButton:hover {{ background: {BG}; }}
        """)
        open_btn.clicked.connect(self._open_file)
        lay.addWidget(open_btn)

        rec_btn = QPushButton("🎙  Ghi âm")
        rec_btn.setFixedHeight(36)
        rec_btn.setStyleSheet(f"""
            QPushButton {{
                background: {RED_D}; color: white;
                border: none; border-radius: 8px;
                padding: 0 16px; font-size: 10px;
            }}
            QPushButton:hover {{ background: {RED_L}; }}
        """)
        rec_btn.clicked.connect(self._toggle_recording)
        self._rec_btn = rec_btn
        lay.addWidget(rec_btn)

        return hdr

    # ── Sidebar ─────────────────────────────────────────────────────────────
    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setFixedWidth(220)
        sidebar.setStyleSheet(f"background: {SIDEBAR}; border-right: 1px solid {BORDER};")

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 16, 0, 0)
        layout.setSpacing(0)

        # Section title
        section_lbl = QLabel("DỰ ÁN CỦA TÔI")
        section_lbl.setFont(_font(8, bold=True))
        section_lbl.setStyleSheet(f"color: {TEXT2}; padding-left: 14px;")
        layout.addWidget(section_lbl)

        sub = QLabel("Python Engine active")
        sub.setFont(_font(8))
        sub.setStyleSheet(f"color: {GREEN_L}; padding-left: 14px; margin-bottom: 8px;")
        layout.addWidget(sub)

        # File list scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none; background: transparent;")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._file_list_widget = QWidget()
        self._file_list_layout = QVBoxLayout(self._file_list_widget)
        self._file_list_layout.setContentsMargins(0, 4, 0, 4)
        self._file_list_layout.setSpacing(0)
        self._file_list_layout.addStretch()

        scroll.setWidget(self._file_list_widget)
        layout.addWidget(scroll, 1)

        # Add file button
        add_btn = QPushButton("+ Thêm file")
        add_btn.setFixedHeight(38)
        add_btn.setStyleSheet(f"""
            QPushButton {{
                border: 1.5px dashed {TEXT2};
                border-radius: 8px;
                color: {TEXT2};
                background: transparent;
                margin: 8px 10px;
                font-size: 10px;
            }}
            QPushButton:hover {{ color: {BLUE}; border-color: {BLUE}; }}
        """)
        add_btn.clicked.connect(self._open_file)
        layout.addWidget(add_btn)

        # Bottom items
        for icon, label in [("⚙️", "Cài đặt"), ("👤", "Tài khoản")]:
            row = QPushButton(f"  {icon}  {label}")
            row.setFixedHeight(40)
            row.setStyleSheet(f"""
                QPushButton {{
                    text-align: left; border: none;
                    background: transparent; color: {TEXT2};
                    padding-left: 12px; font-size: 10px;
                }}
                QPushButton:hover {{ background: {BORDER}; color: {TEXT}; }}
            """)
            layout.addWidget(row)

        return sidebar

    # ── Main content ────────────────────────────────────────────────────────
    def _build_main(self) -> QWidget:
        main = QFrame()
        main.setStyleSheet(f"background: {WHITE};")
        layout = QVBoxLayout(main)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(12)

        # Tab switcher
        tab_row = QHBoxLayout()
        tab_row.addStretch()
        tab_container = QFrame()
        tab_container.setStyleSheet(f"""
            QFrame {{
                background: {BG};
                border-radius: 20px;
                border: 1px solid {BORDER};
            }}
        """)
        tab_lay = QHBoxLayout(tab_container)
        tab_lay.setContentsMargins(4, 4, 4, 4)
        tab_lay.setSpacing(4)

        self._tab_waveform = QPushButton("Waveform")
        self._tab_spectrogram = QPushButton("Spectrogram")

        for btn in (self._tab_waveform, self._tab_spectrogram):
            btn.setFixedHeight(30)
            btn.setStyleSheet(self._tab_style(False))
            tab_lay.addWidget(btn)

        self._tab_waveform.setStyleSheet(self._tab_style(True))
        self._tab_waveform.clicked.connect(lambda: self._switch_tab("waveform"))
        self._tab_spectrogram.clicked.connect(lambda: self._switch_tab("spectrogram"))

        tab_row.addWidget(tab_container)
        tab_row.addStretch()
        layout.addLayout(tab_row)

        # Chart area (stacked)
        self._chart_stack = QStackedWidget()

        self._waveform_canvas = WaveformCanvas()
        self._spectrogram_canvas = SpectrogramCanvas()

        self._chart_stack.addWidget(self._waveform_canvas)
        self._chart_stack.addWidget(self._spectrogram_canvas)
        layout.addWidget(self._chart_stack, 1)

        # Info cards
        layout.addWidget(self._build_info_cards())

        return main

    def _tab_style(self, active: bool) -> str:
        if active:
            return f"""
                QPushButton {{
                    background: {WHITE}; color: {TEXT};
                    border: none; border-radius: 16px;
                    padding: 0 18px; font-size: 10px; font-weight: 600;
                }}
            """
        return f"""
            QPushButton {{
                background: transparent; color: {TEXT2};
                border: none; border-radius: 16px;
                padding: 0 18px; font-size: 10px;
            }}
            QPushButton:hover {{ color: {TEXT}; }}
        """

    def _switch_tab(self, name: str):
        if name == "waveform":
            self._chart_stack.setCurrentIndex(0)
            self._tab_waveform.setStyleSheet(self._tab_style(True))
            self._tab_spectrogram.setStyleSheet(self._tab_style(False))
        else:
            self._chart_stack.setCurrentIndex(1)
            self._tab_spectrogram.setStyleSheet(self._tab_style(True))
            self._tab_waveform.setStyleSheet(self._tab_style(False))
            # Refresh spectrogram if data available
            self._refresh_spectrogram()

    def _build_info_cards(self) -> QWidget:
        row = QFrame()
        row.setStyleSheet(f"background: {BG}; border-radius: 10px; padding: 0;")
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self._info_duration    = self._make_info_card("DURATION",     "—")
        self._info_sample_rate = self._make_info_card("SAMPLE RATE",  "—")
        self._info_channels    = self._make_info_card("CHANNELS",     "—")
        self._info_size        = self._make_info_card("FILE SIZE",    "—")

        for card in (self._info_duration, self._info_sample_rate,
                     self._info_channels, self._info_size):
            lay.addWidget(card)

        return row

    def _make_info_card(self, label: str, value: str) -> QFrame:
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background: {WHITE};
                border: 1px solid {BORDER};
                border-radius: 8px;
                padding: 4px;
            }}
        """)
        card.setFixedHeight(72)
        vl = QVBoxLayout(card)
        vl.setContentsMargins(14, 8, 14, 8)
        lbl = QLabel(label)
        lbl.setFont(_font(7, bold=True))
        lbl.setStyleSheet(f"color: {TEXT2}; border: none;")
        val = QLabel(value)
        val.setFont(_font(14, bold=True, family=FONT_H))
        val.setStyleSheet(f"color: {TEXT}; border: none;")
        vl.addWidget(lbl)
        vl.addWidget(val)
        card._value_lbl = val
        return card

    def _update_info_cards(self, info: dict):
        self._info_duration._value_lbl.setText(f"00:{info['duration_str']}")
        self._info_sample_rate._value_lbl.setText(f"{info['sample_rate']/1000:.1f} kHz")
        self._info_channels._value_lbl.setText(info['channels_label'])
        self._info_size._value_lbl.setText(info['size_str'])

    # ── Right panel ─────────────────────────────────────────────────────────
    def _build_right_panel(self) -> QWidget:
        panel = QFrame()
        panel.setFixedWidth(260)
        panel.setStyleSheet(f"background: {WHITE}; border-left: 1px solid {BORDER};")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 20, 16, 16)
        layout.setSpacing(0)

        title = QLabel("XỬ LÝ ÂM THANH")
        title.setFont(_font(8, bold=True))
        title.setStyleSheet(f"color: {TEXT2}; letter-spacing: 1px; margin-bottom: 12px;")
        layout.addWidget(title)

        # ── Noise Suppression ──
        self._ns_toggle = ToggleSwitch(True)
        self._ns_slider, ns_block = self._feature_block(
            "🔇", "Noise Suppression", self._ns_toggle,
            "Mức độ lọc", "80%", 0, 100, 80,
        )
        self._ns_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self._ns_slider))
        layout.addWidget(ns_block)
        layout.addSpacing(4)

        # ── Silence Removal ──
        self._sr_toggle = ToggleSwitch(False)
        self._sr_slider, sr_block = self._feature_block(
            "✂️", "Silence Removal", self._sr_toggle,
            "Ngưỡng im lặng", "-35dB", -60, 0, 35,
        )
        self._sr_slider.setEnabled(False)
        self._sr_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self._sr_slider))
        layout.addWidget(sr_block)
        layout.addSpacing(4)

        # ── Voice Enhancement ──
        self._ve_toggle = ToggleSwitch(True)
        self._ve_slider, ve_block = self._feature_block(
            "🔊", "Voice Enhancement", self._ve_toggle,
            "Mức tăng cường", "Mid", 0, 2, 1,
        )
        self._ve_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self._ve_slider))
        layout.addWidget(ve_block)
        layout.addSpacing(4)

        # ── Auto Gain Control ── (no slider)
        self._agc_toggle = ToggleSwitch(True)
        agc_row = self._feature_row_only("⚖️", "Auto Gain Control", self._agc_toggle)
        layout.addWidget(agc_row)

        layout.addStretch()

        # Progress bar (hidden when not processing)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # indeterminate
        self._progress.setFixedHeight(4)
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                border: none; background: {BG};
                border-radius: 2px;
            }}
            QProgressBar::chunk {{ background: {BLUE}; border-radius: 2px; }}
        """)
        self._progress.hide()
        layout.addWidget(self._progress)

        # Process button
        self._process_btn = QPushButton("✨  Xử Lý Âm Thanh")
        self._process_btn.setFixedHeight(44)
        self._process_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BLUE}; color: white;
                border: none; border-radius: 10px;
                font-size: 12px; font-weight: 600;
            }}
            QPushButton:hover {{ background: #1d4ed8; }}
            QPushButton:disabled {{ background: #93c5fd; }}
        """)
        self._process_btn.clicked.connect(self._run_processing)
        layout.addWidget(self._process_btn)

        return panel

    def _feature_block(self, icon, label, toggle, slider_label,
                       slider_value_label, s_min, s_max, s_val):
        block = QFrame()
        block.setStyleSheet(f"border-bottom: 1px solid {BG}; padding: 4px 0;")
        vl = QVBoxLayout(block)
        vl.setContentsMargins(0, 6, 0, 6)
        vl.setSpacing(6)

        # Row: icon + label + toggle
        row = QHBoxLayout()
        ico = QLabel(f"{icon}")
        ico.setFont(_font(14))
        ico.setFixedWidth(22)
        row.addWidget(ico)
        lbl = QLabel(label)
        lbl.setFont(_font(10, bold=True))
        lbl.setStyleSheet(f"color: {TEXT}; border: none;")
        row.addWidget(lbl, 1)
        row.addWidget(toggle)
        vl.addLayout(row)

        # Slider sub-row
        sub = QHBoxLayout()
        sub_lbl = QLabel(slider_label)
        sub_lbl.setFont(_font(8))
        sub_lbl.setStyleSheet(f"color: {TEXT2}; border: none;")
        sub.addWidget(sub_lbl)
        sub.addStretch()
        val_lbl = QLabel(slider_value_label)
        val_lbl.setFont(_font(8))
        val_lbl.setStyleSheet(f"color: {TEXT2}; border: none;")
        sub.addWidget(val_lbl)
        vl.addLayout(sub)

        slider = QSlider(Qt.Horizontal)
        slider.setRange(s_min, s_max)
        slider.setValue(s_val)
        slider.setFixedHeight(16)
        slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 4px; background: {BG}; border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                width: 12px; height: 12px;
                background: {BLUE}; border-radius: 6px;
                margin: -4px 0;
            }}
            QSlider::sub-page:horizontal {{
                background: {BLUE}; border-radius: 2px;
            }}
            QSlider:disabled::sub-page:horizontal {{
                background: #CBD5E1;
            }}
            QSlider:disabled::handle:horizontal {{
                background: #CBD5E1;
            }}
        """)
        vl.addWidget(slider)
        return slider, block

    def _feature_row_only(self, icon, label, toggle) -> QFrame:
        block = QFrame()
        block.setStyleSheet(f"padding: 4px 0;")
        row = QHBoxLayout(block)
        row.setContentsMargins(0, 6, 0, 6)
        ico = QLabel(icon)
        ico.setFont(_font(14))
        ico.setFixedWidth(22)
        row.addWidget(ico)
        lbl = QLabel(label)
        lbl.setFont(_font(10, bold=True))
        lbl.setStyleSheet(f"color: {TEXT}; border: none;")
        row.addWidget(lbl, 1)
        row.addWidget(toggle)
        return block

    def _toggle_feature(self, on: bool, slider: QSlider):
        slider.setEnabled(on)

    # ── Player bar ───────────────────────────────────────────────────────────
    def _build_player_bar(self) -> QWidget:
        bar = QFrame()
        bar.setFixedHeight(72)
        bar.setStyleSheet(f"background: {WHITE}; border-top: 1px solid {BORDER};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(12)

        # Before / After playback buttons
        self._btn_play_before = QPushButton("▶  BEFORE")
        self._btn_play_before.setFixedHeight(36)
        self._btn_play_before.setStyleSheet(f"""
            QPushButton {{
                border: 1.5px solid {RED_D}; color: {RED_D};
                background: transparent; border-radius: 8px;
                padding: 0 14px; font-size: 9px; font-weight: 700;
            }}
            QPushButton:hover {{ background: #fff0f0; }}
        """)
        self._btn_play_before.clicked.connect(lambda: self._play_audio("before"))

        self._btn_play_after = QPushButton("▶  AFTER")
        self._btn_play_after.setFixedHeight(36)
        self._btn_play_after.setStyleSheet(f"""
            QPushButton {{
                border: 1.5px solid {GREEN_D}; color: {GREEN_D};
                background: transparent; border-radius: 8px;
                padding: 0 14px; font-size: 9px; font-weight: 700;
            }}
            QPushButton:hover {{ background: #f0fff8; }}
        """)
        self._btn_play_after.clicked.connect(lambda: self._play_audio("after"))

        lay.addWidget(self._btn_play_before)
        lay.addWidget(self._btn_play_after)
        lay.addStretch()

        # Seek area
        self._lbl_pos = QLabel("00:00")
        self._lbl_pos.setFont(_font(10, bold=True, family=FONT_H))
        self._lbl_pos.setStyleSheet(f"color: {TEXT2}")
        self._lbl_pos.setFixedWidth(38)
        lay.addWidget(self._lbl_pos)

        self._seek_slider = QSlider(Qt.Horizontal)
        self._seek_slider.setRange(0, 1000)
        self._seek_slider.setValue(0)
        self._seek_slider.setFixedWidth(320)
        self._seek_slider.setFixedHeight(16)
        self._seek_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 4px; background: {BG}; border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                width: 14px; height: 14px;
                background: {BLUE}; border-radius: 7px;
                margin: -5px 0;
            }}
            QSlider::sub-page:horizontal {{
                background: {BLUE}; border-radius: 2px;
            }}
        """)
        self._seek_slider.sliderMoved.connect(self._on_seek)
        lay.addWidget(self._seek_slider)

        self._lbl_dur = QLabel("00:00")
        self._lbl_dur.setFont(_font(10, bold=True, family=FONT_H))
        self._lbl_dur.setStyleSheet(f"color: {TEXT2}")
        self._lbl_dur.setFixedWidth(38)
        lay.addWidget(self._lbl_dur)

        lay.addStretch()

        # Transport controls
        for icon, cb in [
            ("⏮", self._skip_back),
            ("⏸", self._pause_audio),
            ("⏭", self._skip_fwd),
        ]:
            btn = QPushButton(icon)
            btn.setFixedSize(34, 34)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent; border: none;
                    font-size: 16px; color: {TEXT};
                    border-radius: 17px;
                }}
                QPushButton:hover {{ background: {BG}; }}
            """)
            btn.clicked.connect(cb)
            lay.addWidget(btn)

        export_btn = QPushButton("💾  XUẤT FILE")
        export_btn.setFixedHeight(36)
        export_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BLUE}; color: white;
                border: none; border-radius: 8px;
                padding: 0 16px; font-size: 10px; font-weight: 600;
            }}
            QPushButton:hover {{ background: #1d4ed8; }}
        """)
        export_btn.clicked.connect(self._export_file)
        lay.addWidget(export_btn)

        return bar

    # ───────────────────────── Timer & Playback ─────────────────────────────

    def _setup_timer(self):
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._update_playback_ui)
        self._timer.start()

    def _update_playback_ui(self):
        if self._current_player and self._current_player.is_playing:
            pos = self._current_player.position_sec
            dur = self._active_duration()
            if dur > 0:
                self._seek_slider.setValue(int(pos / dur * 1000))
            self._lbl_pos.setText(self._fmt_time(pos))

    def _active_duration(self) -> float:
        if self._active_idx < 0 or self._active_idx >= len(self._files):
            return 0.0
        return self._files[self._active_idx]["info"]["duration_sec"]

    @staticmethod
    def _fmt_time(sec: float) -> str:
        m, s = int(sec // 60), int(sec % 60)
        return f"{m:02d}:{s:02d}"

    # ───────────────────────── File Management ──────────────────────────────

    def _open_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open Audio File", "",
            "Audio Files (*.wav *.mp3 *.flac);;All Files (*)"
        )
        for path in paths:
            self._load_file(path)

    def _load_file(self, path: str):
        try:
            audio, sr = load_audio(path)
            info = get_file_info(path, audio, sr)
            entry = {"path": path, "audio": audio, "sr": sr, "info": info}
            self._files.append(entry)
            self._add_sidebar_item(len(self._files) - 1, info)
            self._select_file(len(self._files) - 1)
        except Exception as e:
            QMessageBox.critical(self, "Error loading file", str(e))

    def _add_sidebar_item(self, idx: int, info: dict):
        # Remove stretch first
        item = self._file_list_layout.takeAt(
            self._file_list_layout.count() - 1)

        fi = FileItem(idx, info["filename"], info["duration_str"],
                      info["size_str"], active=(idx == self._active_idx))
        fi.clicked_signal.connect(self._select_file)
        self._file_list_layout.addWidget(fi)
        self._file_list_layout.addStretch()

    def _select_file(self, idx: int):
        self._active_idx = idx
        self._processed_audio = None

        # Update sidebar active state
        for i in range(self._file_list_layout.count()):
            w = self._file_list_layout.itemAt(i).widget()
            if isinstance(w, FileItem):
                w.set_active(w.idx == idx)

        entry = self._files[idx]
        info = entry["info"]
        self._update_info_cards(info)

        dur = info["duration_sec"]
        self._lbl_dur.setText(self._fmt_time(dur))

        # Load players
        self._player_before.load(entry["audio"], entry["sr"])
        self._player_after.load(entry["audio"], entry["sr"])  # same until processed

        # Visualize
        self._waveform_canvas.update_plots(entry["audio"])
        if self._chart_stack.currentIndex() == 1:
            self._refresh_spectrogram()

    def _refresh_spectrogram(self):
        if self._active_idx < 0:
            return
        entry = self._files[self._active_idx]
        self._spectrogram_canvas.update_plots(
            entry["audio"], entry["sr"], self._processed_audio
        )

    # ───────────────────────── Recording ────────────────────────────────────

    def _toggle_recording(self):
        if not self._is_recording:
            self._is_recording = True
            self._rec_btn.setText("⏹  Stop")
            self._rec_btn.setStyleSheet(f"""
                QPushButton {{
                    background: #6b21a8; color: white;
                    border: none; border-radius: 8px;
                    padding: 0 16px; font-size: 10px;
                }}
            """)
            self._recorder.start()
        else:
            self._is_recording = False
            self._rec_btn.setText("🎙  Ghi âm")
            self._rec_btn.setStyleSheet(f"""
                QPushButton {{
                    background: {RED_D}; color: white;
                    border: none; border-radius: 8px;
                    padding: 0 16px; font-size: 10px;
                }}
                QPushButton:hover {{ background: {RED_L}; }}
            """)
            audio, sr = self._recorder.stop()
            # Save to temp file
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False,
                                              prefix="recording_")
            sf.write(tmp.name, audio, sr)
            tmp.close()
            self._load_file(tmp.name)

    # ───────────────────────── Processing ───────────────────────────────────

    def _run_processing(self):
        if self._active_idx < 0:
            QMessageBox.information(self, "Thông báo", "Vui lòng mở file âm thanh trước.")
            return
        if self._worker and self._worker.isRunning():
            return

        entry = self._files[self._active_idx]
        settings = {
            "noise_suppression": self._ns_toggle.isOn(),
            "noise_strength":    self._ns_slider.value() / 100.0,
            "silence_removal":   self._sr_toggle.isOn(),
            "silence_threshold": -abs(self._sr_slider.value()),
            "voice_enhancement": self._ve_toggle.isOn(),
            "voice_level":       ["Low", "Mid", "High"][self._ve_slider.value()],
            "agc":               self._agc_toggle.isOn(),
        }

        self._process_btn.setEnabled(False)
        self._progress.show()

        self._worker = ProcessingWorker(entry["audio"], entry["sr"], settings)
        self._worker.finished.connect(self._on_processing_done)
        self._worker.error.connect(self._on_processing_error)
        self._worker.start()

    def _on_processing_done(self, result: np.ndarray):
        self._processed_audio = result
        self._progress.hide()
        self._process_btn.setEnabled(True)

        entry = self._files[self._active_idx]
        self._player_after.load(result, entry["sr"])
        self._waveform_canvas.update_plots(entry["audio"], result)
        if self._chart_stack.currentIndex() == 1:
            self._refresh_spectrogram()

    def _on_processing_error(self, msg: str):
        self._progress.hide()
        self._process_btn.setEnabled(True)
        QMessageBox.critical(self, "Processing Error", msg)

    # ───────────────────────── Playback controls ─────────────────────────────

    def _play_audio(self, which: str):
        if self._active_idx < 0:
            return
        if which == "before":
            player = self._player_before
        else:
            player = self._player_after

        if self._current_player and self._current_player is not player:
            self._current_player.stop()

        self._current_player = player
        self._player_which = which
        player.play()

    def _pause_audio(self):
        if self._current_player:
            if self._current_player.is_playing:
                self._current_player.pause()
            else:
                self._current_player.play()

    def _skip_back(self):
        if self._current_player:
            pos = max(0, self._current_player.position_sec - 10)
            self._current_player.stop()
            self._current_player.play(start_sec=pos)

    def _skip_fwd(self):
        if self._current_player:
            dur = self._active_duration()
            pos = min(dur, self._current_player.position_sec + 10)
            self._current_player.stop()
            self._current_player.play(start_sec=pos)

    def _on_seek(self, value: int):
        dur = self._active_duration()
        if dur > 0 and self._current_player:
            target = value / 1000.0 * dur
            was_playing = self._current_player.is_playing
            self._current_player.seek(target)
            self._lbl_pos.setText(self._fmt_time(target))

    # ───────────────────────── Export ────────────────────────────────────────

    def _export_file(self):
        if self._processed_audio is None:
            QMessageBox.information(self, "Thông báo",
                                    "Chưa có file đã xử lý. Hãy nhấn 'Xử Lý Âm Thanh' trước.")
            return
        entry = self._files[self._active_idx]
        path, _ = QFileDialog.getSaveFileName(
            self, "Lưu file", "", "WAV (*.wav);;MP3 (*.mp3)"
        )
        if not path:
            return
        try:
            if path.lower().endswith(".mp3"):
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                sf.write(tmp.name, self._processed_audio, entry["sr"])
                tmp.close()
                from pydub import AudioSegment
                seg = AudioSegment.from_wav(tmp.name)
                seg.export(path, format="mp3", bitrate="192k")
                os.unlink(tmp.name)
            else:
                sf.write(path, self._processed_audio, entry["sr"])
            QMessageBox.information(self, "Thành công", f"File đã được lưu:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    # ─────────────────────────────────────────────────────────────────────────
    # Expose voice enhancement slider for settings access
    # ─────────────────────────────────────────────────────────────────────────
    @property
    def _ve_slider(self):
        return self.__ve_slider

    def _build_right_panel(self) -> QWidget:
        panel = QFrame()
        panel.setFixedWidth(260)
        panel.setStyleSheet(f"background: {WHITE}; border-left: 1px solid {BORDER};")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 20, 16, 16)
        layout.setSpacing(0)

        title = QLabel("XỬ LÝ ÂM THANH")
        title.setFont(_font(8, bold=True))
        title.setStyleSheet(f"color: {TEXT2}; letter-spacing: 1px; margin-bottom: 12px;")
        layout.addWidget(title)

        # ── Noise Suppression ──
        self._ns_toggle = ToggleSwitch(True)
        self._ns_slider, ns_block = self._feature_block(
            "🔇", "Noise Suppression", self._ns_toggle,
            "Mức độ lọc", "80%", 0, 100, 80,
        )
        self._ns_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self._ns_slider))
        layout.addWidget(ns_block)
        layout.addSpacing(4)

        # ── Silence Removal ──
        self._sr_toggle = ToggleSwitch(False)
        self._sr_slider, sr_block = self._feature_block(
            "✂️", "Silence Removal", self._sr_toggle,
            "Ngưỡng im lặng", "-35dB", 0, 60, 35,
        )
        self._sr_slider.setEnabled(False)
        self._sr_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self._sr_slider))
        layout.addWidget(sr_block)
        layout.addSpacing(4)

        # ── Voice Enhancement ──
        self._ve_toggle = ToggleSwitch(True)
        self.__ve_slider, ve_block = self._feature_block(
            "🔊", "Voice Enhancement", self._ve_toggle,
            "Mức tăng cường", "Mid", 0, 2, 1,
        )
        self._ve_toggle.toggled_custom.connect(
            lambda on: self._toggle_feature(on, self.__ve_slider))
        layout.addWidget(ve_block)
        layout.addSpacing(4)

        # ── Auto Gain Control ──
        self._agc_toggle = ToggleSwitch(True)
        agc_row = self._feature_row_only("⚖️", "Auto Gain Control", self._agc_toggle)
        layout.addWidget(agc_row)

        layout.addStretch()

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setFixedHeight(4)
        self._progress.setStyleSheet(f"""
            QProgressBar {{ border: none; background: {BG}; border-radius: 2px; }}
            QProgressBar::chunk {{ background: {BLUE}; border-radius: 2px; }}
        """)
        self._progress.hide()
        layout.addWidget(self._progress)

        self._process_btn = QPushButton("✨  Xử Lý Âm Thanh")
        self._process_btn.setFixedHeight(44)
        self._process_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BLUE}; color: white;
                border: none; border-radius: 10px;
                font-size: 12px; font-weight: 600;
            }}
            QPushButton:hover {{ background: #1d4ed8; }}
            QPushButton:disabled {{ background: #93c5fd; }}
        """)
        self._process_btn.clicked.connect(self._run_processing)
        layout.addWidget(self._process_btn)

        return panel
