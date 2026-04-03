"""
Trợ Lý Âm Thanh - Audio Assistant
Entry point

Install dependencies first:
    pip install PyQt5 soundfile sounddevice pydub numpy scipy matplotlib
    # On Linux also: sudo apt-get install python3-pyqt5 portaudio19-dev libsndfile1
"""

import sys
import os

# Ensure HiDPI support
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontDatabase

from main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    # Load Google Fonts fallback — use bundled system fonts if unavailable
    QFontDatabase.addApplicationFont("")  # placeholder
    app.setFont(QFont("Segoe UI", 10))

    app.setApplicationName("Trợ Lý Âm Thanh")
    app.setOrganizationName("AudioAssistant")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
