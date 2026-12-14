"""Starts the image filtering and restoration GUI (used by PyInstaller to build the .exe)."""
import sys

from PySide6.QtWidgets import QApplication

from FinalProject.main_window import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
