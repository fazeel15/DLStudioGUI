#!/usr/bin/env python3
"""Medical Model Studio — launch the GUI.

Usage:
    python main.py
"""
import sys

from PySide6.QtWidgets import QApplication

from mms import theme
from mms.window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Medical Model Studio")
    app.setOrganizationName("MedicalModelStudio")
    theme.apply(app)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
