"""Dark theme stylesheet for the whole application."""

QSS = """
* { font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 12px; }

QMainWindow, QDialog, QWidget { background: #1e1f24; color: #e7e9ee; }

QTabWidget::pane { border: 1px solid #33343b; border-radius: 6px; top: -1px; }
QTabBar::tab {
    background: #26272d; color: #aab2c0; padding: 7px 18px;
    border: 1px solid #33343b; border-bottom: none;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px;
}
QTabBar::tab:selected { background: #1e1f24; color: #e7e9ee;
    border-bottom: 2px solid #4f8cff; }

QDockWidget { titlebar-close-icon: none; titlebar-normal-icon: none; }
QDockWidget::title { background: #26272d; padding: 6px 10px;
    border: 1px solid #33343b; font-weight: 600; }

QToolBar { background: #232429; border-bottom: 1px solid #33343b;
    spacing: 4px; padding: 4px; }
QToolButton { background: transparent; color: #e7e9ee; padding: 5px 10px;
    border-radius: 5px; }
QToolButton:hover { background: #31323a; }
QToolButton:pressed { background: #3a3b44; }

QPushButton { background: #2f3037; color: #e7e9ee; border: 1px solid #3d3e46;
    border-radius: 5px; padding: 6px 14px; }
QPushButton:hover { background: #383942; border-color: #4f8cff; }
QPushButton:pressed { background: #2a2b32; }
QPushButton:disabled { color: #6b7280; border-color: #2f3037; }
QPushButton#primary { background: #4f8cff; color: #ffffff; border: none;
    font-weight: 600; }
QPushButton#primary:hover { background: #6ba0ff; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background: #26272d; color: #e7e9ee; border: 1px solid #3a3b42;
    border-radius: 5px; padding: 4px 7px;
    selection-background-color: #4f8cff;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus { border-color: #4f8cff; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView { background: #26272d; color: #e7e9ee;
    border: 1px solid #3a3b42; selection-background-color: #4f8cff; }

QTreeWidget, QTableWidget, QListWidget {
    background: #222328; color: #e7e9ee; border: 1px solid #33343b;
    border-radius: 6px; alternate-background-color: #26272d;
}
QTreeWidget::item, QListWidget::item { padding: 3px 4px; }
QTreeWidget::item:selected, QTableWidget::item:selected,
QListWidget::item:selected { background: #34415c; color: #ffffff; }
QHeaderView::section { background: #26272d; color: #9aa0ab; padding: 5px;
    border: none; border-bottom: 1px solid #33343b; font-weight: 600; }
QTableWidget { gridline-color: #2c2d33; }

QLabel#panelTitle { font-size: 13px; font-weight: 700; color: #e7e9ee;
    padding: 2px 0 6px 0; }
QLabel#hint { color: #8b93a3; font-size: 11px; }
QLabel#ok { color: #2dd4bf; }
QLabel#err { color: #f87171; }

QStatusBar { background: #232429; color: #aab2c0;
    border-top: 1px solid #33343b; }

QScrollBar:vertical { background: #1e1f24; width: 11px; margin: 0; }
QScrollBar::handle:vertical { background: #3a3b44; border-radius: 5px;
    min-height: 28px; }
QScrollBar::handle:vertical:hover { background: #4a4b55; }
QScrollBar:horizontal { background: #1e1f24; height: 11px; margin: 0; }
QScrollBar::handle:horizontal { background: #3a3b44; border-radius: 5px;
    min-width: 28px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }

QMenu { background: #26272d; color: #e7e9ee; border: 1px solid #3a3b42; }
QMenu::item { padding: 5px 22px; }
QMenu::item:selected { background: #34415c; }

QGroupBox { border: 1px solid #33343b; border-radius: 6px; margin-top: 10px;
    padding-top: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: #9aa0ab; }

QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #4a4b55;
    border-radius: 3px; background: #26272d; }
QCheckBox::indicator:checked { background: #4f8cff; border-color: #4f8cff; }

QSplitter::handle { background: #33343b; }
QToolTip { background: #2f3037; color: #e7e9ee; border: 1px solid #4f8cff;
    padding: 4px 6px; }
"""


def apply(app):
    app.setStyleSheet(QSS)
