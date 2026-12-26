"""Тёмная тема VertCut и общие константы интерфейса."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase

# Палитра
BG = "#090C12"
BG_DEEP = "#06080D"
PANEL = "#111622"
PANEL_ALT = "#161D2C"
PANEL_HOVER = "#1C2538"
BORDER = "#232D42"
BORDER_SOFT = "#1B2436"
TEXT = "#F2F5FB"
MUTED = "#8A97B0"
DIM = "#5E6B82"
ACCENT = "#FFE04A"
ACCENT_DEEP = "#E5C328"
ACCENT_TEXT = "#141821"
PINK = "#FF6B9A"
VOICE = "#D95B91"
VOICE_DEEP = "#8C315F"
MUSIC = "#39B994"
MUSIC_DEEP = "#1B6F63"
VIDEO = "#3F63E8"
VIDEO_DEEP = "#243B91"
VIDEO_ACTIVE = "#5C83FF"
DANGER = "#FF6474"
OK = "#49D6A2"

FONT_FAMILY = "Segoe UI"
DISPLAY_FAMILY = "Segoe UI"

QSS = f"""
* {{
    font-family: "{FONT_FAMILY}", "Montserrat", sans-serif;
    color: {TEXT};
    outline: none;
}}
QMainWindow, QWidget#root, QWidget#centralRoot {{ background: {BG}; }}
QWidget {{ font-size: 13px; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#dim {{ color: {DIM}; font-size: 11px; }}
QLabel#sectionTitle {{
    color: {MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1.6px;
}}
QLabel#brandTitle {{ font-size: 20px; font-weight: 900; color: {TEXT}; }}
QLabel#brandBadge {{
    color: {ACCENT_TEXT}; background: {ACCENT}; border-radius: 6px;
    font-size: 9px; font-weight: 900; padding: 3px 7px; letter-spacing: 0.8px;
}}
QLabel#previewHeading {{ font-size: 12px; font-weight: 800; letter-spacing: 1.3px; color: {MUTED}; }}
QLabel#hint {{
    color: {MUTED}; font-size: 11px; line-height: 145%;
}}
QFrame#panel {{
    background: {PANEL}; border: 1px solid {BORDER_SOFT}; border-radius: 16px;
}}
QFrame#card {{
    background: {PANEL_ALT}; border: 1px solid {BORDER_SOFT}; border-radius: 12px;
}}
QFrame#separator {{ background: {BORDER_SOFT}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#vline {{ background: {BORDER_SOFT}; max-width: 1px; min-width: 1px; border: none; }}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG_DEEP}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 7px 9px; selection-background-color: {ACCENT}; selection-color: {ACCENT_TEXT};
}}
QLineEdit:hover, QDoubleSpinBox:hover, QSpinBox:hover, QComboBox:hover {{ border-color: #34415B; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QDoubleSpinBox::up-button, QSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::down-button {{ width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER}; selection-background-color: #2A3650; }}
QPushButton {{
    background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 8px 12px; font-weight: 600;
}}
QPushButton:hover {{ background: {PANEL_HOVER}; border-color: #34415B; }}
QPushButton:pressed {{ background: #0D111B; }}
QPushButton:disabled {{ color: #59657B; background: #101521; border-color: #1B2334; }}
QPushButton#primary {{
    background: {ACCENT}; color: {ACCENT_TEXT}; border: none; font-weight: 900; padding: 10px 18px;
}}
QPushButton#primary:hover {{ background: #FFF07D; }}
QPushButton#primary:pressed {{ background: {ACCENT_DEEP}; }}
QPushButton#primary:disabled {{ background: #3B3A2A; color: #8E875E; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; color: {MUTED}; font-weight: 600; }}
QPushButton#ghost:hover {{ background: {PANEL_ALT}; color: {TEXT}; border-color: {BORDER_SOFT}; }}
QPushButton#ai {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #FFE04A, stop:0.55 #FFBD59, stop:1 #FF7D9E);
    color: #17131B; border: none; font-weight: 900; padding: 10px 12px;
}}
QPushButton#ai:hover {{ background: #FFEA7A; }}
QPushButton#ai:pressed {{ background: {ACCENT_DEEP}; }}
QPushButton#record {{ background: #2A1723; color: #FFB7CF; border: 1px solid #5B2A42; font-weight: 700; }}
QPushButton#record:hover {{ background: #3A1D2F; border-color: {PINK}; }}
QPushButton#record[recording="true"] {{ background: {PINK}; color: #1D0E16; border-color: {PINK}; }}
QPushButton#softAccent {{ background: #2B2717; color: {ACCENT}; border: 1px solid #4C4320; }}
QPushButton#softAccent:hover {{ background: #383219; }}
QPushButton#danger {{ background: #2A151B; color: #FFB3BE; border: 1px solid #522630; }}
QPushButton#danger:hover {{ background: #3D1C25; border-color: {DANGER}; }}
QPushButton#tiny {{ padding: 5px 8px; font-size: 11px; border-radius: 7px; }}
QPushButton#modeButton {{ background: transparent; color: {MUTED}; border: 1px solid transparent; border-radius: 8px; padding: 6px 11px; font-size: 12px; }}
QPushButton#modeButton:hover {{ color: {TEXT}; background: {PANEL_ALT}; }}
QPushButton#modeButton:checked {{ background: {ACCENT}; color: {ACCENT_TEXT}; font-weight: 800; }}
QPushButton#tool {{
    background: {PANEL_ALT}; border: 1px solid {BORDER_SOFT}; border-radius: 8px;
    padding: 6px 10px; color: #D8DFED; font-size: 12px; font-weight: 600;
}}
QPushButton#tool:hover {{ background: {PANEL_HOVER}; border-color: #34415B; color: white; }}
QPushButton#tool:disabled {{ color: #526078; background: #0F1420; border-color: #181F2E; }}
QPushButton#icon {{
    background: {PANEL_ALT}; border: 1px solid {BORDER_SOFT}; border-radius: 10px;
    padding: 0; font-size: 17px; font-weight: 800; min-width: 36px; max-width: 36px; min-height: 36px; max-height: 36px;
}}
QPushButton#icon:hover {{ background: {PANEL_HOVER}; }}
QPushButton#play {{
    background: {ACCENT}; color: {ACCENT_TEXT}; border: none; border-radius: 20px;
    min-width: 40px; max-width: 40px; min-height: 40px; max-height: 40px;
    font-size: 15px; font-weight: 900; padding: 0;
}}
QPushButton#play:hover {{ background: #FFF07D; }}
QCheckBox {{ spacing: 8px; color: {TEXT}; font-weight: 600; }}
QCheckBox::indicator {{
    width: 17px; height: 17px; border-radius: 5px; border: 1px solid #3A4760; background: {BG_DEEP};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: none; }}
QCheckBox#switch::indicator {{ width: 34px; height: 18px; border-radius: 9px; background: #222B3E; border: 1px solid #354158; }}
QCheckBox#switch::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: #222B3C; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; background: {TEXT}; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2C3850; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 0 2px; }}
QScrollBar::handle:horizontal {{ background: #2C3850; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QProgressBar {{ background: {BG_DEEP}; border: 1px solid {BORDER_SOFT}; border-radius: 5px; height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QToolTip {{ background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER}; padding: 5px 7px; }}
QDialog {{ background: {BG}; }}
QDialog QLabel#dialogTitle {{ font-size: 20px; font-weight: 900; }}
QDialog QLabel#dialogSubtitle {{ color: {MUTED}; font-size: 12px; }}
QListWidget {{ background: {BG_DEEP}; border: 1px solid {BORDER}; border-radius: 10px; padding: 5px; }}
QListWidget::item {{ padding: 7px 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: #2A3650; }}
QMenu {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 7px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: #2A3650; }}
QMenu::separator {{ background: {BORDER}; height: 1px; margin: 4px 8px; }}
QMessageBox {{ background: {PANEL}; }}
"""


def apply_theme(app) -> None:
    """Установить палитру, шрифт и QSS."""
    app.setStyleSheet(QSS)
    families = set(QFontDatabase.families())
    for candidate in ("Segoe UI", "Inter", "Arial"):
        if candidate in families:
            font = QFont(candidate, 10)
            app.setFont(font)
            break


def rgba(hex_color: str, alpha: float = 1.0) -> QColor:
    color = QColor(hex_color)
    color.setAlphaF(max(0.0, min(1.0, alpha)))
    return color
