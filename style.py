"""Look of the interface: colours of the logo, white cards and few lines."""
import os

from PySide6 import QtCore, QtGui

NAVY, DEEP, TEAL, CYAN, ICE, AMBER = "#0a1c30", "#155a86", "#0e7f98", "#2fc4d6", "#8fe9f2", "#ffb347"
INK, QUIET, LINE, PAGE, FIELD = "#16212b", "#5b6873", "#e1e7ed", "#f5f7fa", "#fbfcfd"
GOOD, BAD = "#0a7d43", "#c2410c"

NOTICE = f"background: #fff6e6; color: {INK}; border: 1px solid #ffd699; border-radius: 8px; padding: 7px 10px; font-size: 12px"

SHEET = """
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", Arial; font-size: 13px; color: {INK}; }}
QMainWindow, QDialog, QMessageBox, QWidget#page {{ background: {PAGE}; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 21px; font-weight: 600; }}
QLabel#subtitle, QLabel#quiet {{ color: {QUIET}; }}
QLabel#quiet {{ font-size: 12px; }}
QLabel#heading {{ font-weight: 600; }}
QLabel#notice {{ {NOTICE} }}
QLabel#step {{ background: {DEEP}; color: white; font-weight: 700; border-radius: 12px; min-width: 24px;
    max-width: 24px; min-height: 24px; max-height: 24px; qproperty-alignment: AlignCenter; }}
QFrame#card {{ background: white; border: 1px solid {LINE}; border-radius: 12px; }}
QToolTip {{ background: {NAVY}; color: white; border: 0; padding: 6px; }}

QFrame#side {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {NAVY}, stop:1 #113f61); }}
QFrame#side QLabel {{ color: white; }}
QFrame#side QLabel#brand {{ font-size: 21px; font-weight: 800; letter-spacing: 3px; }}
QFrame#side QLabel#version {{ color: {ICE}; font-size: 11px; }}
QPushButton#nav, QPushButton#language {{ color: #d5e4ee; background: transparent; border: 0; border-radius: 8px;
    padding: 10px 12px; text-align: left; font-weight: 500; }}
QPushButton#nav:hover, QPushButton#language:hover {{ background: rgba(255, 255, 255, 22); color: white; }}
QPushButton#nav:checked {{ background: rgba(47, 196, 214, 52); color: white; font-weight: 600;
    border-left: 3px solid {AMBER}; padding-left: 9px; }}

QPushButton {{ background: white; border: 1px solid #ccd6df; border-radius: 8px; padding: 6px 13px; }}
QPushButton:hover {{ background: #eef6f9; border-color: {TEAL}; }}
QPushButton:pressed {{ background: #dceef3; }}
QPushButton:focus {{ border-color: {TEAL}; }}
QPushButton:disabled {{ color: #9aa6b0; background: #f1f4f6; border-color: {LINE}; }}
QPushButton#view {{ padding: 3px 8px; font-size: 12px; border-radius: 6px; }}
QPushButton#view:checked {{ background: {DEEP}; border-color: {DEEP}; color: white; }}
QPushButton#primary {{ background: {DEEP}; color: white; border: 1px solid {DEEP}; font-weight: 600; padding: 8px 22px; }}
QPushButton#primary:hover {{ background: {TEAL}; border-color: {TEAL}; }}
QPushButton#primary:disabled {{ background: #b9c7d2; border-color: #b9c7d2; color: white; }}

QLineEdit, QComboBox {{ background: {FIELD}; border: 1px solid #d3dce4; border-radius: 7px; padding: 5px 8px;
    selection-background-color: {TEAL}; selection-color: white; }}
QLineEdit:hover, QComboBox:hover {{ border-color: #a9bac7; }}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {TEAL}; background: white; }}
QLineEdit:disabled {{ background: #e9f6f8; color: {TEAL}; border-color: #c5e4ea; font-style: italic; }}
QComboBox::drop-down {{ border: 0; width: 24px; }}
QComboBox::down-arrow {{ image: url({icons}/down.png); width: 12px; height: 12px; }}
QComboBox:disabled {{ color: #9aa6b0; background: #f1f4f6; }}
QComboBox QAbstractItemView {{ background: white; border: 1px solid {LINE}; selection-background-color: #dff1f5;
    selection-color: {INK}; outline: 0; }}
QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #b4c2cd; border-radius: 5px; background: white; }}
QCheckBox::indicator:hover {{ border-color: {TEAL}; }}
QCheckBox::indicator:checked {{ background: {TEAL}; border-color: {TEAL}; image: url({icons}/check.png); }}

QTableWidget {{ background: white; border: 1px solid {LINE}; border-radius: 8px; gridline-color: #edf1f4;
    selection-background-color: #d3ecf2; selection-color: {INK}; }}
QTableWidget QLineEdit {{ border-radius: 0; padding: 0 3px; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: #f3f6f9; color: {QUIET}; border: 0; border-bottom: 1px solid {LINE};
    padding: 6px 5px; font-weight: 600; font-size: 12px; }}
QTableCornerButton::section {{ background: #f3f6f9; border: 0; border-bottom: 1px solid {LINE}; }}

QTabBar {{ background: transparent; }}
QTabBar::tab {{ color: {QUIET}; background: transparent; border: 0; border-bottom: 2px solid transparent;
    padding: 8px 13px; }}
QTabBar::tab:hover {{ color: {INK}; }}
QTabBar::tab:selected {{ color: {DEEP}; font-weight: 600; border-bottom: 2px solid {CYAN}; }}

QScrollArea {{ border: 0; background: transparent; }}
QScrollArea > QWidget > QWidget#clear {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: #c4d0d9; border-radius: 4px; margin: 1px; min-height: 26px; min-width: 26px; }}
QScrollBar::handle:hover {{ background: #9fb1be; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: 0;
    width: 0; height: 0; }}
QToolBar {{ background: white; border: 0; spacing: 2px; }}
QToolButton {{ background: transparent; border: 0; border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: #eaf3f6; }}
QToolButton:checked {{ background: #d3ecf2; }}
"""


def _icon(path, colour, points, width):
    """Line drawn on a transparent picture of 48 pixels."""
    image = QtGui.QImage(48, 48, QtGui.QImage.Format.Format_ARGB32)
    image.fill(0)
    p = QtGui.QPainter(image)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor(colour), width)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPolyline([QtCore.QPointF(*point) for point in points])
    p.end()
    image.save(path)


_folder = None


def apply(app):
    """Give the application the look of SPRAI, whatever the theme of the system."""
    global _folder
    if _folder is None:
        _folder = QtCore.QTemporaryDir()                  # Qt only takes the pictures of a style sheet from files
        _icon(os.path.join(_folder.path(), "down.png"), QUIET, [(10, 18), (24, 32), (38, 18)], 5)
        _icon(os.path.join(_folder.path(), "check.png"), "white", [(11, 25), (20, 34), (37, 14)], 6)
    app.setStyle("Fusion")
    palette = QtGui.QPalette(QtGui.QColor(PAGE))
    role = QtGui.QPalette.ColorRole
    for name, colour in ((role.Window, PAGE), (role.Base, "white"), (role.AlternateBase, PAGE), (role.Button, "white"),
                         (role.Text, INK), (role.WindowText, INK), (role.ButtonText, INK), (role.Highlight, TEAL),
                         (role.HighlightedText, "white"), (role.PlaceholderText, "#93a1ad")):
        palette.setColor(name, QtGui.QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(SHEET.format(icons=_folder.path().replace("\\", "/"), **{
        k: v for k, v in globals().items() if k.isupper() and k != "SHEET"}))
