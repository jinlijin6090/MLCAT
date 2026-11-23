"""
theme.py — flat light/dark theme for the mlcat desktop app.

A single QSS template is rendered with one of two colour palettes. The sidebar
is intentionally a deep navy in both modes for a consistent, branded look
(VS Code / Slack style). Apply with ``apply_theme(app, "dark")``.
"""
from __future__ import annotations

from PySide6 import QtGui, QtCore


# ── palettes ──────────────────────────────────────────────────────────────────
LIGHT = {
    "bg":            "#eef1f6",
    "surface":       "#ffffff",
    "surface_alt":   "#f4f7fb",
    "surface_hover": "#eaf0fb",
    "border":        "#d6dce6",
    "border_strong": "#c2cad8",
    "text":          "#1b2330",
    "text_dim":      "#5d6b85",
    "accent":        "#2f6fed",
    "accent_hover":  "#225fd6",
    "accent_press":  "#1b4fb8",
    "accent_soft":   "#e4edff",
    "accent_fg":     "#ffffff",
    "sidebar_bg":    "#1d2536",
    "sidebar_text":  "#aab3c5",
    "sidebar_hover": "#28304330",
    "sidebar_sel":   "#2f6fed",
    "sidebar_seltx": "#ffffff",
    "header_bg":     "#ffffff",
    "chip_bg":       "#eef2f9",
    "danger":        "#e5484d",
    "success":       "#2fa86a",
    "warning":       "#d9930a",
}

DARK = {
    "bg":            "#15171d",
    "surface":       "#1e2128",
    "surface_alt":   "#242833",
    "surface_hover": "#2b3140",
    "border":        "#2e333e",
    "border_strong": "#3a4150",
    "text":          "#e6e9f0",
    "text_dim":      "#98a2b6",
    "accent":        "#4f8cff",
    "accent_hover":  "#629aff",
    "accent_press":  "#3f7ce8",
    "accent_soft":   "#1f2c47",
    "accent_fg":     "#ffffff",
    "sidebar_bg":    "#0f1115",
    "sidebar_text":  "#929cb0",
    "sidebar_hover": "#1b1f28",
    "sidebar_sel":   "#4f8cff",
    "sidebar_seltx": "#ffffff",
    "header_bg":     "#1b1e25",
    "chip_bg":       "#262b36",
    "danger":        "#ff5d62",
    "success":       "#3ec07e",
    "warning":       "#e6a52b",
}


_QSS = """
* { font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 10pt; }

QMainWindow, QWidget#RootWidget { background: @bg@; }
QWidget { color: @text@; }

/* ── content surfaces ── */
QWidget#PageBody { background: @bg@; }
QStackedWidget > QWidget { background: @bg@; }

/* ── header bar ── */
QWidget#HeaderBar { background: @header_bg@; border-bottom: 1px solid @border@; }
QLabel#AppTitle { font-size: 13pt; font-weight: 700; color: @text@; }
QLabel#AppSubtitle { color: @text_dim@; font-size: 9pt; }
QLabel#Chip {
    background: @chip_bg@; color: @text_dim@; border: 1px solid @border@;
    border-radius: 11px; padding: 3px 10px; font-size: 9pt;
}

/* ── sidebar ── */
QWidget#NavPanel { background: @sidebar_bg@; }
QListWidget#NavSidebar {
    background: @sidebar_bg@; border: none; outline: 0; padding: 10px 8px;
}
QListWidget#NavSidebar::item {
    color: @sidebar_text@; border-radius: 9px; padding: 10px 12px; margin: 3px 2px;
}
QListWidget#NavSidebar::item:hover { background: @sidebar_hover@; color: #e7ebf3; }
QListWidget#NavSidebar::item:selected { background: @sidebar_sel@; color: @sidebar_seltx@; }
QLabel#NavBrand { color: #ffffff; font-size: 13pt; font-weight: 800; padding: 6px 10px 2px 10px; }
QLabel#NavBrandSub { color: @sidebar_text@; font-size: 8pt; padding: 0 10px 14px 10px; }
QLabel#NavFooter { color: #6b7588; font-size: 8pt; padding: 8px 10px; }

/* ── group boxes ── */
QGroupBox {
    background: @surface@; border: 1px solid @border@; border-radius: 12px;
    margin-top: 14px; padding: 14px 12px 12px 12px; font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left; left: 12px;
    padding: 0 5px; color: @text_dim@; font-weight: 700;
}

/* ── labels ── */
QLabel#Hint { color: @text_dim@; }

/* ── buttons ── */
QPushButton {
    background: @surface@; color: @text@; border: 1px solid @border_strong@;
    border-radius: 8px; padding: 7px 14px; font-weight: 600;
}
QPushButton:hover { background: @surface_hover@; border-color: @accent@; }
QPushButton:pressed { background: @accent_soft@; }
QPushButton:disabled { color: @text_dim@; background: @surface_alt@; border-color: @border@; }
QPushButton#Primary {
    background: @accent@; color: @accent_fg@; border: 1px solid @accent@;
}
QPushButton#Primary:hover { background: @accent_hover@; border-color: @accent_hover@; }
QPushButton#Primary:pressed { background: @accent_press@; }
QPushButton#Primary:disabled { background: @border_strong@; border-color: @border_strong@; color: @surface@; }
QPushButton#IconBtn { background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 6px 8px; font-size: 13pt; }
QPushButton#IconBtn:hover { background: @surface_hover@; border-color: @border@; }

/* ── inputs ── */
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: @surface@; color: @text@; border: 1px solid @border_strong@;
    border-radius: 8px; padding: 6px 9px; selection-background-color: @accent@;
    selection-color: #fff;
}
QPlainTextEdit, QTextEdit { padding: 8px; }
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid @accent@;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: @text_dim@; background: @surface_alt@;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow { image: none; border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid @text_dim@; margin-right: 8px; }
QComboBox QAbstractItemView {
    background: @surface@; color: @text@; border: 1px solid @border_strong@;
    border-radius: 8px; selection-background-color: @accent@; selection-color: #fff; outline: 0;
}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { width: 16px; border: none; }
QCheckBox, QRadioButton { spacing: 7px; }
QCheckBox::indicator, QRadioButton::indicator { width: 16px; height: 16px; }
QCheckBox::indicator { border: 1px solid @border_strong@; border-radius: 4px; background: @surface@; }
QCheckBox::indicator:checked { background: @accent@; border-color: @accent@; image: none; }
QRadioButton::indicator { border: 1px solid @border_strong@; border-radius: 8px; background: @surface@; }
QRadioButton::indicator:checked { background: @accent@; border-color: @accent@; }

/* ── tabs (used inside the Surface page) ── */
QTabWidget::pane { border: 1px solid @border@; border-radius: 10px; top: -1px; background: @surface@; }
QTabBar { qproperty-drawBase: 0; }
QTabBar::tab {
    background: transparent; color: @text_dim@; padding: 8px 14px; margin-right: 2px;
    border: none; border-bottom: 2px solid transparent; font-weight: 600;
}
QTabBar::tab:hover { color: @text@; }
QTabBar::tab:selected { color: @accent@; border-bottom: 2px solid @accent@; }

/* ── tables ── */
QTableWidget, QTableView {
    background: @surface@; alternate-background-color: @surface_alt@;
    gridline-color: @border@; border: 1px solid @border@; border-radius: 10px;
    selection-background-color: @accent_soft@; selection-color: @text@;
}
QTableWidget::item, QTableView::item { padding: 4px 6px; }
QHeaderView::section {
    background: @surface_alt@; color: @text_dim@; padding: 7px 8px; border: none;
    border-bottom: 1px solid @border_strong@; font-weight: 700;
}
QTableCornerButton::section { background: @surface_alt@; border: none; }

/* ── progress ── */
QProgressBar {
    background: @surface_alt@; border: 1px solid @border@; border-radius: 8px;
    text-align: center; color: @text_dim@; height: 16px;
}
QProgressBar::chunk { background: @accent@; border-radius: 7px; }

/* ── status bar ── */
QStatusBar { background: @header_bg@; border-top: 1px solid @border@; color: @text_dim@; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: @text_dim@; }

/* ── menus ── */
QMenuBar { background: @header_bg@; color: @text@; border-bottom: 1px solid @border@; }
QMenuBar::item { padding: 6px 11px; background: transparent; }
QMenuBar::item:selected { background: @surface_hover@; border-radius: 6px; }
QMenu { background: @surface@; color: @text@; border: 1px solid @border_strong@; border-radius: 8px; padding: 5px; }
QMenu::item { padding: 6px 22px 6px 16px; border-radius: 6px; }
QMenu::item:selected { background: @accent@; color: #fff; }
QMenu::separator { height: 1px; background: @border@; margin: 5px 8px; }

/* ── scrollbars ── */
QScrollBar:vertical { background: transparent; width: 11px; margin: 2px; }
QScrollBar::handle:vertical { background: @border_strong@; border-radius: 5px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: @text_dim@; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 2px; }
QScrollBar::handle:horizontal { background: @border_strong@; border-radius: 5px; min-width: 28px; }
QScrollBar::handle:horizontal:hover { background: @text_dim@; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

/* ── tooltips ── */
QToolTip { background: @sidebar_bg@; color: #fff; border: none; border-radius: 6px; padding: 5px 8px; }

/* ── splitter (draggable dividers between panels) ── */
QSplitter::handle { background: @border_strong@; }
QSplitter::handle:horizontal { width: 6px; margin: 3px 1px; border-radius: 3px; }
QSplitter::handle:vertical { height: 6px; margin: 1px 3px; border-radius: 3px; }
QSplitter::handle:hover { background: @accent@; }
QSplitter::handle:pressed { background: @accent_press@; }
"""


def build_qss(palette: dict) -> str:
    qss = _QSS
    for k, v in palette.items():
        qss = qss.replace(f"@{k}@", v)
    return qss


def palette_for(mode: str) -> dict:
    return DARK if str(mode).lower() == "dark" else LIGHT


def apply_theme(app, mode: str = "light") -> None:
    """Apply the light/dark QSS + a matching QPalette to the QApplication."""
    pal = palette_for(mode)
    app.setStyle("Fusion")
    qpal = QtGui.QPalette()
    C = QtGui.QColor
    qpal.setColor(QtGui.QPalette.Window, C(pal["bg"]))
    qpal.setColor(QtGui.QPalette.Base, C(pal["surface"]))
    qpal.setColor(QtGui.QPalette.AlternateBase, C(pal["surface_alt"]))
    qpal.setColor(QtGui.QPalette.Text, C(pal["text"]))
    qpal.setColor(QtGui.QPalette.WindowText, C(pal["text"]))
    qpal.setColor(QtGui.QPalette.Button, C(pal["surface"]))
    qpal.setColor(QtGui.QPalette.ButtonText, C(pal["text"]))
    qpal.setColor(QtGui.QPalette.Highlight, C(pal["accent"]))
    qpal.setColor(QtGui.QPalette.HighlightedText, C(pal["accent_fg"]))
    qpal.setColor(QtGui.QPalette.ToolTipBase, C(pal["sidebar_bg"]))
    qpal.setColor(QtGui.QPalette.ToolTipText, C("#ffffff"))
    qpal.setColor(QtGui.QPalette.PlaceholderText, C(pal["text_dim"]))
    qpal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, C(pal["text_dim"]))
    app.setPalette(qpal)
    app.setStyleSheet(build_qss(pal))


def app_icon() -> QtGui.QIcon:
    """The mlcat application icon (mlcat/app/assets/icon.ico)."""
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.ico")
    if os.path.exists(p):
        return QtGui.QIcon(p)
    pn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
    return QtGui.QIcon(pn) if os.path.exists(pn) else QtGui.QIcon()


def make_nav_icon(glyph: str, bg: str, fg: str = "#ffffff", size: int = 26) -> QtGui.QIcon:
    """Render a rounded square badge with a centred glyph as a QIcon."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
    p.setBrush(QtGui.QColor(bg))
    p.setPen(QtCore.Qt.NoPen)
    p.drawRoundedRect(0, 0, size, size, 7, 7)
    p.setPen(QtGui.QColor(fg))
    f = p.font(); f.setPointSizeF(size * 0.5); f.setBold(True); p.setFont(f)
    p.drawText(pm.rect(), QtCore.Qt.AlignCenter, glyph)
    p.end()
    return QtGui.QIcon(pm)


# ── per-feature vector logos ────────────────────────────────────────────────────
# Each feature page draws its own crisp motif on a gradient badge (rendered at 4x
# for clean anti-aliasing, then tagged hi-DPI), instead of a single glyph char.

def _draw_surface(p, S, fg):
    """Stacked crystal layers — the surface slab."""
    p.setPen(QtCore.Qt.NoPen)
    rad = S * 0.072
    xs = (0.30, 0.50, 0.70)
    for j, yf in enumerate((0.38, 0.56, 0.74)):
        col = QtGui.QColor(fg); col.setAlpha(255 if j == 0 else 150 - 30 * (j - 1))
        p.setBrush(col)
        off = 0.0 if j % 2 == 0 else 0.10
        for xf in xs:
            p.drawEllipse(QtCore.QPointF(S * (xf + off - (0.05 if off else 0)),
                                         S * yf), rad, rad)


def _draw_dataset(p, S, fg):
    """A benchmark bar chart on a baseline — the dataset/metrics page."""
    p.setPen(QtCore.Qt.NoPen)
    base = QtGui.QColor(fg); base.setAlpha(150); p.setBrush(base)
    p.drawRoundedRect(QtCore.QRectF(S * 0.22, S * 0.72, S * 0.56, S * 0.055),
                      S * 0.02, S * 0.02)
    p.setBrush(QtGui.QColor(fg))
    w = S * 0.13
    for xf, top in ((0.26, 0.42), (0.435, 0.28), (0.61, 0.52)):
        p.drawRoundedRect(QtCore.QRectF(S * xf, S * top, w, S * 0.72 - S * top),
                          S * 0.025, S * 0.025)


_FEATURE_MOTIFS = {
    "surface": _draw_surface,
    "dataset": _draw_dataset,
}


def make_feature_icon(kind: str, bg: str, fg: str = "#ffffff", size: int = 26) -> QtGui.QIcon:
    """A rounded gradient badge carrying a crisp vector motif for a feature page.

    ``kind`` is one of surface / dataset. Unknown kinds yield a plain badge.
    Rendered at 4x and tagged hi-DPI for sharp edges at any zoom.
    """
    ratio = 4
    S = size * ratio
    pm = QtGui.QPixmap(S, S)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    base = QtGui.QColor(bg)
    grad = QtGui.QLinearGradient(0, 0, 0, S)
    grad.setColorAt(0.0, base.lighter(122))
    grad.setColorAt(1.0, base.darker(118))
    p.setBrush(QtGui.QBrush(grad)); p.setPen(QtCore.Qt.NoPen)
    r = S * 0.27
    p.drawRoundedRect(0, 0, S, S, r, r)
    motif = _FEATURE_MOTIFS.get(kind)
    if motif:
        motif(p, S, fg)
    p.end()
    pm.setDevicePixelRatio(ratio)
    return QtGui.QIcon(pm)
