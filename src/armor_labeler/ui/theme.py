"""Visual palette, dark Fusion stylesheet, and badge colors matching legacy ergonomic styling."""

from __future__ import annotations

from PySide6.QtGui import QColor

from ..domain.models import ReviewStatus

# Palette indexed by color_id (Blue, Red, White/Dark, Purple, fallback Cyan)
COLOR_PALETTE: tuple[QColor, ...] = (
    QColor("#58a6ff"),  # 0: Blue
    QColor("#ff6478"),  # 1: Red
    QColor("#f4f4f5"),  # 2: Dark / White
    QColor("#bd8bfa"),  # 3: Purple / Mixed
)

SINGLE_TARGET_COLOR = QColor("#62cfac")

CORNER_COLORS: tuple[QColor, ...] = (
    QColor("#f97316"),  # 0: Orange (LT)
    QColor("#22c55e"),  # 1: Green (LB)
    QColor("#eab308"),  # 2: Yellow (RB)
    QColor("#ef4444"),  # 3: Red (RT)
    QColor("#38bdf8"),  # 4: Sky
    QColor("#a855f7"),  # 5: Purple
    QColor("#ec4899"),  # 6: Pink
    QColor("#14b8a6"),  # 7: Teal
)

STATUS_BADGES: dict[ReviewStatus, tuple[str, QColor]] = {
    ReviewStatus.UNSAVED: ("○", QColor("#dce3ed")),
    ReviewStatus.PENDING: ("●", QColor("#f59e0b")),
    ReviewStatus.REVIEWED: ("✓", QColor("#62cfac")),
    ReviewStatus.CORRUPT: ("!", QColor("#ffad66")),
}

DARK_STYLESHEET = """
QMainWindow, QWidget { background: #202833; color: #e0e6ee; }
QToolBar { spacing: 7px; padding: 6px; border-bottom: 1px solid #3a4656; }
QGroupBox { border: 1px solid #394759; border-radius: 5px; margin-top: 8px; padding-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9fb4c9; }
QPushButton, QComboBox, QLineEdit, QDoubleSpinBox {
    padding: 5px 7px; background: #2b3747; border: 1px solid #435166; border-radius: 4px;
}
QPushButton:hover { background: #3a4b62; }
QPushButton:disabled { color: #637285; }
QListView, QListWidget, QPlainTextEdit, QTableWidget {
    background: #18212c; border: 1px solid #394759;
}
QListView::item, QListWidget::item { padding: 6px; }
QListView::item:selected, QListWidget::item:selected { background: #344d6c; }
QHeaderView::section { background: #2b3747; padding: 4px; border: none; }
QSlider::groove:horizontal {
    height: 6px; background: #18212c; border: 1px solid #394759; border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #58a6ff; border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 12px; margin: -4px 0; background: #e0e6ee; border: 1px solid #58a6ff; border-radius: 6px;
}
QToolTip { background: #29384c; color: white; }
QStatusBar { color: #b6c8da; }
"""


def annotation_color(color_id: int, preset_id: str = "") -> QColor:
    if preset_id == "bbox_single":
        return SINGLE_TARGET_COLOR
    if 0 <= color_id < len(COLOR_PALETTE):
        return COLOR_PALETTE[color_id]
    return QColor("#2dd4bf")
