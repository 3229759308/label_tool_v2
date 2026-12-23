"""Visual palette and rendering colors for annotations and review badges."""

from __future__ import annotations

from PySide6.QtGui import QColor

from ..domain.models import ReviewStatus

# Palette indexed by color_id (Blue, Red, Gray/Dark/White, Purple, fallback Cyan)
COLOR_PALETTE: tuple[QColor, ...] = (
    QColor(56, 189, 248),  # 0: Blue
    QColor(248, 113, 113),  # 1: Red
    QColor(203, 213, 225),  # 2: Dark / White
    QColor(192, 132, 252),  # 3: Purple / Mixed
)

CORNER_COLORS: tuple[QColor, ...] = (
    QColor(249, 115, 22),  # LT: Orange
    QColor(34, 197, 94),  # LB: Green
    QColor(234, 179, 8),  # RB: Yellow
    QColor(239, 68, 68),  # RT: Red
)

STATUS_BADGES: dict[ReviewStatus, tuple[str, QColor]] = {
    ReviewStatus.UNSAVED: ("○ 未保存", QColor(148, 163, 184)),
    ReviewStatus.PENDING: ("● 待复核", QColor(245, 158, 11)),
    ReviewStatus.REVIEWED: ("✓ 已复核", QColor(34, 197, 94)),
    ReviewStatus.CORRUPT: ("✕ 损坏", QColor(239, 68, 68)),
}


def annotation_color(color_id: int) -> QColor:
    if 0 <= color_id < len(COLOR_PALETTE):
        return COLOR_PALETTE[color_id]
    return QColor(45, 212, 191)
