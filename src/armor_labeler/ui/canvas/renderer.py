"""Pure painting renderer for images, quads/boxes, corner tags, and creation drafts."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QPolygonF

from ...domain.models import Annotation
from ...domain.presets import PresetRegistry
from ..theme import CORNER_COLORS, annotation_color
from .viewport import CanvasViewport


class CanvasRenderer:
    """Stateless painter drawing the image, annotations, and active tool overlay."""

    def render(
        self,
        painter: QPainter,
        viewport: CanvasViewport,
        pixmap: QPixmap | None,
        annotations: Sequence[Annotation],
        presets: PresetRegistry,
        selected_id: str | None,
        selected_point_idx: int | None,
        draft_points: Sequence[tuple[float, float]],
        draft_preview_box: tuple[tuple[float, float], ...] | None,
        cursor_image_pos: tuple[float, float] | None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(painter.viewport(), QColor(24, 28, 36))

        if pixmap is None or pixmap.isNull():
            painter.setPen(QColor(148, 163, 184))
            painter.drawText(
                painter.viewport(),
                Qt.AlignmentFlag.AlignCenter,
                "打开图片目录开始标注 (Ctrl+O)",
            )
            return

        # Draw image rect
        top_left = viewport.image_to_widget(0.0, 0.0)
        img_rect = QRectF(
            top_left.x(),
            top_left.y(),
            viewport.image_width * viewport.zoom,
            viewport.image_height * viewport.zoom,
        )
        painter.drawPixmap(img_rect, pixmap, QRectF(pixmap.rect()))

        # Subtle image boundary border so out-of-bounds points remain visually clear
        painter.setPen(QPen(QColor(71, 85, 105), 1, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(img_rect)

        label_font = QFont()
        label_font.setPointSize(9)
        painter.setFont(label_font)

        # Draw saved annotations
        for ann in annotations:
            is_selected = ann.id == selected_id
            base_col = annotation_color(ann.color_id)
            poly = QPolygonF([viewport.image_to_widget(x, y) for x, y in ann.points])

            fill = QColor(base_col)
            fill.setAlpha(55 if is_selected else 22)
            pen_width = 2.5 if is_selected else 1.8
            painter.setPen(QPen(base_col, pen_width))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(poly)

            # Corner handles and point names
            point_names = (
                presets.get(ann.preset_id).point_names
                if ann.preset_id in presets
                else ("LT", "LB", "RB", "RT")
            )
            for idx, (x, y) in enumerate(ann.points):
                pt = viewport.image_to_widget(x, y)
                active_pt = is_selected and selected_point_idx == idx
                radius = 6.0 if active_pt else (4.8 if is_selected else 3.5)
                col = CORNER_COLORS[idx % len(CORNER_COLORS)]
                painter.setPen(QPen(QColor(255, 255, 255) if active_pt else col, 1.5))
                painter.setBrush(QBrush(col))
                painter.drawEllipse(pt, radius, radius)
                if is_selected:
                    painter.setPen(QColor(248, 250, 252))
                    painter.drawText(pt + QPointF(6.0, -5.0), point_names[idx])

            # Compact tag above top-left corner
            tag = self._format_tag(ann, presets)
            anchor = poly[0]
            painter.setPen(base_col)
            painter.drawText(anchor + QPointF(0.0, -8.0), tag)

        # Draw in-progress draft overlay
        self._render_draft(painter, viewport, draft_points, draft_preview_box, cursor_image_pos)

    @staticmethod
    def _format_tag(ann: Annotation, presets: PresetRegistry) -> str:
        if ann.preset_id not in presets:
            return f"{ann.preset_id} c{ann.class_id}/k{ann.color_id}"
        preset = presets.get(ann.preset_id)
        parts: list[str] = []
        if preset.has_selectable_color and ann.color_id < preset.num_colors:
            parts.append(preset.color_names[ann.color_id])
        if preset.has_selectable_class and ann.class_id < preset.num_classes:
            parts.append(preset.class_names[ann.class_id])
        if not parts:
            parts.append(preset.class_names[0])
        if ann.confidence is not None:
            parts.append(f"{ann.confidence:.2f}")
        return " ".join(parts)

    @staticmethod
    def _render_draft(
        painter: QPainter,
        viewport: CanvasViewport,
        draft_points: Sequence[tuple[float, float]],
        draft_preview_box: tuple[tuple[float, float], ...] | None,
        cursor_image_pos: tuple[float, float] | None,
    ) -> None:
        pen = QPen(QColor(56, 189, 248), 2.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if draft_preview_box is not None:
            poly = QPolygonF([viewport.image_to_widget(x, y) for x, y in draft_preview_box])
            painter.drawPolygon(poly)
            return

        if not draft_points:
            return

        widget_pts = [viewport.image_to_widget(x, y) for x, y in draft_points]
        for idx in range(len(widget_pts) - 1):
            painter.drawLine(widget_pts[idx], widget_pts[idx + 1])
        if cursor_image_pos is not None:
            painter.drawLine(widget_pts[-1], viewport.image_to_widget(*cursor_image_pos))
        for idx, pt in enumerate(widget_pts):
            col = CORNER_COLORS[idx % len(CORNER_COLORS)]
            painter.setBrush(QBrush(col))
            painter.drawEllipse(pt, 5.0, 5.0)
