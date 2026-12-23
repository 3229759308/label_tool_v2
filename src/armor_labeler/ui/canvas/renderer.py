"""Pure painting renderer for images, quads/boxes, corner tags, label pills, and canvas HUD."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QPolygonF

from ...domain.exposure import exposure_gain
from ...domain.models import Annotation
from ...domain.presets import PresetRegistry, ShapeType
from ..theme import annotation_color
from .viewport import CanvasViewport


class CanvasRenderer:
    """Stateless painter drawing the image, annotations, drafts, and bottom-left HUD."""

    def render(
        self,
        painter: QPainter,
        viewport: CanvasViewport,
        pixmap: QPixmap | None,
        annotations: Sequence[Annotation],
        presets: PresetRegistry,
        selected_id: str | None,
        selected_point_idx: int | None,
        show_names: bool,
        active_preset_id: str,
        draft_points: Sequence[tuple[float, float]],
        draft_preview_box: tuple[tuple[float, float], ...] | None,
        cursor_image_pos: tuple[float, float] | None,
        exposure_ev: float = 0.0,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(painter.viewport(), QColor("#11151c"))

        if pixmap is None or pixmap.isNull():
            painter.setPen(QColor("#9aa8b8"))
            painter.drawText(
                painter.viewport(),
                Qt.AlignmentFlag.AlignCenter,
                "打开图片文件夹，在顶部选择标注预设\n\n"
                "N 新建 · 角点点击 / 方框两点或拖拽 · 滚轮缩放 · 中键 / 空格拖动画布",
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

        # Subtle image border so out-of-bounds points remain visually clear
        painter.setPen(QPen(QColor(71, 85, 105), 1, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(img_rect)

        label_font = QFont()
        label_font.setPointSize(9)
        painter.setFont(label_font)

        # Draw annotations
        for idx_ann, ann in enumerate(annotations):
            is_selected = ann.id == selected_id
            base_col = annotation_color(ann.color_id, ann.preset_id)
            pts = [viewport.image_to_widget(x, y) for x, y in ann.points]

            fill = QColor(base_col)
            fill.setAlpha(38 if is_selected else 14)
            painter.setPen(QPen(base_col, 2.5 if is_selected else 1.6))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(QPolygonF(pts))

            point_names = (
                presets.get(ann.preset_id).point_names
                if ann.preset_id in presets
                else ("LT", "LB", "RB", "RT")
            )
            for k, pt in enumerate(pts):
                active_pt = is_selected and selected_point_idx == k
                radius = 5.5 if active_pt else (4.8 if is_selected else 3.2)
                handle_col = QColor("#ffd166") if active_pt else base_col
                painter.setBrush(QBrush(handle_col))
                painter.setPen(QPen(QColor("#ffffff") if active_pt else base_col, 1.5))
                painter.drawEllipse(pt, radius, radius)
                if is_selected:
                    painter.setPen(QColor("#fff7df"))
                    painter.drawText(pt + QPointF(8.0, -7.0), f"{k}: {point_names[k]}")

            if show_names:
                tag = self._format_tag(idx_ann, ann, presets)
                top_pt = min(pts, key=lambda p: p.y()) + QPointF(0.0, -9.0)
                rect = painter.fontMetrics().boundingRect(tag).adjusted(-4, -2, 4, 2)
                rect.moveBottomLeft(top_pt.toPoint())
                painter.fillRect(rect, QColor(15, 20, 28, 210))
                painter.setPen(base_col)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tag)

        # Draw in-progress draft overlay
        self._render_draft(
            painter,
            viewport,
            presets,
            active_preset_id,
            draft_points,
            draft_preview_box,
            cursor_image_pos,
        )

        # Bottom-left canvas HUD (resolution, zoom %, coordinate space, optional offline exposure)
        hud_text = (
            f"{viewport.image_width} × {viewport.image_height}  ·  "
            f"{viewport.zoom * 100:.0f}%  ·  原图像素坐标"
        )
        if exposure_ev > 0.0:
            hud_text += f"  ·  离线曝光 +{exposure_ev:.1f} EV ({exposure_gain(exposure_ev):.1f}×)"
        painter.setPen(QColor("#c0ccd9"))
        painter.drawText(14, painter.viewport().height() - 14, hud_text)

    @staticmethod
    def _format_tag(index: int, ann: Annotation, presets: PresetRegistry) -> str:
        prefix = f"{index + 1} · "
        if ann.preset_id not in presets:
            return f"{prefix}{ann.preset_id} c{ann.class_id}/k{ann.color_id}"
        preset = presets.get(ann.preset_id)
        parts: list[str] = []
        if preset.has_selectable_color and ann.color_id < preset.num_colors:
            parts.append(preset.color_names[ann.color_id])
        if preset.shape_type == ShapeType.CORNERS and ann.class_id < preset.num_classes:
            parts.append(preset.class_names[ann.class_id])
        if not parts:
            parts.append(preset.color_names[0])
        text = prefix + " / ".join(parts)
        if ann.confidence is not None:
            text += f" {ann.confidence:.2f}"
        return text

    @staticmethod
    def _render_draft(
        painter: QPainter,
        viewport: CanvasViewport,
        presets: PresetRegistry,
        active_preset_id: str,
        draft_points: Sequence[tuple[float, float]],
        draft_preview_box: tuple[tuple[float, float], ...] | None,
        cursor_image_pos: tuple[float, float] | None,
        exposure_ev: float = 0.0,
    ) -> None:
        if not draft_points and draft_preview_box is None:
            return

        preset = presets.get(active_preset_id) if active_preset_id in presets else None
        is_corners = preset is None or preset.shape_type == ShapeType.CORNERS
        point_names = preset.point_names if preset is not None else ("LT", "LB", "RB", "RT")

        painter.setPen(QPen(QColor("#ffd166"), 2.0, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if draft_preview_box is not None:
            poly = QPolygonF([viewport.image_to_widget(x, y) for x, y in draft_preview_box])
            painter.drawPolygon(poly)

        widget_pts = [viewport.image_to_widget(x, y) for x, y in draft_points]
        if is_corners and widget_pts:
            if len(widget_pts) > 1:
                painter.drawPolyline(QPolygonF(widget_pts))
            if cursor_image_pos is not None:
                painter.drawLine(widget_pts[-1], viewport.image_to_widget(*cursor_image_pos))

        for idx, pt in enumerate(widget_pts):
            painter.setBrush(QBrush(QColor("#ffd166")))
            painter.drawEllipse(pt, 5.0, 5.0)
            tag = point_names[idx] if is_corners and idx < len(point_names) else "起点"
            painter.drawText(pt + QPointF(9.0, -9.0), tag)
