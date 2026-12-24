"""Pure painting renderer for images, 4-color corners, warnings, crosshair, loupe, and canvas HUD."""

from __future__ import annotations

import math
from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QPolygonF

from ...domain.exposure import exposure_gain
from ...domain.geometry import validate_quad_geometry
from ...domain.models import Annotation
from ...domain.presets import PresetRegistry, ShapeType
from ..theme import CORNER_COLORS, annotation_color
from .viewport import CanvasViewport

_LOUPE_SIZE = 220.0
_LOUPE_DEFAULT_ZOOM = 10.0
_LOUPE_OFFSET = 24.0
_LOUPE_MARGIN = 12.0


class CanvasRenderer:
    """Stateless painter drawing the image, annotations, drafts, crosshair, loupe, and HUD."""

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
        exposure_highlight_protect: bool = True,
        show_loupe: bool = False,
        loupe_zoom: float = _LOUPE_DEFAULT_ZOOM,
        precision_aim: bool = False,
        cursor_widget_pos: QPointF | None = None,
        raw_pixmap: QPixmap | None = None,
        loupe_raw_preview: bool = False,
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
            preset = presets.get(ann.preset_id) if ann.preset_id in presets else None
            is_corners = preset is None or preset.shape_type == ShapeType.CORNERS
            quad_issues = validate_quad_geometry(ann.points) if is_corners else ()
            has_issue = bool(quad_issues)

            fill = QColor("#ff4d4f") if has_issue else QColor(base_col)
            fill.setAlpha(46 if has_issue else (38 if is_selected else 14))
            outline_col = QColor("#ff4d4f") if has_issue else base_col
            outline_style = Qt.PenStyle.DashLine if has_issue else Qt.PenStyle.SolidLine
            painter.setPen(
                QPen(outline_col, 2.6 if (is_selected or has_issue) else 1.6, outline_style)
            )
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(QPolygonF(pts))

            # Draw 0(LT) -> 1(LB) start direction arrow for 4-corner quads
            if is_corners:
                self._draw_start_direction_arrow(
                    painter,
                    pts[0],
                    pts[1],
                    color=QColor("#ff4d4f") if has_issue else CORNER_COLORS[0],
                    emphasized=is_selected or has_issue,
                )

            point_names = preset.point_names if preset is not None else ("LT", "LB", "RB", "RT")
            for k, pt in enumerate(pts):
                active_pt = is_selected and selected_point_idx == k
                radius = 5.8 if active_pt else (4.8 if is_selected else 3.5)
                corner_col = CORNER_COLORS[k % len(CORNER_COLORS)] if is_corners else base_col
                handle_col = QColor("#ffd166") if active_pt else corner_col
                border_col = QColor("#ffffff") if (active_pt or is_selected) else QColor("#0f141c")
                painter.setBrush(QBrush(handle_col))
                painter.setPen(QPen(border_col, 1.8 if active_pt else 1.2))
                painter.drawEllipse(pt, radius, radius)
                if is_selected:
                    painter.setPen(QColor("#fff7df"))
                    painter.drawText(pt + QPointF(8.0, -7.0), f"{k}: {point_names[k]}")

            if show_names or has_issue:
                tag = self._format_tag(idx_ann, ann, presets, quad_issues)
                top_pt = min(pts, key=lambda p: p.y()) + QPointF(0.0, -9.0)
                rect = painter.fontMetrics().boundingRect(tag).adjusted(-4, -2, 4, 2)
                rect.moveBottomLeft(top_pt.toPoint())
                painter.fillRect(
                    rect, QColor(88, 20, 24, 230) if has_issue else QColor(15, 20, 28, 210)
                )
                painter.setPen(QColor("#ffb4b4") if has_issue else base_col)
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

        # Draw fullscreen crosshair & zoomed cursor loupe during corner creation / corner drag
        if show_loupe and cursor_widget_pos is not None:
            loupe_img_pos = (
                cursor_image_pos
                if cursor_image_pos is not None
                else viewport.widget_to_image(cursor_widget_pos)
            )
            self._render_crosshair(painter, cursor_widget_pos, precision_aim=precision_aim)
            source_pm = (
                raw_pixmap
                if (loupe_raw_preview and raw_pixmap is not None and not raw_pixmap.isNull())
                else pixmap
            )
            self._render_loupe(
                painter=painter,
                source_pixmap=source_pm,
                cursor_widget_pos=cursor_widget_pos,
                cursor_image_pos=loupe_img_pos,
                loupe_zoom=loupe_zoom,
                precision_aim=precision_aim,
                annotations=annotations,
                presets=presets,
                selected_id=selected_id,
                draft_points=draft_points,
                draft_preview_box=draft_preview_box,
                active_preset_id=active_preset_id,
                is_raw_preview=bool(
                    loupe_raw_preview and exposure_ev > 0.0 and raw_pixmap is not None
                ),
            )

        # Bottom-left canvas HUD (resolution, zoom %, coordinate space, optional offline exposure)
        hud_text = (
            f"{viewport.image_width} × {viewport.image_height}  ·  "
            f"{viewport.zoom * 100:.0f}%  ·  原图像素坐标"
        )
        if exposure_ev > 0.0:
            mode_tag = " · 高光保护" if exposure_highlight_protect else " · 线性"
            hud_text += (
                f"  ·  离线曝光 +{exposure_ev:.1f} EV ({exposure_gain(exposure_ev):.1f}×{mode_tag})"
            )
        painter.setPen(QColor("#c0ccd9"))
        painter.drawText(14, painter.viewport().height() - 14, hud_text)

    @staticmethod
    def _draw_start_direction_arrow(
        painter: QPainter,
        p0: QPointF,
        p1: QPointF,
        *,
        color: QColor,
        emphasized: bool,
    ) -> None:
        dx = p1.x() - p0.x()
        dy = p1.y() - p0.y()
        length = math.hypot(dx, dy)
        if length < 10.0:
            return
        ux, uy = dx / length, dy / length
        # Emphasize edge 0->1 slightly and draw a compact filled arrowhead at midpoint
        painter.setPen(QPen(color, 2.4 if emphasized else 1.7))
        painter.drawLine(p0, p1)

        mid = QPointF(0.5 * (p0.x() + p1.x()), 0.5 * (p0.y() + p1.y()))
        head_len = 8.0 if emphasized else 6.5
        half_w = 4.2 if emphasized else 3.4
        tip = QPointF(mid.x() + ux * (head_len * 0.55), mid.y() + uy * (head_len * 0.55))
        base = QPointF(mid.x() - ux * (head_len * 0.45), mid.y() - uy * (head_len * 0.45))
        px, py = -uy * half_w, ux * half_w
        arrow = QPolygonF(
            [tip, QPointF(base.x() + px, base.y() + py), QPointF(base.x() - px, base.y() - py)]
        )
        painter.setBrush(QBrush(color))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(arrow)

    @staticmethod
    def _format_tag(
        index: int,
        ann: Annotation,
        presets: PresetRegistry,
        quad_issues: tuple[str, ...] = (),
    ) -> str:
        prefix = f"{index + 1} · "
        if ann.preset_id not in presets:
            text = f"{prefix}{ann.preset_id} c{ann.class_id}/k{ann.color_id}"
        else:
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
        if "self_intersecting" in quad_issues:
            text += " · ⚠自交"
        elif "degenerate" in quad_issues:
            text += " · ⚠退化"
        elif "wrong_order" in quad_issues:
            text += " · ⚠点序"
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
            dot_col = CORNER_COLORS[idx % len(CORNER_COLORS)] if is_corners else QColor("#ffd166")
            painter.setBrush(QBrush(dot_col))
            painter.setPen(QPen(QColor("#ffffff"), 1.3))
            painter.drawEllipse(pt, 5.0, 5.0)
            tag = point_names[idx] if is_corners and idx < len(point_names) else "起点"
            painter.setPen(QColor("#fff7df"))
            painter.drawText(pt + QPointF(9.0, -9.0), tag)

    @staticmethod
    def _render_crosshair(
        painter: QPainter, cursor_pos: QPointF, *, precision_aim: bool = False
    ) -> None:
        vp = painter.viewport()
        painter.save()
        guide_col = QColor(56, 189, 248, 175) if precision_aim else QColor(255, 209, 102, 120)
        painter.setPen(QPen(guide_col, 1.1 if precision_aim else 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(0.0, cursor_pos.y()), QPointF(float(vp.width()), cursor_pos.y()))
        painter.drawLine(QPointF(cursor_pos.x(), 0.0), QPointF(cursor_pos.x(), float(vp.height())))
        if precision_aim:
            painter.setPen(QPen(QColor("#38bdf8"), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(cursor_pos, 5.5, 5.5)
        painter.restore()

    @staticmethod
    def _render_loupe(
        painter: QPainter,
        source_pixmap: QPixmap,
        cursor_widget_pos: QPointF,
        cursor_image_pos: tuple[float, float],
        loupe_zoom: float,
        precision_aim: bool,
        annotations: Sequence[Annotation],
        presets: PresetRegistry,
        selected_id: str | None,
        draft_points: Sequence[tuple[float, float]],
        draft_preview_box: tuple[tuple[float, float], ...] | None,
        active_preset_id: str,
        is_raw_preview: bool,
    ) -> None:
        vp = painter.viewport()
        if (
            vp.width() < _LOUPE_SIZE + 2 * _LOUPE_MARGIN
            or vp.height() < _LOUPE_SIZE + 2 * _LOUPE_MARGIN
        ):
            return

        # Position loupe beside cursor without clipping outside canvas bounds
        lx = cursor_widget_pos.x() + _LOUPE_OFFSET
        ly = cursor_widget_pos.y() + _LOUPE_OFFSET
        if lx + _LOUPE_SIZE + _LOUPE_MARGIN > vp.width():
            lx = cursor_widget_pos.x() - _LOUPE_OFFSET - _LOUPE_SIZE
        if ly + _LOUPE_SIZE + _LOUPE_MARGIN > vp.height():
            ly = cursor_widget_pos.y() - _LOUPE_OFFSET - _LOUPE_SIZE
        lx = max(_LOUPE_MARGIN, min(lx, vp.width() - _LOUPE_SIZE - _LOUPE_MARGIN))
        ly = max(_LOUPE_MARGIN, min(ly, vp.height() - _LOUPE_SIZE - _LOUPE_MARGIN))

        loupe_rect = QRectF(lx, ly, _LOUPE_SIZE, _LOUPE_SIZE)
        footer_h = 22.0
        view_h = _LOUPE_SIZE - footer_h
        cx, cy = cursor_image_pos
        center_x = lx + 0.5 * _LOUPE_SIZE
        center_y = ly + 0.5 * view_h

        def img_to_loupe(ix: float, iy: float) -> QPointF:
            return QPointF(center_x + (ix - cx) * loupe_zoom, center_y + (iy - cy) * loupe_zoom)

        painter.save()
        painter.setClipRect(loupe_rect)
        painter.fillRect(loupe_rect, QColor("#0d1117"))

        # Crisp nearest-neighbor magnified image patch
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        img_top_left = img_to_loupe(0.0, 0.0)
        dest_img_rect = QRectF(
            img_top_left.x(),
            img_top_left.y(),
            source_pixmap.width() * loupe_zoom,
            source_pixmap.height() * loupe_zoom,
        )
        painter.drawPixmap(dest_img_rect, source_pixmap, QRectF(source_pixmap.rect()))

        # Overlay nearby annotation edges & 4-color handles inside the loupe
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for ann in annotations:
            lpts = [img_to_loupe(x, y) for x, y in ann.points]
            preset = presets.get(ann.preset_id) if ann.preset_id in presets else None
            is_corners = preset is None or preset.shape_type == ShapeType.CORNERS
            base_col = annotation_color(ann.color_id, ann.preset_id)
            painter.setPen(QPen(base_col, 1.8 if ann.id == selected_id else 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF(lpts))
            for k, lp in enumerate(lpts):
                col = CORNER_COLORS[k % len(CORNER_COLORS)] if is_corners else base_col
                painter.setBrush(QBrush(col))
                painter.setPen(QPen(QColor("#ffffff"), 1.0))
                painter.drawEllipse(lp, 3.6, 3.6)

        if draft_preview_box is not None:
            painter.setPen(QPen(QColor("#ffd166"), 1.6, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([img_to_loupe(x, y) for x, y in draft_preview_box]))
        if draft_points:
            preset = presets.get(active_preset_id) if active_preset_id in presets else None
            is_corners = preset is None or preset.shape_type == ShapeType.CORNERS
            lpts = [img_to_loupe(x, y) for x, y in draft_points]
            painter.setPen(QPen(QColor("#ffd166"), 1.6, Qt.PenStyle.DashLine))
            if is_corners and len(lpts) > 1:
                painter.drawPolyline(QPolygonF(lpts))
            if is_corners:
                painter.drawLine(lpts[-1], QPointF(center_x, center_y))
            for k, lp in enumerate(lpts):
                col = CORNER_COLORS[k % len(CORNER_COLORS)] if is_corners else QColor("#ffd166")
                painter.setBrush(QBrush(col))
                painter.setPen(QPen(QColor("#ffffff"), 1.0))
                painter.drawEllipse(lp, 3.8, 3.8)

        # Center reticle inside loupe (exact 1-image-pixel box at high zoom)
        reticle_col = QColor("#38bdf8") if precision_aim else QColor(255, 209, 102, 220)
        box_half = max(3.0, 0.5 * loupe_zoom) if loupe_zoom >= 8.0 else 3.0
        gap = box_half + 2.0
        painter.setPen(QPen(reticle_col, 1.1))
        painter.drawLine(QPointF(lx, center_y), QPointF(center_x - gap, center_y))
        painter.drawLine(QPointF(center_x + gap, center_y), QPointF(lx + _LOUPE_SIZE, center_y))
        painter.drawLine(QPointF(center_x, ly), QPointF(center_x, center_y - gap))
        painter.drawLine(QPointF(center_x, center_y + gap), QPointF(center_x, ly + view_h))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(
            QRectF(center_x - box_half, center_y - box_half, 2.0 * box_half, 2.0 * box_half)
        )

        # Compact coordinate, zoom & precision/raw footer
        footer = QRectF(lx, ly + view_h, _LOUPE_SIZE, footer_h)
        painter.fillRect(footer, QColor(12, 16, 23, 225))
        footer_font = QFont()
        footer_font.setPointSize(8)
        painter.setFont(footer_font)
        tags: list[str] = [f"{loupe_zoom:.0f}×", f"({cx:.1f}, {cy:.1f})"]
        if precision_aim:
            tags.append("精细1:1")
        if is_raw_preview:
            tags.append("RAW")
        footer_col = (
            QColor("#38bdf8")
            if precision_aim
            else (QColor("#ffd166") if is_raw_preview else QColor("#dce3ed"))
        )
        painter.setPen(footer_col)
        painter.drawText(footer, Qt.AlignmentFlag.AlignCenter, " · ".join(tags))
        painter.restore()

        # Crisp border around loupe window
        border_col = (
            QColor("#38bdf8")
            if precision_aim
            else (QColor("#ffd166") if is_raw_preview else QColor("#58a6ff"))
        )
        painter.setPen(QPen(border_col, 1.8 if precision_aim else 1.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(loupe_rect)
