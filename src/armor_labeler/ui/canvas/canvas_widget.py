"""Thin CanvasWidget delegating rendering and interaction cleanly to Renderer & Tools."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import (
    QFocusEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from ...application.commands import Command
from ...domain.exposure import apply_offline_exposure, clamp_exposure_ev
from ...domain.models import Annotation, AnnotationSource, BoxDrawMode
from ...domain.presets import PresetRegistry, ShapeType
from .renderer import CanvasRenderer
from .tools import (
    CanvasTool,
    CreateBoxDragTool,
    CreateBoxTwoClickTool,
    CreateCornersTool,
    SelectAndEditTool,
    hit_test_polygon,
)
from .viewport import CanvasViewport


class CanvasWidget(QWidget):
    """Interactive image annotation canvas supporting zoom, pan, auto-fit, and pluggable tools."""

    command_requested = Signal(object)  # emits Command
    selection_changed = Signal(object, object)  # (annotation_id | None, point_idx | None)
    tool_changed = Signal(str)
    status_changed = Signal(str)
    loupe_zoom_changed = Signal(float)

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(400, 350)
        self.presets = presets
        self.viewport = CanvasViewport()
        self.renderer = CanvasRenderer()

        self._raw_image_bgr: np.ndarray | None = None
        self._raw_pixmap: QPixmap | None = None
        self._pixmap: QPixmap | None = None
        self._exposure_ev: float = 0.0
        self._exposure_highlight_protect: bool = True
        self._annotations: list[Annotation] = []
        self.selected_id: str | None = None
        self.selected_point_idx: int | None = None

        self.active_preset_id: str = "armor_v2"
        self.defaults_by_preset: dict[str, tuple[int, int]] = {}
        self.box_draw_mode: BoxDrawMode = BoxDrawMode.TWO_CLICKS
        self.allow_out_of_bounds: bool = True
        self.show_names: bool = True
        self.show_loupe: bool = True
        self._loupe_base_zoom: float = 10.0

        self._select_tool = SelectAndEditTool()
        self._corners_tool = CreateCornersTool()
        self._box_click_tool = CreateBoxTwoClickTool()
        self._box_drag_tool = CreateBoxDragTool()
        self._active_tool: CanvasTool = self._select_tool

        self._panning = False
        self._space_held = False
        self._loupe_raw_preview = False
        self._precision_held = False
        self._precision_img_pos: tuple[float, float] | None = None
        self._cursor_widget_pos: QPointF | None = None
        self._last_mouse_widget_pos: QPointF | None = None
        self._last_pan_pos = QPointF()

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @property
    def is_creating(self) -> bool:
        return self._active_tool is not self._select_tool

    @property
    def is_dragging_edit(self) -> bool:
        return self._active_tool.is_dragging

    @property
    def is_loupe_active(self) -> bool:
        return (
            self.show_loupe
            and self._pixmap is not None
            and not self._panning
            and (self.is_creating or self._active_tool.is_dragging_point)
        )

    @property
    def loupe_base_zoom(self) -> float:
        return self._loupe_base_zoom

    @property
    def effective_loupe_zoom(self) -> float:
        """Adaptive loupe zoom: at least base zoom AND at least 3x main canvas zoom (max 32x)."""
        return min(32.0, max(self._loupe_base_zoom, self.viewport.zoom * 3.0))

    @property
    def is_precision_aim_active(self) -> bool:
        return self._precision_held and self.is_loupe_active

    @property
    def exposure_ev(self) -> float:
        return self._exposure_ev

    @property
    def exposure_highlight_protect(self) -> bool:
        return self._exposure_highlight_protect

    def set_exposure_ev(self, ev: float) -> None:
        clamped = round(clamp_exposure_ev(ev), 2)
        if abs(clamped - self._exposure_ev) < 1e-6:
            return
        self._exposure_ev = clamped
        self._rebuild_pixmap()
        self.update()

    def set_exposure_highlight_protect(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._exposure_highlight_protect:
            return
        self._exposure_highlight_protect = flag
        self._rebuild_pixmap()
        self.update()

    def set_show_loupe(self, visible: bool) -> None:
        self.show_loupe = bool(visible)
        if not self.show_loupe:
            self._precision_img_pos = None
        self._sync_cursor_shape()
        self.update()

    def set_loupe_zoom(self, zoom: float) -> None:
        clamped = round(min(max(float(zoom), 4.0), 32.0), 1)
        if abs(clamped - self._loupe_base_zoom) < 1e-6:
            return
        self._loupe_base_zoom = clamped
        if self.is_loupe_active:
            self.update()

    def adjust_loupe_zoom(self, delta: float) -> float:
        target = round(min(max(self._loupe_base_zoom + float(delta), 4.0), 32.0), 1)
        if abs(target - self._loupe_base_zoom) >= 1e-6:
            self._loupe_base_zoom = target
            self.loupe_zoom_changed.emit(target)
            if self.is_loupe_active:
                self.update()
        return self._loupe_base_zoom

    def set_loupe_raw_preview(self, active: bool) -> None:
        flag = bool(active)
        if flag == self._loupe_raw_preview:
            return
        self._loupe_raw_preview = flag
        if self.is_loupe_active:
            self.update()

    def set_precision_aim(self, active: bool) -> None:
        flag = bool(active)
        if flag == self._precision_held:
            return
        self._precision_held = flag
        if flag and self.is_loupe_active:
            self._anchor_precision_aim()
        else:
            self._precision_img_pos = None
        self._sync_cursor_shape()
        if self.is_loupe_active or not flag:
            self.update()

    def _anchor_precision_aim(self) -> None:
        """Anchor precision aim to current dragged corner or cursor image position."""
        if self._active_tool.is_dragging_point and self.selected_id is not None:
            ann = self.get_annotation(self.selected_id)
            if ann is not None and self.selected_point_idx is not None:
                self._precision_img_pos = ann.points[self.selected_point_idx]
                return
        if self._active_tool.draft.cursor_pos is not None:
            self._precision_img_pos = self._active_tool.draft.cursor_pos
            return
        if self._cursor_widget_pos is not None:
            self._precision_img_pos = self.clamp_if_needed(
                self.viewport.widget_to_image(self._cursor_widget_pos)
            )

    def _sync_cursor_shape(self) -> None:
        if self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._space_held:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self.is_precision_aim_active:
            self.setCursor(Qt.CursorShape.BlankCursor)
        elif self.is_creating:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    @staticmethod
    def _bgr_to_pixmap(image_bgr: np.ndarray) -> QPixmap:
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())

    def _ensure_raw_pixmap(self) -> QPixmap | None:
        if self._raw_image_bgr is None:
            return None
        if self._raw_pixmap is None:
            self._raw_pixmap = self._bgr_to_pixmap(self._raw_image_bgr)
        return self._raw_pixmap

    def _rebuild_pixmap(self) -> None:
        if self._raw_image_bgr is None:
            self._pixmap = None
            return
        if self._exposure_ev == 0.0:
            self._pixmap = self._ensure_raw_pixmap()
            return
        display_bgr = apply_offline_exposure(
            self._raw_image_bgr,
            self._exposure_ev,
            highlight_protect=self._exposure_highlight_protect,
        )
        self._pixmap = self._bgr_to_pixmap(display_bgr)

    def set_image_bgr(self, image_bgr: np.ndarray | None, fit: bool = True) -> None:
        self._raw_image_bgr = image_bgr
        self._raw_pixmap = None
        if image_bgr is None:
            self._pixmap = None
            self.viewport.set_image_size(0, 0)
            self.update()
            return
        h, w = image_bgr.shape[:2]
        self._rebuild_pixmap()
        self.viewport.set_image_size(w, h)
        if fit:
            self.viewport.fit_to_view(max(1, self.width()), max(1, self.height()))
        self.update()

    def set_annotations(self, annotations: list[Annotation]) -> None:
        self._annotations = list(annotations)
        if self.selected_id is not None and self.get_annotation(self.selected_id) is None:
            self.select_annotation(None, None)
        self.update()

    def set_show_names(self, visible: bool) -> None:
        self.show_names = bool(visible)
        self.update()

    def set_preset_defaults(self, preset_id: str, color_id: int, class_id: int) -> None:
        self.defaults_by_preset[preset_id] = (int(color_id), int(class_id))

    def get_preset_defaults(self, preset_id: str) -> tuple[int, int]:
        return self.defaults_by_preset.get(preset_id, (0, 0))

    def get_annotation(self, annotation_id: str | None) -> Annotation | None:
        if annotation_id is None:
            return None
        for ann in self._annotations:
            if ann.id == annotation_id:
                return ann
        return None

    def select_annotation(self, annotation_id: str | None, point_idx: int | None = None) -> None:
        self.selected_id = annotation_id
        self.selected_point_idx = point_idx
        self.selection_changed.emit(annotation_id, point_idx)
        self.update()

    def start_creation(self) -> None:
        """Activate creation tool matching active_preset_id and box_draw_mode."""
        if self._pixmap is None:
            return
        self._active_tool.reset()
        preset = self.presets.get(self.active_preset_id)
        if preset.shape_type == ShapeType.CORNERS:
            self._active_tool = self._corners_tool
            hint = (
                f"依次点击 4 个角点（第一个：{preset.point_names[0]}）；"
                "按住 Shift 精细 1:1 瞄准，Ctrl+滚轮调放大镜倍率，右键撤回，Esc 取消。"
            )
        elif self.box_draw_mode == BoxDrawMode.DRAG:
            self._active_tool = self._box_drag_tool
            hint = "按住左键拖动生成方框；按住 Shift 精细微调，Ctrl+滚轮调放大镜倍率，右键或 Esc 取消。"
        else:
            self._active_tool = self._box_click_tool
            hint = (
                "点击方框两个对角点；按住 Shift 精细微调，Ctrl+滚轮调放大镜倍率，右键或 Esc 取消。"
            )
        self._active_tool.reset()
        if self._precision_held:
            self._anchor_precision_aim()
        self._sync_cursor_shape()
        self.setFocus()
        self.tool_changed.emit(self._active_tool.name)
        self.status_changed.emit(hint)
        self.update()

    def cancel_active_tool(self) -> None:
        self._active_tool.reset()
        self._active_tool = self._select_tool
        self._precision_img_pos = None
        self._sync_cursor_shape()
        self.tool_changed.emit(self._active_tool.name)
        self.update()

    def finish_creation_tool(self) -> None:
        self._active_tool = self._select_tool
        self._precision_img_pos = None
        self._sync_cursor_shape()
        self.tool_changed.emit(self._active_tool.name)
        self.update()

    def fit_view(self) -> None:
        self.viewport.fit_to_view(max(1, self.width()), max(1, self.height()))
        self.update()

    def set_space_pan(self, active: bool) -> None:
        self._space_held = active
        self._sync_cursor_shape()

    def clamp_if_needed(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self.allow_out_of_bounds:
            return pt
        x = min(max(pt[0], 0.0), float(self.viewport.image_width))
        y = min(max(pt[1], 0.0), float(self.viewport.image_height))
        return x, y

    def build_new_annotation(self, points: tuple[tuple[float, float], ...]) -> Annotation:
        preset = self.presets.get(self.active_preset_id)
        def_col, def_cls = self.get_preset_defaults(preset.preset_id)
        color_id = min(max(0, def_col), preset.num_colors - 1)
        class_id = min(max(0, def_cls), preset.num_classes - 1)
        return Annotation(
            preset_id=preset.preset_id,
            color_id=color_id,
            class_id=class_id,
            points=points,
            source=AnnotationSource.MANUAL,
        )

    def emit_command(self, cmd: Command) -> None:
        self.command_requested.emit(cmd)

    def emit_status(self, text: str) -> None:
        self.status_changed.emit(text)

    def _ordered_annotations_for_hit_test(self) -> list[Annotation]:
        ordered = list(reversed(self._annotations))
        if self.selected_id is not None:
            for idx, ann in enumerate(ordered):
                if ann.id == self.selected_id:
                    ordered.insert(0, ordered.pop(idx))
                    break
        return ordered

    def hit_test_point(
        self, widget_pos: QPointF, radius: float = 10.0
    ) -> tuple[Annotation, int] | None:
        for ann in self._ordered_annotations_for_hit_test():
            for idx, (x, y) in enumerate(ann.points):
                pt = self.viewport.image_to_widget(x, y)
                if math.hypot(pt.x() - widget_pos.x(), pt.y() - widget_pos.y()) <= radius:
                    return ann, idx
        return None

    def hit_test_shape(self, ix: float, iy: float) -> Annotation | None:
        for ann in self._ordered_annotations_for_hit_test():
            if hit_test_polygon(ix, iy, ann):
                return ann
        return None

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.viewport.auto_fit and self._pixmap is not None:
            self.viewport.fit_to_view(max(1, self.width()), max(1, self.height()))

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self._space_held = False
        self._loupe_raw_preview = False
        self._precision_held = False
        self._precision_img_pos = None
        self._panning = False
        if isinstance(self._active_tool, CreateBoxDragTool):
            self._active_tool.reset()
        self._sync_cursor_shape()
        super().focusOutEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._cursor_widget_pos = None
        self._last_mouse_widget_pos = None
        self._precision_img_pos = None
        if self.is_loupe_active:
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        loupe_on = self.is_loupe_active
        precision_on = self.is_precision_aim_active and self._precision_img_pos is not None
        raw_pm = (
            self._ensure_raw_pixmap()
            if (loupe_on and self._loupe_raw_preview and self._exposure_ev > 0.0)
            else None
        )
        display_img_pos = (
            self._precision_img_pos if precision_on else self._active_tool.draft.cursor_pos
        )
        display_widget_pos = (
            self.viewport.image_to_widget(*self._precision_img_pos)
            if (precision_on and self._precision_img_pos is not None)
            else self._cursor_widget_pos
        )
        self.renderer.render(
            painter=painter,
            viewport=self.viewport,
            pixmap=self._pixmap,
            annotations=self._annotations,
            presets=self.presets,
            selected_id=self.selected_id,
            selected_point_idx=self.selected_point_idx,
            show_names=self.show_names,
            active_preset_id=self.active_preset_id,
            draft_points=self._active_tool.draft.points,
            draft_preview_box=self._active_tool.draft.preview_box,
            cursor_image_pos=display_img_pos,
            exposure_ev=self._exposure_ev,
            exposure_highlight_protect=self._exposure_highlight_protect,
            show_loupe=loupe_on,
            loupe_zoom=self.effective_loupe_zoom,
            precision_aim=precision_on,
            cursor_widget_pos=display_widget_pos,
            raw_pixmap=raw_pm,
            loupe_raw_preview=self._loupe_raw_preview,
        )

    def _effective_tool_pos(self, raw_pos: QPointF) -> QPointF:
        if self.is_precision_aim_active and self._precision_img_pos is not None:
            return self.viewport.image_to_widget(*self._precision_img_pos)
        return raw_pos

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._last_mouse_widget_pos = pos
        if event.button() == Qt.MouseButton.MiddleButton or (
            self._space_held and event.button() == Qt.MouseButton.LeftButton
        ):
            self._panning = True
            self._last_pan_pos = pos
            self._sync_cursor_shape()
            return
        if self._pixmap is None:
            return
        self.setFocus()
        tool_pos = self._effective_tool_pos(pos)
        self._cursor_widget_pos = tool_pos
        self._active_tool.on_mouse_press(self, tool_pos, event.button())
        if self._precision_held and self._active_tool.is_dragging_point:
            self._anchor_precision_aim()
            self._sync_cursor_shape()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        prev_pos = self._last_mouse_widget_pos
        self._last_mouse_widget_pos = pos
        if self._panning:
            delta = pos - self._last_pan_pos
            self._last_pan_pos = pos
            self.viewport.pan(delta.x(), delta.y())
            self.update()
            return
        if self._pixmap is None:
            return

        if self.is_precision_aim_active:
            if self._precision_img_pos is None:
                self._precision_img_pos = self.clamp_if_needed(self.viewport.widget_to_image(pos))
            elif prev_pos is not None:
                # Damped 1:1 loupe-pixel precision: 1 screen px -> 1 / loupe_zoom image px
                eff_zoom = self.effective_loupe_zoom
                dx_img = (pos.x() - prev_pos.x()) / eff_zoom
                dy_img = (pos.y() - prev_pos.y()) / eff_zoom
                self._precision_img_pos = self.clamp_if_needed(
                    (self._precision_img_pos[0] + dx_img, self._precision_img_pos[1] + dy_img)
                )
            tool_pos = self.viewport.image_to_widget(*self._precision_img_pos)
        else:
            self._precision_img_pos = None
            tool_pos = pos

        self._cursor_widget_pos = tool_pos
        self._active_tool.on_mouse_move(self, tool_pos)
        if self.is_loupe_active:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._panning = False
            self._sync_cursor_shape()
            return
        if self._pixmap is None:
            return
        tool_pos = self._effective_tool_pos(event.position())
        self._active_tool.on_mouse_release(self, tool_pos, event.button())
        if not self.is_loupe_active:
            self._precision_img_pos = None
            self._sync_cursor_shape()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and self.show_loupe:
            step = 2.0 if delta > 0 else -2.0
            self.adjust_loupe_zoom(step)
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self.viewport.zoom_at(event.position(), factor)
        self.update()
