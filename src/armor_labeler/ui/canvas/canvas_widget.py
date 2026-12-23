"""Thin CanvasWidget delegating rendering and interaction cleanly to Renderer & Tools."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QPaintEvent, QPixmap, QWheelEvent
from PySide6.QtWidgets import QWidget

from ...application.commands import Command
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
    """Interactive image annotation canvas supporting zoom, pan, and pluggable tools."""

    command_requested = Signal(object)  # emits Command
    selection_changed = Signal(object, object)  # (annotation_id | None, point_idx | None)
    tool_changed = Signal(str)

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets = presets
        self.viewport = CanvasViewport()
        self.renderer = CanvasRenderer()

        self._pixmap: QPixmap | None = None
        self._annotations: list[Annotation] = []
        self.selected_id: str | None = None
        self.selected_point_idx: int | None = None

        self.active_preset_id: str = "armor_v2"
        self.default_color_id: int = 0
        self.default_class_id: int = 0
        self.box_draw_mode: BoxDrawMode = BoxDrawMode.TWO_CLICKS
        self.allow_out_of_bounds: bool = True

        self._select_tool = SelectAndEditTool()
        self._corners_tool = CreateCornersTool()
        self._box_click_tool = CreateBoxTwoClickTool()
        self._box_drag_tool = CreateBoxDragTool()
        self._active_tool: CanvasTool = self._select_tool

        self._panning = False
        self._space_held = False
        self._last_pan_pos = QPointF()

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_image_bgr(self, image_bgr: np.ndarray | None, fit: bool = True) -> None:
        if image_bgr is None:
            self._pixmap = None
            self.viewport.set_image_size(0, 0)
            self.update()
            return
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg.copy())
        self.viewport.set_image_size(w, h)
        if fit:
            self.viewport.fit_to_view(max(1, self.width()), max(1, self.height()))
        self.update()

    def set_annotations(self, annotations: list[Annotation]) -> None:
        self._annotations = list(annotations)
        if self.selected_id is not None and self.get_annotation(self.selected_id) is None:
            self.select_annotation(None, None)
        self.update()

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
        self._active_tool.reset()
        preset = self.presets.get(self.active_preset_id)
        if preset.shape_type == ShapeType.CORNERS:
            self._active_tool = self._corners_tool
        elif self.box_draw_mode == BoxDrawMode.DRAG:
            self._active_tool = self._box_drag_tool
        else:
            self._active_tool = self._box_click_tool
        self._active_tool.reset()
        self.tool_changed.emit(self._active_tool.name)
        self.update()

    def cancel_active_tool(self) -> None:
        self._active_tool.reset()
        self._active_tool = self._select_tool
        self.tool_changed.emit(self._active_tool.name)
        self.update()

    def finish_creation_tool(self) -> None:
        self._active_tool = self._select_tool
        self.tool_changed.emit(self._active_tool.name)
        self.update()

    def fit_view(self) -> None:
        self.viewport.fit_to_view(max(1, self.width()), max(1, self.height()))
        self.update()

    def set_space_pan(self, active: bool) -> None:
        self._space_held = active

    def clamp_if_needed(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self.allow_out_of_bounds:
            return pt
        x = min(max(pt[0], 0.0), float(self.viewport.image_width))
        y = min(max(pt[1], 0.0), float(self.viewport.image_height))
        return x, y

    def build_new_annotation(self, points: tuple[tuple[float, float], ...]) -> Annotation:
        preset = self.presets.get(self.active_preset_id)
        color_id = min(self.default_color_id, preset.num_colors - 1)
        class_id = min(self.default_class_id, preset.num_classes - 1)
        return Annotation(
            preset_id=preset.preset_id,
            color_id=color_id,
            class_id=class_id,
            points=points,
            source=AnnotationSource.MANUAL,
        )

    def emit_command(self, cmd: Command) -> None:
        self.command_requested.emit(cmd)

    def hit_test_point(
        self, widget_pos: QPointF, radius: float = 10.0
    ) -> tuple[Annotation, int] | None:
        for ann in reversed(self._annotations):
            for idx, (x, y) in enumerate(ann.points):
                pt = self.viewport.image_to_widget(x, y)
                if math.hypot(pt.x() - widget_pos.x(), pt.y() - widget_pos.y()) <= radius:
                    return ann, idx
        return None

    def hit_test_shape(self, ix: float, iy: float) -> Annotation | None:
        for ann in reversed(self._annotations):
            if hit_test_polygon(ix, iy, ann):
                return ann
        return None

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        self.renderer.render(
            painter=painter,
            viewport=self.viewport,
            pixmap=self._pixmap,
            annotations=self._annotations,
            presets=self.presets,
            selected_id=self.selected_id,
            selected_point_idx=self.selected_point_idx,
            draft_points=self._active_tool.draft.points,
            draft_preview_box=self._active_tool.draft.preview_box,
            cursor_image_pos=self._active_tool.draft.cursor_pos,
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (
            self._space_held and event.button() == Qt.MouseButton.LeftButton
        ):
            self._panning = True
            self._last_pan_pos = pos
            return
        if self._pixmap is None:
            return
        self._active_tool.on_mouse_press(self, pos, event.button())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._panning:
            delta = pos - self._last_pan_pos
            self._last_pan_pos = pos
            self.viewport.pan(delta.x(), delta.y())
            self.update()
            return
        if self._pixmap is None:
            return
        self._active_tool.on_mouse_move(self, pos)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._panning = False
            return
        if self._pixmap is None:
            return
        self._active_tool.on_mouse_release(self, event.position(), event.button())

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.viewport.zoom_at(event.position(), factor)
        self.update()
