"""Interaction tool state machine eliminating nested mouse-event conditionals in Canvas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, Qt

from ...application.commands import AddAnnotationCommand, ReplaceAnnotationCommand
from ...domain.geometry import (
    box_points,
    move_box_corner,
    point_in_polygon,
    translate_points,
)
from ...domain.models import Annotation, AnnotationSource
from ...domain.presets import ShapeType

if TYPE_CHECKING:
    from .canvas_widget import CanvasWidget


@dataclass(slots=True)
class DraftOverlay:
    """Transient visual state exposed by active creation tools to CanvasRenderer."""

    points: list[tuple[float, float]] = field(default_factory=list)
    preview_box: tuple[tuple[float, float], ...] | None = None
    cursor_pos: tuple[float, float] | None = None


class CanvasTool(ABC):
    """Base interface for pluggable canvas interaction states."""

    name: str = ""

    def __init__(self) -> None:
        self.draft = DraftOverlay()

    def reset(self) -> None:
        self.draft = DraftOverlay()

    @property
    def is_dragging(self) -> bool:
        return False

    @property
    def is_dragging_point(self) -> bool:
        return False

    @abstractmethod
    def on_mouse_press(
        self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton
    ) -> None: ...

    @abstractmethod
    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None: ...

    @abstractmethod
    def on_mouse_release(
        self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton
    ) -> None: ...


class SelectAndEditTool(CanvasTool):
    """Default tool: pick annotations, drag corners (box keeps rectangle), or drag whole shape."""

    name = "select"

    def __init__(self) -> None:
        super().__init__()
        self._drag_mode: str = ""  # "point" | "shape"
        self._drag_start_ann: Annotation | None = None
        self._drag_point_idx: int = -1
        self._drag_start_img: tuple[float, float] = (0.0, 0.0)
        self._merge_token: int = 0

    @property
    def is_dragging(self) -> bool:
        return bool(self._drag_mode)

    @property
    def is_dragging_point(self) -> bool:
        return self._drag_mode == "point"

    def reset(self) -> None:
        super().reset()
        self._drag_mode = ""
        self._drag_start_ann = None
        self._drag_point_idx = -1

    def on_mouse_press(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        if button != Qt.MouseButton.LeftButton:
            return
        hit = canvas.hit_test_point(pos)
        if hit is not None:
            ann, pt_idx = hit
            canvas.select_annotation(ann.id, pt_idx)
            self._drag_mode = "point"
            self._drag_start_ann = ann
            self._drag_point_idx = pt_idx
            self._drag_start_img = canvas.viewport.widget_to_image(pos)
            self._merge_token += 1
            return

        ix, iy = canvas.viewport.widget_to_image(pos)
        hit_ann = canvas.hit_test_shape(ix, iy)
        if hit_ann is not None:
            canvas.select_annotation(hit_ann.id, None)
            self._drag_mode = "shape"
            self._drag_start_ann = hit_ann
            self._drag_start_img = (ix, iy)
            self._merge_token += 1
            return

        canvas.select_annotation(None, None)

    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None:
        if not self._drag_mode or self._drag_start_ann is None:
            return
        cur = canvas.get_annotation(self._drag_start_ann.id)
        if cur is None:
            self.reset()
            return

        ix, iy = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        preset = canvas.presets.get(cur.preset_id)

        if self._drag_mode == "point":
            if preset.shape_type == ShapeType.BBOX:
                try:
                    new_pts = move_box_corner(
                        self._drag_start_ann.points, self._drag_point_idx, (ix, iy)
                    )
                except ValueError:
                    return
                # Track moved corner even if dragged past opposite corner
                for k, p in enumerate(new_pts):
                    if abs(p[0] - ix) < 1e-3 and abs(p[1] - iy) < 1e-3:
                        canvas.selected_point_idx = k
                        break
            else:
                pts_list = list(self._drag_start_ann.points)
                pts_list[self._drag_point_idx] = (ix, iy)
                new_pts = tuple(pts_list)
            updated = cur.with_updates(
                points=new_pts, source=AnnotationSource.MANUAL, confidence=None
            )
            canvas.emit_command(
                ReplaceAnnotationCommand(
                    before=cur,
                    after=updated,
                    merge_key=f"drag_pt_{self._merge_token}",
                )
            )
        elif self._drag_mode == "shape":
            raw_x, raw_y = canvas.viewport.widget_to_image(pos)
            dx = raw_x - self._drag_start_img[0]
            dy = raw_y - self._drag_start_img[1]
            # Clamp translation delta (not individual corners) to preserve exact quad/box size
            if not canvas.allow_out_of_bounds:
                orig = self._drag_start_ann.points
                min_x = min(p[0] for p in orig)
                max_x = max(p[0] for p in orig)
                min_y = min(p[1] for p in orig)
                max_y = max(p[1] for p in orig)
                dx = max(-min_x, min(float(canvas.viewport.image_width) - max_x, dx))
                dy = max(-min_y, min(float(canvas.viewport.image_height) - max_y, dy))
            new_pts = translate_points(self._drag_start_ann.points, dx, dy)
            updated = cur.with_updates(
                points=new_pts, source=AnnotationSource.MANUAL, confidence=None
            )
            canvas.emit_command(
                ReplaceAnnotationCommand(
                    before=cur,
                    after=updated,
                    merge_key=f"drag_shape_{self._merge_token}",
                )
            )

    def on_mouse_release(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        del canvas, pos
        if button == Qt.MouseButton.LeftButton:
            self.reset()


class CreateCornersTool(CanvasTool):
    """Click 4 ordered corners (LT, LB, RB, RT); right-click pops the last placed corner."""

    name = "create_corners"

    def on_mouse_press(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        if button == Qt.MouseButton.RightButton:
            if self.draft.points:
                self.draft.points.pop()
                canvas.emit_status(f"已撤回一点，当前 {len(self.draft.points)}/4 点。")
                canvas.update()
            else:
                canvas.cancel_active_tool()
            return
        if button != Qt.MouseButton.LeftButton:
            return

        pt = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        self.draft.points.append(pt)
        if len(self.draft.points) == 4:
            ann = canvas.build_new_annotation(tuple(self.draft.points))
            self.reset()
            canvas.emit_command(AddAnnotationCommand(ann))
            canvas.select_annotation(ann.id, None)
            canvas.finish_creation_tool()
            canvas.emit_status("已创建四点目标；可拖动点位或在右侧输入坐标，N 继续新建。")
        else:
            preset = canvas.presets.get(canvas.active_preset_id)
            nxt = preset.point_names[len(self.draft.points)]
            canvas.emit_status(f"已放置 {len(self.draft.points)}/4 点，下一个：{nxt}")
            canvas.update()

    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None:
        self.draft.cursor_pos = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        canvas.update()

    def on_mouse_release(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        del canvas, pos, button


class CreateBoxTwoClickTool(CanvasTool):
    """Click two opposite corners to create an axis-aligned box; right-click cancels."""

    name = "create_box_two_clicks"

    def on_mouse_press(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        if button == Qt.MouseButton.RightButton:
            canvas.cancel_active_tool()
            return
        if button != Qt.MouseButton.LeftButton:
            return

        pt = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        if not self.draft.points:
            self.draft.points = [pt]
            canvas.emit_status("点击另一个对角点生成方框；右键或 Esc 取消。")
            canvas.update()
            return

        try:
            pts = box_points(self.draft.points[0], pt)
        except ValueError:
            self.reset()
            canvas.emit_status("方框宽高须大于零，请重新选择两个对角点。")
            canvas.update()
            return
        ann = canvas.build_new_annotation(pts)
        self.reset()
        canvas.emit_command(AddAnnotationCommand(ann))
        canvas.select_annotation(ann.id, None)
        canvas.finish_creation_tool()
        canvas.emit_status("已创建方框目标；拖动角点可保持矩形调整大小，N 继续新建。")

    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None:
        cur = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        self.draft.cursor_pos = cur
        if not self.draft.points:
            canvas.update()
            return
        try:
            self.draft.preview_box = box_points(self.draft.points[0], cur)
        except ValueError:
            self.draft.preview_box = None
        canvas.update()

    def on_mouse_release(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        del canvas, pos, button


class CreateBoxDragTool(CanvasTool):
    """Press and drag from one corner to the opposite corner to create an axis-aligned box."""

    name = "create_box_drag"

    @property
    def is_dragging(self) -> bool:
        return bool(self.draft.points)

    def on_mouse_press(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        if button == Qt.MouseButton.RightButton:
            canvas.cancel_active_tool()
            return
        if button != Qt.MouseButton.LeftButton:
            return
        self.draft.points = [canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))]
        self.draft.preview_box = None
        canvas.update()

    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None:
        cur = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        self.draft.cursor_pos = cur
        if not self.draft.points:
            canvas.update()
            return
        try:
            self.draft.preview_box = box_points(self.draft.points[0], cur)
        except ValueError:
            self.draft.preview_box = None
        canvas.update()

    def on_mouse_release(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        if button != Qt.MouseButton.LeftButton or not self.draft.points:
            return
        cur = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        try:
            pts = box_points(self.draft.points[0], cur)
        except ValueError:
            self.reset()
            canvas.emit_status("方框宽高须大于零，请重新拖拽。")
            canvas.update()
            return
        ann = canvas.build_new_annotation(pts)
        self.reset()
        canvas.emit_command(AddAnnotationCommand(ann))
        canvas.select_annotation(ann.id, None)
        canvas.finish_creation_tool()
        canvas.emit_status("已创建方框目标；拖动角点可保持矩形调整大小，N 继续新建。")


def hit_test_polygon(ix: float, iy: float, ann: Annotation) -> bool:
    return point_in_polygon(ix, iy, ann.points)
