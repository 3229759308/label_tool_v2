"""Interaction tool state machine for arbitrary K-point ordered keypoint editing & creation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, Qt

from ...application.commands import AddAnnotationCommand, ReplaceAnnotationCommand
from ...domain.geometry import hit_test_ordered_points, translate_points
from ...domain.models import Annotation, AnnotationSource

if TYPE_CHECKING:
    from .canvas_widget import CanvasWidget


@dataclass(slots=True)
class DraftOverlay:
    """Transient visual state exposed by active creation tools to CanvasRenderer."""

    points: list[tuple[float, float]] = field(default_factory=list)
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
    """Default tool: pick ordered-point targets, drag individual keypoints, or drag whole shape."""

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

        if self._drag_mode == "point":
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
            # Clamp translation delta (not individual points) to preserve exact shape geometry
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


class CreateOrderedPointsTool(CanvasTool):
    """Click K ordered keypoints defined by active preset; right-click pops the last placed point."""

    name = "create_ordered_points"

    def on_mouse_press(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        preset = canvas.presets.get(canvas.active_preset_id)
        target_count = preset.num_points

        if button == Qt.MouseButton.RightButton:
            if self.draft.points:
                self.draft.points.pop()
                canvas.emit_status(f"已撤回一点，当前 {len(self.draft.points)}/{target_count} 点。")
                canvas.update()
            else:
                canvas.cancel_active_tool()
            return
        if button != Qt.MouseButton.LeftButton:
            return

        pt = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        self.draft.points.append(pt)
        if len(self.draft.points) >= target_count:
            ann = canvas.build_new_annotation(tuple(self.draft.points[:target_count]))
            self.reset()
            canvas.emit_command(AddAnnotationCommand(ann))
            canvas.select_annotation(ann.id, None)
            canvas.finish_creation_tool()
            canvas.emit_status(
                f"已创建 {target_count} 点目标；可拖动点位或在右侧输入坐标，N 继续新建。"
            )
        else:
            nxt = preset.point_names[len(self.draft.points)]
            canvas.emit_status(f"已放置 {len(self.draft.points)}/{target_count} 点，下一个：{nxt}")
            canvas.update()

    def on_mouse_move(self, canvas: CanvasWidget, pos: QPointF) -> None:
        self.draft.cursor_pos = canvas.clamp_if_needed(canvas.viewport.widget_to_image(pos))
        canvas.update()

    def on_mouse_release(self, canvas: CanvasWidget, pos: QPointF, button: Qt.MouseButton) -> None:
        del canvas, pos, button


# Backward-compatible alias
CreateCornersTool = CreateOrderedPointsTool


def hit_test_shape(
    ix: float,
    iy: float,
    ann: Annotation,
    *,
    closed: bool = True,
    edge_tolerance: float = 8.0,
) -> bool:
    return hit_test_ordered_points(
        ix,
        iy,
        ann.points,
        closed=closed,
        edge_tolerance=edge_tolerance,
    )
