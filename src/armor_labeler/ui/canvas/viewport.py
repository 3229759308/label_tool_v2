"""Reversible image <-> widget coordinate transform with zoom, pan, and auto-fit tracking."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF


@dataclass(slots=True)
class CanvasViewport:
    """Tracks image size, zoom factor, pan offset, and auto-fit mode independent of rendering."""

    image_width: int = 0
    image_height: int = 0
    zoom: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    auto_fit: bool = True
    min_zoom: float = 0.015
    max_zoom: float = 40.0

    def set_image_size(self, width: int, height: int) -> None:
        self.image_width = max(0, int(width))
        self.image_height = max(0, int(height))

    def fit_to_view(self, view_width: int, view_height: int, margin: float = 24.0) -> None:
        self.auto_fit = True
        if self.image_width <= 0 or self.image_height <= 0:
            return
        avail_w = max(1.0, float(view_width) - margin * 2.0)
        avail_h = max(1.0, float(view_height) - margin * 2.0)
        scale = min(avail_w / self.image_width, avail_h / self.image_height)
        self.zoom = min(max(scale, self.min_zoom), self.max_zoom)
        self.offset_x = (view_width - self.image_width * self.zoom) * 0.5
        self.offset_y = (view_height - self.image_height * self.zoom) * 0.5

    def image_to_widget(self, ix: float, iy: float) -> QPointF:
        return QPointF(ix * self.zoom + self.offset_x, iy * self.zoom + self.offset_y)

    def widget_to_image(self, pos: QPointF) -> tuple[float, float]:
        inv = 1.0 / max(self.zoom, 1e-6)
        return (pos.x() - self.offset_x) * inv, (pos.y() - self.offset_y) * inv

    def zoom_at(self, anchor_widget: QPointF, factor: float) -> None:
        self.auto_fit = False
        ix, iy = self.widget_to_image(anchor_widget)
        new_zoom = min(max(self.zoom * factor, self.min_zoom), self.max_zoom)
        self.zoom = new_zoom
        self.offset_x = anchor_widget.x() - ix * self.zoom
        self.offset_y = anchor_widget.y() - iy * self.zoom

    def pan(self, dx: float, dy: float) -> None:
        self.auto_fit = False
        self.offset_x += dx
        self.offset_y += dy
