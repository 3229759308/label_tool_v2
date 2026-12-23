"""Default exporter registry."""

from __future__ import annotations

from ...domain.ports import Exporter
from .custom_10col import Custom10ColExporter
from .yolo_detect import YoloDetectExporter
from .yolo_pose import YoloPoseExporter


def default_exporters() -> dict[str, Exporter]:
    exporters: list[Exporter] = [
        Custom10ColExporter(),
        YoloPoseExporter(),
        YoloDetectExporter(),
    ]
    return {exp.format_id: exp for exp in exporters}
