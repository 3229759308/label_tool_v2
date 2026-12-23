"""Exporter for normalized 5-column YOLO detection labels (bbox_two_color / bbox_single)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...domain.geometry import corners_bounding_box, has_out_of_bounds_points
from ...domain.models import Annotation, ExportFormat
from ...domain.presets import PresetSpec


class YoloDetectExporter:
    """Write `class_or_color cx cy w h` normalized to [0, 1] for bounding-box presets."""

    format_id: str = ExportFormat.YOLO_DETECT.value

    def write_label_file(
        self,
        output_path: Path,
        annotations: Sequence[Annotation],
        image_width: int,
        image_height: int,
        preset: PresetSpec,
    ) -> None:
        w = float(image_width)
        h = float(image_height)
        lines: list[str] = []
        for ann in annotations:
            ann.validate_against(preset)
            if has_out_of_bounds_points(ann.points, image_width, image_height):
                raise ValueError(
                    f"YOLO detection export rejects out-of-bounds box (annotation {ann.id})"
                )
            xmin, ymin, xmax, ymax = corners_bounding_box(ann.points)
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"YOLO detection export rejects degenerate box ({ann.id})")
            cx = (xmin + xmax) / (2.0 * w)
            cy = (ymin + ymax) / (2.0 * h)
            label_id = ann.color_id if preset.has_selectable_color else ann.class_id
            lines.append(f"{label_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = ("\n".join(lines) + "\n") if lines else ""
        output_path.write_text(content, encoding="utf-8")
