"""Exporter for normalized 17-column YOLO-Pose labels (rejects out-of-bounds or degenerate boxes)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...domain.geometry import corners_bounding_box, has_out_of_bounds_points
from ...domain.models import Annotation, ExportFormat
from ...domain.presets import PresetSpec


class YoloPoseExporter:
    """Write `combined_class cx cy w h x0 y0 2 x1 y1 2 x2 y2 2 x3 y3 2` normalized to [0, 1]."""

    format_id: str = ExportFormat.YOLO_POSE.value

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
                    f"YOLO-Pose export rejects out-of-bounds points (annotation {ann.id}); "
                    "use custom-head-pixels format or adjust points inside image bounds."
                )
            xmin, ymin, xmax, ymax = corners_bounding_box(ann.points)
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"YOLO-Pose export rejects degenerate bounding box ({ann.id})")
            cx = (xmin + xmax) / (2.0 * w)
            cy = (ymin + ymax) / (2.0 * h)
            combined_cls = ann.color_id * preset.num_classes + ann.class_id
            kpts = " ".join(f"{x / w:.6f} {y / h:.6f} 2" for x, y in ann.points)
            lines.append(f"{combined_cls} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f} {kpts}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = ("\n".join(lines) + "\n") if lines else ""
        output_path.write_text(content, encoding="utf-8")
