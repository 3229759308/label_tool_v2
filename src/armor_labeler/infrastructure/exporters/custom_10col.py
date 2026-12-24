"""Exporter for (2 + 2K)-column original-pixel ordered-point labels (10 cols for 4-corner armor)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...domain.models import Annotation, ExportFormat
from ...domain.presets import PresetSpec


class Custom10ColExporter:
    """Write `color_id class_id x0 y0 ... x{K-1} y{K-1}` per line in original image pixels."""

    format_id: str = ExportFormat.CUSTOM_POINTS.value

    def write_label_file(
        self,
        output_path: Path,
        annotations: Sequence[Annotation],
        image_width: int,
        image_height: int,
        preset: PresetSpec,
    ) -> None:
        del image_width, image_height
        lines: list[str] = []
        for ann in annotations:
            ann.validate_against(preset)
            coords = " ".join(f"{x:.4f} {y:.4f}" for x, y in ann.points)
            lines.append(f"{ann.color_id} {ann.class_id} {coords}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = ("\n".join(lines) + "\n") if lines else ""
        output_path.write_text(content, encoding="utf-8")
