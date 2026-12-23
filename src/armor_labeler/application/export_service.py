"""Zero-copy dataset export service generating training-ready labels and manifest.json."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..domain.models import ExportFormat, ExportResult, ImageDocument, ReviewStatus
from ..domain.ports import Exporter
from ..domain.presets import PresetRegistry, ShapeType
from .workspace_service import WorkspaceService


@dataclass(frozen=True, slots=True)
class ExportOptions:
    """User-configurable export options."""

    output_parent: Path
    corner_format: ExportFormat = ExportFormat.CUSTOM_10COL
    reviewed_only: bool = True
    relative_image_root: bool = True
    export_name: str | None = None


class ExportService:
    """Validates all eligible labels first, then writes per-preset labels + manifest.json.

    Never copies source images. Aborts cleanly if any label is corrupt or fails format validation.
    """

    def __init__(
        self,
        exporters: dict[str, Exporter],
        presets: PresetRegistry,
    ):
        self.exporters = exporters
        self.presets = presets

    def export(self, workspace: WorkspaceService, options: ExportOptions) -> ExportResult:
        # 1. Fail-fast check: refuse export if any label file is corrupt
        corrupt = [e for e in workspace.entries if e.status == ReviewStatus.CORRUPT]
        if corrupt:
            sample = ", ".join(str(e.relative_path) for e in corrupt[:5])
            raise ValueError(f"Cannot export while corrupt label files exist: {sample}")

        # 2. Load and filter eligible documents
        docs: list[ImageDocument] = []
        for entry in workspace.entries:
            if entry.status == ReviewStatus.UNSAVED:
                continue
            doc = workspace.load_document(entry.relative_path)
            if options.reviewed_only and not doc.reviewed:
                continue
            docs.append(doc)

        if not docs:
            raise ValueError("No eligible annotated images found to export")

        # 3. Group annotations per preset (supporting multi-preset images & empty reviewed images)
        preset_docs: dict[str, list[tuple[ImageDocument, list]]] = defaultdict(list)
        for doc in docs:
            if doc.annotations:
                by_preset: dict[str, list] = defaultdict(list)
                for ann in doc.annotations:
                    by_preset[ann.preset_id].append(ann)
                for pid, anns in by_preset.items():
                    preset_docs[pid].append((doc, anns))
            else:
                empty_pid = doc.empty_preset_id or "armor_v2"
                preset_docs[empty_pid].append((doc, []))

        stamp = (
            options.export_name
            or f"armor_export_{datetime.now(tz=UTC).astimezone().strftime('%Y%m%d_%H%M%S')}"
        )
        export_root = options.output_parent.expanduser().resolve() / stamp
        if export_root.exists():
            raise FileExistsError(f"Export directory already exists: {export_root}")

        export_root.mkdir(parents=True, exist_ok=False)

        manifest_paths: list[Path] = []
        total_annotations = 0

        for preset_id, items in sorted(preset_docs.items()):
            preset = self.presets.get(preset_id)
            fmt = (
                options.corner_format
                if preset.shape_type == ShapeType.CORNERS
                else ExportFormat.YOLO_DETECT
            )
            exporter = self.exporters[fmt.value]

            # If only one preset is exported, place manifest.json at export_root for direct model_train_v2 use
            preset_root = export_root if len(preset_docs) == 1 else (export_root / preset_id)
            labels_dir = preset_root / "labels"
            labels_dir.mkdir(parents=True, exist_ok=True)

            manifest_images: list[dict[str, Any]] = []
            for doc, anns in items:
                rel_label = Path("labels") / f"{doc.relative_path.as_posix()}.txt"
                label_file = preset_root / rel_label
                exporter.write_label_file(
                    output_path=label_file,
                    annotations=anns,
                    image_width=doc.width,
                    image_height=doc.height,
                    preset=preset,
                )
                total_annotations += len(anns)
                manifest_images.append(
                    {
                        "image": doc.relative_path.as_posix(),
                        "label": rel_label.as_posix(),
                        "reviewed": bool(doc.reviewed),
                    }
                )

            # Write classes.txt for YOLO formats
            if fmt in (ExportFormat.YOLO_POSE, ExportFormat.YOLO_DETECT):
                classes_lines = (
                    [f"{c}_{k}" for c in preset.color_names for k in preset.class_names]
                    if fmt == ExportFormat.YOLO_POSE
                    else (
                        list(preset.color_names)
                        if preset.has_selectable_color
                        else list(preset.class_names)
                    )
                )
                (preset_root / "classes.txt").write_text(
                    "\n".join(classes_lines) + "\n", encoding="utf-8"
                )

            if options.relative_image_root:
                image_root_str = Path(os.path.relpath(workspace.images_dir, preset_root)).as_posix()
            else:
                image_root_str = workspace.images_dir.as_posix()

            manifest_data = {
                "format": fmt.value,
                "preset_id": preset.preset_id,
                "image_root": image_root_str,
                "point_names": list(preset.point_names),
                "color_names": list(preset.color_names),
                "class_names": list(preset.class_names),
                "images": manifest_images,
            }
            manifest_file = preset_root / "manifest.json"
            manifest_file.write_text(
                json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            manifest_paths.append(manifest_file)

        return ExportResult(
            output_dir=export_root,
            manifest_paths=tuple(manifest_paths),
            exported_images=len(docs),
            exported_annotations=total_annotations,
            presets_exported=tuple(sorted(preset_docs.keys())),
        )
