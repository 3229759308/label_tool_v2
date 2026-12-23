"""Zero-copy atomic dataset export service generating training-ready labels and manifest.json."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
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
    """Stages all exported files in a temporary directory and publishes atomically on success.

    Never copies source images. Aborts and cleans up staging dir if any label fails validation.
    """

    def __init__(
        self,
        exporters: dict[str, Exporter],
        presets: PresetRegistry,
    ):
        self.exporters = exporters
        self.presets = presets

    def export(self, workspace: WorkspaceService, options: ExportOptions) -> ExportResult:
        corrupt = [e for e in workspace.entries if e.status == ReviewStatus.CORRUPT]
        if corrupt:
            sample = ", ".join(str(e.relative_path) for e in corrupt[:5])
            raise ValueError(f"Cannot export while corrupt label files exist: {sample}")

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

        output_parent = options.output_parent.expanduser().resolve()
        output_parent.mkdir(parents=True, exist_ok=True)
        stamp = (
            options.export_name
            or f"armor_export_{datetime.now(UTC).astimezone().strftime('%Y%m%d_%H%M%S_%f')}"
        )
        published_root = output_parent / stamp
        if published_root.exists():
            raise FileExistsError(f"Export directory already exists: {published_root}")

        staging_root = Path(tempfile.mkdtemp(prefix=".armor-export-", dir=output_parent))
        manifest_rel_paths: list[Path] = []
        total_annotations = 0

        try:
            for preset_id, items in sorted(preset_docs.items()):
                preset = self.presets.get(preset_id)
                fmt = (
                    options.corner_format
                    if preset.shape_type == ShapeType.CORNERS
                    else ExportFormat.YOLO_DETECT
                )
                exporter = self.exporters[fmt.value]

                single_preset = len(preset_docs) == 1
                preset_stage = staging_root if single_preset else (staging_root / preset_id)
                preset_final = published_root if single_preset else (published_root / preset_id)
                labels_dir = preset_stage / "labels"
                labels_dir.mkdir(parents=True, exist_ok=True)

                manifest_images: list[dict[str, Any]] = []
                for doc, anns in items:
                    rel_label = Path("labels") / f"{doc.relative_path.as_posix()}.txt"
                    exporter.write_label_file(
                        output_path=preset_stage / rel_label,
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
                    (preset_stage / "classes.txt").write_text(
                        "\n".join(classes_lines) + "\n", encoding="utf-8"
                    )

                # Compute image_root relative to the FINAL published directory, not the temp dir
                if options.relative_image_root:
                    image_root_str = Path(
                        os.path.relpath(workspace.images_dir, preset_final)
                    ).as_posix()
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
                manifest_stage = preset_stage / "manifest.json"
                manifest_stage.write_text(
                    json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                manifest_rel_paths.append(manifest_stage.relative_to(staging_root))

            staging_root.rename(published_root)
        except Exception:
            if staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)
            raise

        return ExportResult(
            output_dir=published_root,
            manifest_paths=tuple(published_root / rel for rel in manifest_rel_paths),
            exported_images=len(docs),
            exported_annotations=total_annotations,
            presets_exported=tuple(sorted(preset_docs.keys())),
        )
