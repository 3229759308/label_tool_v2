"""Native JSON annotation repository (100% backward-compatible with legacy v1 JSON files)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ...domain.models import SCHEMA_VERSION, Annotation, AnnotationSource, ImageDocument
from ...domain.presets import PresetRegistry
from ...domain.validators import validate_int
from .atomic_io import atomic_write_text


class JsonAnnotationRepository:
    """Stores one lossless JSON file per image preserving relative directory and full suffix."""

    def __init__(self, labels_dir: Path, default_legacy_preset_id: str = "armor_corners"):
        self.labels_dir = labels_dir.expanduser().resolve()
        self.default_legacy_preset_id = default_legacy_preset_id

    def label_path_for(self, relative_image: Path) -> Path:
        return self.labels_dir / f"{relative_image.as_posix()}.json"

    def exists(self, relative_image: Path) -> bool:
        return self.label_path_for(relative_image).is_file()

    def load(
        self,
        image_path: Path,
        relative_image: Path,
        presets: PresetRegistry,
    ) -> ImageDocument:
        label_file = self.label_path_for(relative_image)
        raw = json.loads(label_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Label file must contain a JSON object: {label_file}")

        width = validate_int(raw["image_width"], "image_width", 1)
        height = validate_int(raw["image_height"], "image_height", 1)
        reviewed = bool(raw.get("reviewed", False))
        empty_preset_id = raw.get("empty_preset_id")
        if empty_preset_id is not None:
            empty_preset_id = str(empty_preset_id)

        raw_anns = raw.get("annotations", [])
        if not isinstance(raw_anns, list):
            raise ValueError(f"'annotations' must be a list in {label_file}")

        annotations: list[Annotation] = []
        for item in raw_anns:
            if not isinstance(item, dict):
                raise ValueError(f"Each annotation entry must be a JSON object in {label_file}")
            # Legacy v1 JSON files omit preset_id -> map seamlessly to default_legacy_preset_id
            preset_id = str(item.get("preset_id") or self.default_legacy_preset_id)
            ann = Annotation(
                id=str(item.get("id") or uuid4()),
                preset_id=preset_id,
                color_id=item["color_id"],
                class_id=item["class_id"],
                points=item["points"],
                confidence=item.get("confidence"),
                source=AnnotationSource(str(item.get("source", "manual"))),
            )
            if preset_id in presets:
                ann.validate_against(presets.get(preset_id))
            annotations.append(ann)

        return ImageDocument(
            image_path=image_path,
            relative_path=relative_image,
            width=width,
            height=height,
            annotations=annotations,
            reviewed=reviewed,
            empty_preset_id=empty_preset_id,
            saved=True,
        )

    def save(self, doc: ImageDocument, presets: PresetRegistry) -> Path:
        for ann in doc.annotations:
            if ann.preset_id in presets:
                ann.validate_against(presets.get(ann.preset_id))

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "image": doc.relative_path.as_posix(),
            "image_width": int(doc.width),
            "image_height": int(doc.height),
            "reviewed": bool(doc.reviewed),
            "updated_at": datetime.now(UTC).isoformat(),
            "annotations": [
                {
                    "id": ann.id,
                    "preset_id": ann.preset_id,
                    "color_id": ann.color_id,
                    "class_id": ann.class_id,
                    "points": [[float(x), float(y)] for x, y in ann.points],
                    "confidence": ann.confidence,
                    "source": ann.source.value,
                }
                for ann in doc.annotations
            ],
        }
        if not doc.annotations and doc.empty_preset_id:
            payload["empty_preset_id"] = doc.empty_preset_id

        label_file = self.label_path_for(doc.relative_path)
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(label_file, text, backup=label_file.exists())
        return label_file
