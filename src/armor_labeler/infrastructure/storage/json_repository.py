"""Native JSON annotation repository (100% backward-compatible with legacy v1 & v2 JSON files)."""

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
    """Stores one lossless JSON file per image preserving relative directory and full suffix.

    Supports both:
    - Legacy v1 format: `{"schema_version": 1, "image": {"relative_path", "width", "height"}, ...}`
    - Flat v2 format: `{"schema_version": 2, "image_width", "image_height", ...}`
    Always writes canonical structured JSON with `image: {relative_path, width, height}` and
    `created_at` / `updated_at` timestamps while backing up previous versions to `.json.bak`.
    """

    def __init__(
        self,
        labels_dir: Path,
        default_legacy_preset_id: str = "armor_corners",
        *,
        sidecar: bool = False,
    ):
        self.labels_dir = labels_dir.expanduser().resolve()
        self.default_legacy_preset_id = default_legacy_preset_id
        self.sidecar = sidecar

    def label_path_for(self, relative_image: Path) -> Path:
        target = self.labels_dir / f"{relative_image.as_posix()}.json"
        if not target.resolve().is_relative_to(self.labels_dir):
            raise ValueError(f"Label path escapes labels_dir: {target}")
        return target

    def exists(self, relative_image: Path) -> bool:
        return self.label_path_for(relative_image).is_file()

    def _parse_image_header(
        self, raw: dict[str, Any], relative_image: Path, label_file: Path
    ) -> tuple[int, int]:
        image_block = raw.get("image")
        if isinstance(image_block, dict):
            rel_str = image_block.get("relative_path")
            if rel_str is not None:
                allowed = (
                    {relative_image.as_posix(), relative_image.name}
                    if self.sidecar
                    else {relative_image.as_posix()}
                )
                if str(rel_str) not in allowed:
                    raise ValueError(
                        f"Label relative_path '{rel_str}' does not match "
                        f"'{relative_image.as_posix()}'"
                    )
            width = validate_int(image_block["width"], "image.width", 1)
            height = validate_int(image_block["height"], "image.height", 1)
            return width, height
        if "image_width" in raw and "image_height" in raw:
            width = validate_int(raw["image_width"], "image_width", 1)
            height = validate_int(raw["image_height"], "image_height", 1)
            return width, height
        raise ValueError(f"Missing image dimensions in label file: {label_file}")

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

        version = validate_int(raw.get("schema_version", 1), "schema_version", 1, SCHEMA_VERSION)
        del version
        width, height = self._parse_image_header(raw, relative_image, label_file)

        reviewed_raw = raw.get("reviewed", False)
        if not isinstance(reviewed_raw, bool):
            raise ValueError(f"'reviewed' must be boolean in {label_file}")
        reviewed = reviewed_raw

        empty_preset_id = raw.get("empty_preset_id")
        if empty_preset_id is not None:
            empty_preset_id = str(empty_preset_id)

        raw_anns = raw.get("annotations", [])
        if not isinstance(raw_anns, list):
            raise ValueError(f"'annotations' must be a list in {label_file}")

        annotations: list[Annotation] = []
        seen_ids: set[str] = set()
        for item in raw_anns:
            if not isinstance(item, dict):
                raise ValueError(f"Each annotation entry must be a JSON object in {label_file}")
            preset_id = str(item.get("preset_id") or self.default_legacy_preset_id)
            ann_id = str(item.get("id") or uuid4())
            if ann_id in seen_ids:
                raise ValueError(f"Duplicate annotation id '{ann_id}' in {label_file}")
            seen_ids.add(ann_id)

            ann = Annotation(
                id=ann_id,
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
        seen_ids: set[str] = set()
        for ann in doc.annotations:
            if ann.id in seen_ids:
                raise ValueError(f"Cannot save duplicate annotation id '{ann.id}'")
            seen_ids.add(ann.id)
            if ann.preset_id in presets:
                ann.validate_against(presets.get(ann.preset_id))

        label_file = self.label_path_for(doc.relative_path)
        created_at: str | None = None
        if label_file.is_file():
            # Validate existing sidecar before replacing so a corrupt JSON is never silently overwritten
            self.load(doc.image_path, doc.relative_path, presets)
            prev_raw = json.loads(label_file.read_text(encoding="utf-8"))
            if isinstance(prev_raw, dict):
                created_at = prev_raw.get("created_at")

        now = datetime.now(UTC).isoformat()
        stored_rel_path = doc.relative_path.name if self.sidecar else doc.relative_path.as_posix()
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "image": {
                "relative_path": stored_rel_path,
                "width": int(doc.width),
                "height": int(doc.height),
            },
            "reviewed": bool(doc.reviewed),
            "created_at": created_at or now,
            "updated_at": now,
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
        if doc.empty_preset_id:
            payload["empty_preset_id"] = doc.empty_preset_id

        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        atomic_write_text(label_file, text, backup=label_file.exists())
        return label_file
