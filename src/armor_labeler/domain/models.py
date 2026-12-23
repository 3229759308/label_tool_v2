"""Core domain entities for annotations, image documents, and export results."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from .geometry import is_axis_aligned_box
from .presets import PresetSpec, ShapeType
from .validators import validate_four_points, validate_int, validate_probability

SCHEMA_VERSION = 2
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

Point2D = tuple[float, float]


class AnnotationSource(StrEnum):
    MANUAL = "manual"
    MODEL = "model"


class BoxDrawMode(StrEnum):
    TWO_CLICKS = "two_clicks"
    DRAG = "drag"


class ReviewStatus(StrEnum):
    UNSAVED = "unsaved"
    PENDING = "pending"
    REVIEWED = "reviewed"
    CORRUPT = "corrupt"


class ExportFormat(StrEnum):
    CUSTOM_10COL = "custom-head-pixels"
    YOLO_POSE = "yolo-pose"
    YOLO_DETECT = "yolo-detect"


@dataclass(frozen=True, slots=True)
class Annotation:
    """Immutable single annotation instance in original image pixel coordinates."""

    preset_id: str
    color_id: int
    class_id: int
    points: tuple[Point2D, ...]
    id: str = field(default_factory=lambda: str(uuid4()))
    confidence: float | None = None
    source: AnnotationSource = AnnotationSource.MANUAL

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Annotation id must be a non-empty string")
        if not isinstance(self.preset_id, str) or not self.preset_id.strip():
            raise ValueError("preset_id must be a non-empty string")
        object.__setattr__(self, "color_id", validate_int(self.color_id, "color_id", 0))
        object.__setattr__(self, "class_id", validate_int(self.class_id, "class_id", 0))
        object.__setattr__(self, "points", validate_four_points(self.points))
        if self.confidence is not None:
            object.__setattr__(
                self, "confidence", validate_probability(self.confidence, "confidence")
            )
        if not isinstance(self.source, AnnotationSource):
            object.__setattr__(self, "source", AnnotationSource(str(self.source)))

    def validate_against(self, preset: PresetSpec) -> None:
        """Verify class/color bounds and rectangle invariant against a PresetSpec."""
        validate_int(self.color_id, "color_id", 0, preset.num_colors - 1)
        validate_int(self.class_id, "class_id", 0, preset.num_classes - 1)
        if preset.shape_type == ShapeType.BBOX and not is_axis_aligned_box(self.points):
            raise ValueError(
                f"Annotation '{self.id}' uses bbox preset '{preset.preset_id}' "
                "but points are not an axis-aligned rectangle in LT/LB/RB/RT order"
            )

    def with_updates(self, **changes: Any) -> Annotation:
        """Return a validated copy with updated fields."""
        payload = {
            "id": self.id,
            "preset_id": self.preset_id,
            "color_id": self.color_id,
            "class_id": self.class_id,
            "points": self.points,
            "confidence": self.confidence,
            "source": self.source,
        }
        payload.update(changes)
        return Annotation(**payload)


@dataclass(slots=True)
class ImageDocument:
    """In-memory annotation state for a single image file."""

    image_path: Path
    relative_path: Path
    width: int
    height: int
    annotations: list[Annotation] = field(default_factory=list)
    reviewed: bool = False
    empty_preset_id: str | None = None
    saved: bool = False

    @property
    def status(self) -> ReviewStatus:
        if not self.saved:
            return ReviewStatus.UNSAVED
        return ReviewStatus.REVIEWED if self.reviewed else ReviewStatus.PENDING


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Summary returned by ExportService after a successful dataset export."""

    output_dir: Path
    manifest_paths: tuple[Path, ...]
    exported_images: int
    exported_annotations: int
    presets_exported: tuple[str, ...]
