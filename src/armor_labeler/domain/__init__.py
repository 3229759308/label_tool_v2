"""Pure domain layer: zero UI, OpenCV, or inference runtime dependencies."""

from .geometry import (
    box_points,
    clamp_points,
    corners_bounding_box,
    has_out_of_bounds_points,
    is_axis_aligned_box,
    move_box_corner,
    point_in_polygon,
    reverse_corners_order,
    rotate_corners_start,
    translate_points,
)
from .models import (
    Annotation,
    AnnotationSource,
    BoxDrawMode,
    ExportFormat,
    ExportResult,
    ImageDocument,
    Point2D,
    ReviewStatus,
)
from .ports import (
    AnnotationRepository,
    CancelToken,
    Exporter,
    InferenceBackend,
    ModelAdapter,
)
from .presets import BUILTIN_PRESETS, PresetRegistry, PresetSpec, ShapeType

__all__ = [
    "Annotation",
    "AnnotationRepository",
    "AnnotationSource",
    "BUILTIN_PRESETS",
    "BoxDrawMode",
    "CancelToken",
    "ExportFormat",
    "ExportResult",
    "Exporter",
    "ImageDocument",
    "InferenceBackend",
    "ModelAdapter",
    "Point2D",
    "PresetRegistry",
    "PresetSpec",
    "ReviewStatus",
    "ShapeType",
    "box_points",
    "clamp_points",
    "corners_bounding_box",
    "has_out_of_bounds_points",
    "is_axis_aligned_box",
    "move_box_corner",
    "point_in_polygon",
    "reverse_corners_order",
    "rotate_corners_start",
    "translate_points",
]
