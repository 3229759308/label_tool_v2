"""Application layer: pure-Python use cases, Command undo stack, and orchestration."""

from .autolabel_service import (
    AutoLabelBatchSummary,
    AutoLabelItemResult,
    AutoLabelService,
    MergePredictionResult,
    merge_single_predictions,
)
from .commands import (
    AddAnnotationCommand,
    AppendAnnotationsCommand,
    Command,
    DeleteAnnotationCommand,
    ReplaceAnnotationCommand,
    ReplaceDocumentAnnotationsCommand,
    SetReviewedCommand,
    UndoStack,
)
from .export_service import ExportOptions, ExportService
from .settings_service import AppSettings, InferenceSettings, SettingsService
from .workspace_service import ImageEntry, WorkspaceService

__all__ = [
    "AddAnnotationCommand",
    "AppSettings",
    "AppendAnnotationsCommand",
    "AutoLabelBatchSummary",
    "AutoLabelItemResult",
    "AutoLabelService",
    "Command",
    "DeleteAnnotationCommand",
    "ExportOptions",
    "ExportService",
    "ImageEntry",
    "InferenceSettings",
    "MergePredictionResult",
    "ReplaceAnnotationCommand",
    "ReplaceDocumentAnnotationsCommand",
    "SetReviewedCommand",
    "SettingsService",
    "UndoStack",
    "WorkspaceService",
    "merge_single_predictions",
]
