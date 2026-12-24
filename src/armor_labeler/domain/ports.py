"""Abstract ports (Protocols) decoupling application services from infrastructure adapters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import Event
from typing import Any, Protocol

import numpy as np

from .models import Annotation, ImageDocument
from .presets import PresetRegistry, PresetSpec


class CancelToken:
    """Cooperative cancellation flag for background tasks (e.g. batch auto-labeling)."""

    def __init__(self) -> None:
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


class AnnotationRepository(Protocol):
    """Persistence contract for per-image native JSON documents."""

    def label_path_for(self, relative_image: Path) -> Path: ...

    def exists(self, relative_image: Path) -> bool: ...

    def load(
        self,
        image_path: Path,
        relative_image: Path,
        presets: PresetRegistry,
    ) -> ImageDocument: ...

    def save(self, doc: ImageDocument, presets: PresetRegistry) -> Path: ...


class Exporter(Protocol):
    """Contract for exporting annotations of a preset into a training label file."""

    format_id: str

    def write_label_file(
        self,
        output_path: Path,
        annotations: Sequence[Annotation],
        image_width: int,
        image_height: int,
        preset: PresetSpec,
    ) -> None: ...


class InferenceBackend(Protocol):
    """Contract for an execution runtime (OpenVINO CPU / ONNX Runtime CPU/DirectML/CUDA)."""

    @property
    def active_provider(self) -> str: ...

    @property
    def input_shape(self) -> tuple[int, ...]: ...

    @property
    def input_dtype(self) -> np.dtype: ...

    @property
    def metadata(self) -> dict[str, str]: ...

    def run(self, blob: np.ndarray) -> np.ndarray: ...


class ModelAdapter(Protocol):
    """Self-describing model plugin translating between BGR frames, tensors, and ordered points."""

    adapter_id: str
    display_name: str
    description: str
    default_preset_id: str
    supports_custom_geometry: bool
    provided_presets: tuple[PresetSpec, ...]

    def can_decode(
        self,
        raw_output: np.ndarray,
        metadata: dict[str, str],
    ) -> bool: ...

    def preprocess(
        self,
        image_bgr: np.ndarray,
        input_hw: tuple[int, int],
        config: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]: ...

    def decode(
        self,
        raw_output: np.ndarray,
        preprocess_meta: dict[str, Any],
        config: dict[str, Any],
        preset: PresetSpec,
    ) -> list[Annotation]: ...
