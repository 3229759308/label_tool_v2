"""Auto-labeling use cases (single image & batch unsaved-only) with cooperative cancellation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..domain.models import Annotation, ImageDocument
from ..domain.ports import CancelToken
from ..domain.presets import PresetRegistry, PresetSpec
from .settings_service import InferenceSettings
from .workspace_service import WorkspaceService


@dataclass(frozen=True, slots=True)
class AutoLabelItemResult:
    """Result emitted for each processed image during single or batch inference."""

    relative_path: Path
    image_width: int
    image_height: int
    annotations: tuple[Annotation, ...]
    provider: str
    error: str = ""


@dataclass(frozen=True, slots=True)
class AutoLabelBatchSummary:
    """Aggregate summary after a batch auto-label job completes or is cancelled."""

    processed: int
    saved: int
    skipped_existing: int
    failed: int
    cancelled: bool
    provider: str


class AutoLabelService:
    """Coordinates Full-tier inference plugins with WorkspaceService without touching Qt."""

    def __init__(
        self,
        predictor_fn: Callable[
            [np.ndarray, InferenceSettings, PresetSpec], tuple[list[Annotation], str]
        ],
        image_reader_fn: Callable[[Path], np.ndarray],
        presets: PresetRegistry,
    ):
        self._predict = predictor_fn
        self._read_image = image_reader_fn
        self.presets = presets

    def predict_single(
        self,
        image_path: Path,
        relative_path: Path,
        settings: InferenceSettings,
        preset_id: str,
    ) -> AutoLabelItemResult:
        preset = self.presets.get(preset_id)
        image_bgr = self._read_image(image_path)
        h, w = image_bgr.shape[:2]
        anns, provider = self._predict(image_bgr, settings, preset)
        return AutoLabelItemResult(
            relative_path=relative_path,
            image_width=w,
            image_height=h,
            annotations=tuple(anns),
            provider=provider,
        )

    def run_batch_unsaved(
        self,
        workspace: WorkspaceService,
        settings: InferenceSettings,
        preset_id: str,
        cancel_token: CancelToken,
        on_progress: Callable[[int, int, AutoLabelItemResult], Any] | None = None,
        should_skip_fn: Callable[[Path], bool] | None = None,
    ) -> AutoLabelBatchSummary:
        """Run inference ONLY on images without any existing label JSON (protects manual work)."""
        targets = workspace.unsaved_entries()
        skipped = len(workspace.entries) - len(targets)
        total = len(targets)
        preset = self.presets.get(preset_id)

        processed = 0
        saved = 0
        failed = 0
        provider = ""
        cancelled = False

        for idx, entry in enumerate(targets, 1):
            if cancel_token.is_cancelled:
                cancelled = True
                break
            # Re-check disk & active dirty state right before inference/commit to protect manual edits
            if workspace.repository.exists(entry.relative_path) or (
                should_skip_fn is not None and should_skip_fn(entry.relative_path)
            ):
                skipped += 1
                continue
            try:
                image_bgr = self._read_image(entry.image_path)
                h, w = image_bgr.shape[:2]
                anns, provider = self._predict(image_bgr, settings, preset)
                if workspace.repository.exists(entry.relative_path) or (
                    should_skip_fn is not None and should_skip_fn(entry.relative_path)
                ):
                    skipped += 1
                    continue
                doc = ImageDocument(
                    image_path=entry.image_path,
                    relative_path=entry.relative_path,
                    width=w,
                    height=h,
                    annotations=list(anns),
                    reviewed=False,
                    empty_preset_id=preset.preset_id if not anns else None,
                    saved=False,
                )
                workspace.save_document(doc)
                saved += 1
                item_res = AutoLabelItemResult(
                    relative_path=entry.relative_path,
                    image_width=w,
                    image_height=h,
                    annotations=tuple(anns),
                    provider=provider,
                )
            except Exception as exc:
                failed += 1
                item_res = AutoLabelItemResult(
                    relative_path=entry.relative_path,
                    image_width=0,
                    image_height=0,
                    annotations=(),
                    provider=provider,
                    error=str(exc),
                )
            processed += 1
            if on_progress is not None:
                on_progress(idx, total, item_res)

        return AutoLabelBatchSummary(
            processed=processed,
            saved=saved,
            skipped_existing=skipped,
            failed=failed,
            cancelled=cancelled,
            provider=provider,
        )
