"""Thin QThread workers delegating all work to AutoLabelService with cooperative CancelToken."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ...application.autolabel_service import AutoLabelService
from ...application.settings_service import InferenceSettings
from ...application.workspace_service import WorkspaceService
from ...domain.ports import CancelToken


class SingleInferenceWorker(QThread):
    """Runs single-image pre-labeling off the GUI thread."""

    finished_item = Signal(object)  # AutoLabelItemResult
    failed = Signal(str)

    def __init__(
        self,
        service: AutoLabelService,
        image_path: Path,
        relative_path: Path,
        settings: InferenceSettings,
        preset_id: str,
    ):
        super().__init__()
        self.service = service
        self.image_path = image_path
        self.relative_path = relative_path
        self.settings = settings
        self.preset_id = preset_id

    def run(self) -> None:
        try:
            res = self.service.predict_single(
                self.image_path, self.relative_path, self.settings, self.preset_id
            )
            self.finished_item.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchInferenceWorker(QThread):
    """Runs unsaved-only batch pre-labeling with cooperative CancelToken & manual-edit guard."""

    progress = Signal(int, int, object)  # (done, total, AutoLabelItemResult)
    finished_batch = Signal(object)  # AutoLabelBatchSummary
    failed = Signal(str)

    def __init__(
        self,
        service: AutoLabelService,
        workspace: WorkspaceService,
        settings: InferenceSettings,
        preset_id: str,
        should_skip_fn: Callable[[Path], bool] | None = None,
    ):
        super().__init__()
        self.service = service
        self.workspace = workspace
        self.settings = settings
        self.preset_id = preset_id
        self.should_skip_fn = should_skip_fn
        self.cancel_token = CancelToken()

    def request_cancel(self) -> None:
        self.cancel_token.cancel()

    def run(self) -> None:
        try:
            summary = self.service.run_batch_unsaved(
                workspace=self.workspace,
                settings=self.settings,
                preset_id=self.preset_id,
                cancel_token=self.cancel_token,
                on_progress=lambda i, total, item: self.progress.emit(i, total, item),
                should_skip_fn=self.should_skip_fn,
            )
            self.finished_batch.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))
