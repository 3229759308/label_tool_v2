"""Validated JSON configuration editor dialog (presets, names, providers, thresholds)."""

from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ...application.settings_service import AppSettings
from ...domain.presets import PresetSpec


class ConfigDialog(QDialog):
    """Allows advanced users to inspect and edit settings & custom preset names with live validation."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("配置 / 预设与推理参数")
        self.resize(700, 660)
        self.result_settings: AppSettings | None = None

        layout = QVBoxLayout(self)
        hint = QLabel(
            "可在此调整自定义预设名称（custom_presets）、推理引擎参数（providers、cpu_threads、"
            "thread_spinning、scores_are_logits、score_mode、class_aware_nms 等）。\n"
            "保存前会严格校验所有字段，无效配置不会覆盖原文件。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.editor = QPlainTextEdit(json.dumps(settings.to_dict(), ensure_ascii=False, indent=2))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self.editor)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self) -> None:
        try:
            raw = json.loads(self.editor.toPlainText())
            validated = AppSettings.from_dict(raw)
            for pid, p_dict in validated.custom_presets.items():
                payload = dict(p_dict)
                payload.setdefault("preset_id", pid)
                PresetSpec.from_dict(payload)
        except Exception as exc:
            QMessageBox.warning(self, "配置无效", str(exc))
            return
        self.result_settings = validated
        self.accept()
