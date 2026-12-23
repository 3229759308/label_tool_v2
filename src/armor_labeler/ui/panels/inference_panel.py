"""Full-tier inference control panel (mounted dynamically ONLY when inference plugins exist)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...application.settings_service import InferenceSettings


class InferencePanel(QWidget):
    """Controls local ONNX / OpenVINO pre-labeling (single image & batch unsaved-only)."""

    settings_changed = Signal(object)  # InferenceSettings
    infer_current_clicked = Signal()
    infer_batch_clicked = Signal()
    stop_clicked = Signal()

    def __init__(self, settings: InferenceSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._updating = False

        box = QGroupBox("自动预标注 (Full 档)")
        form = QFormLayout(box)

        model_row = QHBoxLayout()
        self.model_edit = QLineEdit(settings.model_path)
        self.model_edit.setPlaceholderText("选择 .onnx 或 OpenVINO .xml 模型")
        self.model_edit.editingFinished.connect(self._emit_settings)
        self.browse_btn = QPushButton("浏览...")
        self.browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_edit, stretch=1)
        model_row.addWidget(self.browse_btn)
        form.addRow("模型:", model_row)

        self.backend_combo = QComboBox()
        for val, label in (
            ("auto", "自动选择 (推荐)"),
            ("openvino", "OpenVINO CPU"),
            ("onnxruntime", "ONNX Runtime (GPU/CPU)"),
        ):
            self.backend_combo.addItem(label, val)
        self._select_combo(self.backend_combo, settings.backend)
        self.backend_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("推理引擎:", self.backend_combo)

        self.adapter_combo = QComboBox()
        for val, label in (
            ("auto", "自动识别模型格式"),
            ("armor_v2_11col", "v2 统一 11 列 (ONNX/OV)"),
            ("v8n_0726", "旧 v8n-0726 (21 通道)"),
            ("shenzhen_0526", "旧 Shenzhen-0526 (22 列)"),
        ):
            self.adapter_combo.addItem(label, val)
        self._select_combo(self.adapter_combo, settings.adapter)
        self.adapter_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("模型协议:", self.adapter_combo)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(float(settings.confidence))
        self.conf_spin.valueChanged.connect(self._emit_settings)
        form.addRow("置信度:", self.conf_spin)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.05, 0.95)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(float(settings.iou))
        self.iou_spin.valueChanged.connect(self._emit_settings)
        form.addRow("NMS IoU:", self.iou_spin)

        self.provider_label = QLabel("尚未加载模型")
        self.provider_label.setWordWrap(True)
        form.addRow("运行后端:", self.provider_label)

        btn_row = QHBoxLayout()
        self.infer_cur_btn = QPushButton("预标注当前图 (I)")
        self.infer_cur_btn.clicked.connect(self.infer_current_clicked.emit)
        self.infer_batch_btn = QPushButton("批量推理(仅未保存)")
        self.infer_batch_btn.clicked.connect(self.infer_batch_clicked.emit)
        btn_row.addWidget(self.infer_cur_btn)
        btn_row.addWidget(self.infer_batch_btn)
        form.addRow(btn_row)

        self.stop_btn = QPushButton("停止推理")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        form.addRow(self.stop_btn)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form.addRow(self.progress)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 6)
        layout.addWidget(box)

    @staticmethod
    def _select_combo(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择预标注模型 (.onnx 或 OpenVINO .xml)",
            self.model_edit.text(),
            "Model Files (*.onnx *.xml);;All Files (*)",
        )
        if path:
            self.model_edit.setText(path)
            self._emit_settings()

    def _emit_settings(self) -> None:
        if self._updating:
            return
        self._settings.model_path = self.model_edit.text().strip()
        self._settings.backend = str(self.backend_combo.currentData())
        self._settings.adapter = str(self.adapter_combo.currentData())
        self._settings.confidence = float(self.conf_spin.value())
        self._settings.iou = float(self.iou_spin.value())
        self.settings_changed.emit(self._settings)

    def set_provider_status(self, text: str) -> None:
        self.provider_label.setText(text)

    def set_busy(self, busy: bool, total: int = 0) -> None:
        self.infer_cur_btn.setEnabled(not busy)
        self.infer_batch_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.progress.setVisible(busy and total > 0)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(0)

    def set_progress(self, current: int, total: int) -> None:
        self.progress.setVisible(True)
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(current)
