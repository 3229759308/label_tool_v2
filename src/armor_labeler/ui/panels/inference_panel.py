"""Full-tier inference control panel (mounted dynamically ONLY when inference plugins exist)."""

from __future__ import annotations

from pathlib import Path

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
from ...infrastructure.platform.paths import default_models_dir


class InferencePanel(QWidget):
    """Controls ONNX / OpenVINO pre-labeling with preprocess, output-space, and contract hints."""

    settings_changed = Signal(object)  # InferenceSettings
    infer_current_clicked = Signal()
    infer_batch_clicked = Signal()
    stop_clicked = Signal()

    def __init__(self, settings: InferenceSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._updating = False

        box = QGroupBox("自动预标注 (ONNX / OpenVINO)")
        form = QFormLayout(box)
        self._form = form

        self.provider_label = QLabel("尚未加载模型")
        self.provider_label.setWordWrap(True)
        form.addRow("推理后端", self.provider_label)

        model_row = QHBoxLayout()
        self.model_edit = QLineEdit(settings.model_path)
        self.model_edit.setPlaceholderText("选择 .onnx 或 OpenVINO .xml 模型")
        self.model_edit.editingFinished.connect(self._emit_settings)
        self.browse_btn = QPushButton("选择模型…")
        self.browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_edit, stretch=1)
        model_row.addWidget(self.browse_btn)
        form.addRow("模型文件", model_row)

        self.backend_combo = QComboBox()
        for val, label in (
            ("auto", "自动选择 (推荐)"),
            ("openvino", "OpenVINO CPU"),
            ("onnxruntime", "ONNX Runtime (GPU/CPU)"),
        ):
            self.backend_combo.addItem(label, val)
        self.backend_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("执行引擎", self.backend_combo)

        self.adapter_combo = QComboBox()
        for val, label in (
            ("auto", "自动识别模型格式"),
            ("armor_v2_11col", "v2 统一 11 列 (ONNX/OV)"),
            ("v8n_0726", "旧 v8n-0726 (21 通道)"),
            ("shenzhen_0526", "旧 Shenzhen-0526 (22 列)"),
        ):
            self.adapter_combo.addItem(label, val)
        self.adapter_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("模型协议", self.adapter_combo)

        self.preprocess_combo = QComboBox()
        self.preprocess_combo.addItem("Letterbox 等比例填充", "letterbox")
        self.preprocess_combo.addItem("直接缩放 (Stretch)", "stretch")
        self.preprocess_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("输入预处理", self.preprocess_combo)

        self.output_space_combo = QComboBox()
        self.output_space_combo.addItem("网络输入像素（还原原图）", "input")
        self.output_space_combo.addItem("原图像素（直接使用）", "original")
        self.output_space_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("模型输出坐标", self.output_space_combo)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.valueChanged.connect(self._emit_settings)
        form.addRow("置信度阈值", self.conf_spin)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.0, 1.0)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.valueChanged.connect(self._emit_settings)
        form.addRow("NMS IoU", self.iou_spin)

        self.single_mode_combo = QComboBox()
        self.single_mode_combo.addItem("智能追加（自动去重）", "dedup_append")
        self.single_mode_combo.addItem("替换旧预测（保留人工）", "replace_model")
        self.single_mode_combo.setToolTip(
            "单图推理与已有目标合并策略：\n"
            "• 智能追加：跳过与已有目标重合的候选，避免重复叠加\n"
            "• 替换旧预测：清除旧的模型预测并写入新结果，所有人工标注保持不动"
        )
        self.single_mode_combo.currentIndexChanged.connect(self._emit_settings)
        form.addRow("单图合并", self.single_mode_combo)

        self.infer_cur_btn = QPushButton("当前图推理 [I]")
        self.infer_cur_btn.clicked.connect(self.infer_current_clicked.emit)
        form.addRow(self.infer_cur_btn)

        self.infer_batch_btn = QPushButton("批量推理（仅未保存图片）")
        self.infer_batch_btn.clicked.connect(self.infer_batch_clicked.emit)
        form.addRow(self.infer_batch_btn)

        self.stop_btn = QPushButton("停止批量")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        form.addRow(self.stop_btn)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form.addRow(self.progress)

        self.contract_hint = QLabel()
        self.contract_hint.setWordWrap(True)
        self.contract_hint.setStyleSheet(
            "color: #a0aebe; padding: 8px; background: #18212e; border-radius: 5px;"
        )
        form.addRow(self.contract_hint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 6)
        layout.addWidget(box)

        self.sync_from_settings(settings)

    def sync_from_settings(self, settings: InferenceSettings) -> None:
        self._updating = True
        self._settings = settings
        self.model_edit.setText(settings.model_path)
        self._select_combo(self.backend_combo, settings.backend)
        self._select_combo(self.adapter_combo, settings.adapter)
        self._select_combo(self.preprocess_combo, settings.preprocess)
        self._select_combo(self.output_space_combo, settings.output_coordinates)
        self._select_combo(self.single_mode_combo, settings.single_infer_mode)
        self.conf_spin.setValue(float(settings.confidence))
        self.iou_spin.setValue(float(settings.iou))
        self._update_contract_hint()
        self._updating = False

    @staticmethod
    def _select_combo(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _update_contract_hint(self) -> None:
        adapter = str(self.adapter_combo.currentData() or "auto")
        show_custom_geo = adapter in ("auto", "v8n_0726")
        self._form.setRowVisible(self.preprocess_combo, show_custom_geo)
        self._form.setRowVisible(self.output_space_combo, show_custom_geo)

        if adapter == "armor_v2_11col":
            self.contract_hint.setText(
                "v2 11 列契约 · 640×640 RGB Letterbox (pad=114)\n"
                "输出 [1, N, 11]：xLT..yRT, class_id, color_id, conf\n"
                "自动逆映射回原图像素坐标"
            )
        elif adapter == "shenzhen_0526":
            self.contract_hint.setText(
                "Shenzhen 0526 · 640×640 左上贴图补黑\n"
                "输出 [1, 25200, 22] · 自动过滤未知类并还原原图像素"
            )
        elif adapter == "v8n_0726":
            coord = (
                "网络输入像素按预处理还原原图"
                if self.output_space_combo.currentData() == "input"
                else "直接采用模型原图坐标"
            )
            self.contract_hint.setText(
                f"旧 v8n-0726 · {self._settings.input_width}×{self._settings.input_height}\n"
                f"颜色 0:4 / 类别 4:13 / 点位 13:21\n{coord}"
            )
        else:
            self.contract_hint.setText(
                "自动识别模型输出契约（支持 v2 11 列 ONNX/OpenVINO、旧 v8n-0726 与 Shenzhen-0526）。\n"
                "所有保存标注均统一为原图像素坐标。"
            )

    def _initial_model_browse_path(self) -> str:
        configured = self.model_edit.text().strip()
        if configured:
            candidate = Path(configured).expanduser()
            if candidate.exists() or candidate.parent.is_dir():
                return str(candidate)
        return str(default_models_dir() or Path.cwd())

    def _browse_model(self) -> None:
        start = self._initial_model_browse_path()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择预标注模型 (.onnx 或 OpenVINO .xml)",
            start,
            "Model Files (*.onnx *.xml);;All Files (*)",
        )
        if path:
            self.model_edit.setText(path)
            self.set_provider_status("尚未加载新模型")
            self._emit_settings()

    def _emit_settings(self) -> None:
        if self._updating:
            return
        self._settings.model_path = self.model_edit.text().strip()
        self._settings.backend = str(self.backend_combo.currentData())
        self._settings.adapter = str(self.adapter_combo.currentData())
        self._settings.preprocess = str(self.preprocess_combo.currentData())
        self._settings.output_coordinates = str(self.output_space_combo.currentData())
        self._settings.single_infer_mode = str(self.single_mode_combo.currentData())
        self._settings.confidence = float(self.conf_spin.value())
        self._settings.iou = float(self.iou_spin.value())
        self._update_contract_hint()
        self.settings_changed.emit(self._settings)

    def set_provider_status(self, text: str) -> None:
        self.provider_label.setText(text)
        self.provider_label.setToolTip(text)

    def set_busy(self, busy: bool, total: int = 0) -> None:
        for widget in (
            self.infer_cur_btn,
            self.infer_batch_btn,
            self.browse_btn,
            self.backend_combo,
            self.adapter_combo,
            self.preprocess_combo,
            self.output_space_combo,
            self.single_mode_combo,
        ):
            widget.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.progress.setVisible(busy and total > 0)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(0)

    def set_progress(self, current: int, total: int) -> None:
        self.progress.setVisible(True)
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(current)
