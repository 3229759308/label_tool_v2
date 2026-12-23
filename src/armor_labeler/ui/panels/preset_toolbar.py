"""Top preset & drawing-mode toolbar shared identically between Lite and Full tiers."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from ...domain.models import BoxDrawMode
from ...domain.presets import PresetRegistry, ShapeType


class PresetToolbar(QWidget):
    """Controls active annotation preset, box drawing mode, and out-of-bounds allowance."""

    preset_changed = Signal(str)
    box_mode_changed = Signal(str)
    allow_oob_changed = Signal(bool)
    new_annotation_clicked = Signal()
    export_clicked = Signal()

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets = presets

        self.preset_combo = QComboBox()
        for spec in presets.all():
            self.preset_combo.addItem(spec.name, spec.preset_id)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self.box_mode_label = QLabel("画框方式:")
        self.box_mode_combo = QComboBox()
        self.box_mode_combo.addItem("两点点击", BoxDrawMode.TWO_CLICKS.value)
        self.box_mode_combo.addItem("按住拖拽", BoxDrawMode.DRAG.value)
        self.box_mode_combo.currentIndexChanged.connect(
            lambda: self.box_mode_changed.emit(str(self.box_mode_combo.currentData()))
        )

        self.oob_checkbox = QCheckBox("允许点位超出图片")
        self.oob_checkbox.setChecked(True)
        self.oob_checkbox.toggled.connect(self.allow_oob_changed.emit)

        self.new_btn = QPushButton("新建目标 (N)")
        self.new_btn.clicked.connect(self.new_annotation_clicked.emit)

        self.export_btn = QPushButton("导出数据集")
        self.export_btn.clicked.connect(self.export_clicked.emit)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.addWidget(QLabel("标注预设:"))
        layout.addWidget(self.preset_combo)
        layout.addWidget(self.box_mode_label)
        layout.addWidget(self.box_mode_combo)
        layout.addWidget(self.oob_checkbox)
        layout.addStretch(1)
        layout.addWidget(self.new_btn)
        layout.addWidget(self.export_btn)

        self._sync_box_mode_visibility()

    def set_preset(self, preset_id: str) -> None:
        idx = self.preset_combo.findData(preset_id)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self._sync_box_mode_visibility()

    def set_box_mode(self, mode: str) -> None:
        idx = self.box_mode_combo.findData(mode)
        if idx >= 0:
            self.box_mode_combo.setCurrentIndex(idx)

    def _on_preset_changed(self) -> None:
        self._sync_box_mode_visibility()
        pid = self.preset_combo.currentData()
        if pid is not None:
            self.preset_changed.emit(str(pid))

    def _sync_box_mode_visibility(self) -> None:
        pid = self.preset_combo.currentData()
        is_bbox = bool(pid and self.presets.get(str(pid)).shape_type == ShapeType.BBOX)
        self.box_mode_label.setVisible(is_bbox)
        self.box_mode_combo.setVisible(is_bbox)
