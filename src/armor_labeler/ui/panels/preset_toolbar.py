"""Format toolbar row for switching annotation presets, box drawing mode, and offline exposure."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from ...domain.exposure import (
    EXPOSURE_EV_MAX,
    EXPOSURE_EV_MIN,
    clamp_exposure_ev,
    exposure_gain,
)
from ...domain.models import BoxDrawMode
from ...domain.presets import PresetRegistry, ShapeType

_EXPOSURE_SLIDER_SCALE = 10  # 0.1 EV per slider tick
_EXPOSURE_TOOLTIP = (
    "离线曝光预览增强（0.0 ~ 6.0 EV，日常暗图推荐 2.0 ~ 4.0 EV）。\n"
    "开启“高光保护”时暗部装甲板数字按 2^EV 提亮，高亮灯条柔和压缩避免泛白变粗。\n"
    "仅改变画布显示亮度，不修改原图文件，也不影响自动预标注输入。\n"
    "快捷键：[ 降低 0.5 EV · ] 提高 0.5 EV · Ctrl+0 归零 · 按住 Alt 在放大镜中查看原图亮度"
)


class PresetToolbar(QWidget):
    """Controls active annotation preset, box drawing mode, and non-destructive offline exposure."""

    preset_changed = Signal(str)
    box_mode_changed = Signal(str)
    exposure_changed = Signal(float)
    exposure_highlight_protect_changed = Signal(bool)

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets = presets
        self._updating_exposure = False

        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("annotation_preset")
        self._populate_presets()
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self.box_mode_label = QLabel(" 方框操作 ")
        self.box_mode_combo = QComboBox()
        self.box_mode_combo.setObjectName("box_method")
        self.box_mode_combo.addItem("点击两个对角点", BoxDrawMode.TWO_CLICKS.value)
        self.box_mode_combo.addItem("按住左键拖拽", BoxDrawMode.DRAG.value)
        self.box_mode_combo.currentIndexChanged.connect(
            lambda: self.box_mode_changed.emit(str(self.box_mode_combo.currentData()))
        )

        self.format_hint = QLabel()

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        sep.setStyleSheet("color: #3a4656;")

        self.exposure_label = QLabel(" 离线曝光 ")
        self.exposure_label.setToolTip(_EXPOSURE_TOOLTIP)

        self.exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.exposure_slider.setObjectName("offline_exposure_slider")
        self.exposure_slider.setRange(
            round(EXPOSURE_EV_MIN * _EXPOSURE_SLIDER_SCALE),
            round(EXPOSURE_EV_MAX * _EXPOSURE_SLIDER_SCALE),
        )
        self.exposure_slider.setSingleStep(1)
        self.exposure_slider.setPageStep(5)
        self.exposure_slider.setFixedWidth(120)
        self.exposure_slider.setToolTip(_EXPOSURE_TOOLTIP)
        self.exposure_slider.valueChanged.connect(self._on_exposure_slider_changed)

        self.exposure_spin = QDoubleSpinBox()
        self.exposure_spin.setObjectName("offline_exposure_spin")
        self.exposure_spin.setRange(EXPOSURE_EV_MIN, EXPOSURE_EV_MAX)
        self.exposure_spin.setDecimals(1)
        self.exposure_spin.setSingleStep(0.2)
        self.exposure_spin.setPrefix("+")
        self.exposure_spin.setSuffix(" EV")
        self.exposure_spin.setFixedWidth(94)
        self.exposure_spin.setToolTip(_EXPOSURE_TOOLTIP)
        self.exposure_spin.valueChanged.connect(self._on_exposure_spin_changed)

        self.exposure_gain_label = QLabel("1.0×")
        self.exposure_gain_label.setFixedWidth(48)
        self.exposure_gain_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.exposure_gain_label.setToolTip(_EXPOSURE_TOOLTIP)

        self.exposure_protect_cb = QCheckBox("高光保护")
        self.exposure_protect_cb.setObjectName("offline_exposure_highlight_protect")
        self.exposure_protect_cb.setChecked(True)
        self.exposure_protect_cb.setToolTip(
            "暗部数字线性提亮，高亮灯条柔和压缩防止过曝泛白（取消勾选则退回纯线性截断）"
        )
        self.exposure_protect_cb.toggled.connect(self._on_exposure_protect_toggled)

        self.exposure_reset_btn = QPushButton("归零")
        self.exposure_reset_btn.setObjectName("offline_exposure_reset")
        self.exposure_reset_btn.setToolTip("重置离线曝光为 +0.0 EV (Ctrl+0)")
        self.exposure_reset_btn.clicked.connect(self._on_exposure_reset_clicked)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(QLabel(" 标注预设 "))
        layout.addWidget(self.preset_combo)
        layout.addWidget(self.box_mode_label)
        layout.addWidget(self.box_mode_combo)
        layout.addWidget(self.format_hint)
        layout.addSpacing(10)
        layout.addWidget(sep)
        layout.addSpacing(4)
        layout.addWidget(self.exposure_label)
        layout.addWidget(self.exposure_slider)
        layout.addWidget(self.exposure_spin)
        layout.addWidget(self.exposure_gain_label)
        layout.addWidget(self.exposure_protect_cb)
        layout.addWidget(self.exposure_reset_btn)
        layout.addStretch(1)

        self._sync_format_controls()
        self.set_exposure_ev(0.0)

    def _populate_presets(self) -> None:
        cur = self.preset_combo.currentData()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for spec in self.presets.all():
            self.preset_combo.addItem(spec.name, spec.preset_id)
        if cur is not None:
            idx = self.preset_combo.findData(cur)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        self.preset_combo.blockSignals(False)

    def refresh_presets(self, active_preset_id: str) -> None:
        self._populate_presets()
        self.set_preset(active_preset_id)

    def set_preset(self, preset_id: str) -> None:
        idx = self.preset_combo.findData(preset_id)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self._sync_format_controls()

    def set_box_mode(self, mode: str) -> None:
        idx = self.box_mode_combo.findData(mode)
        if idx >= 0:
            self.box_mode_combo.setCurrentIndex(idx)

    def set_exposure_ev(self, ev: float) -> None:
        clamped = round(clamp_exposure_ev(ev), 1)
        self._updating_exposure = True
        self.exposure_slider.setValue(round(clamped * _EXPOSURE_SLIDER_SCALE))
        self.exposure_spin.setValue(clamped)
        self._update_exposure_readout(clamped)
        self._updating_exposure = False

    def set_exposure_highlight_protect(self, enabled: bool) -> None:
        self._updating_exposure = True
        self.exposure_protect_cb.setChecked(bool(enabled))
        self._updating_exposure = False

    def _on_exposure_protect_toggled(self, checked: bool) -> None:
        if not self._updating_exposure:
            self.exposure_highlight_protect_changed.emit(bool(checked))

    def _update_exposure_readout(self, ev: float) -> None:
        gain = exposure_gain(ev)
        self.exposure_gain_label.setText(f"{gain:.1f}×")
        if ev > 0.0:
            self.exposure_gain_label.setStyleSheet("color: #ffd166; font-weight: 600;")
        else:
            self.exposure_gain_label.setStyleSheet("color: #9aa8b8;")
        self.exposure_reset_btn.setEnabled(ev > 0.0)

    def _on_exposure_slider_changed(self, raw_value: int) -> None:
        if self._updating_exposure:
            return
        ev = round(raw_value / _EXPOSURE_SLIDER_SCALE, 1)
        self._updating_exposure = True
        self.exposure_spin.setValue(ev)
        self._update_exposure_readout(ev)
        self._updating_exposure = False
        self.exposure_changed.emit(ev)

    def _on_exposure_spin_changed(self, value: float) -> None:
        if self._updating_exposure:
            return
        ev = round(clamp_exposure_ev(value), 1)
        self._updating_exposure = True
        self.exposure_slider.setValue(round(ev * _EXPOSURE_SLIDER_SCALE))
        self._update_exposure_readout(ev)
        self._updating_exposure = False
        self.exposure_changed.emit(ev)

    def _on_exposure_reset_clicked(self) -> None:
        if self.exposure_spin.value() > 0.0:
            self.set_exposure_ev(0.0)
            self.exposure_changed.emit(0.0)

    def _on_preset_changed(self) -> None:
        self._sync_format_controls()
        pid = self.preset_combo.currentData()
        if pid is not None:
            self.preset_changed.emit(str(pid))

    def _sync_format_controls(self) -> None:
        pid = self.preset_combo.currentData()
        if not pid:
            return
        preset = self.presets.get(str(pid))
        is_bbox = preset.shape_type == ShapeType.BBOX
        self.box_mode_label.setEnabled(is_bbox)
        self.box_mode_combo.setEnabled(is_bbox)
        if str(pid) == "bbox_single":
            self.format_hint.setText("  N 新建 · 只画目标框")
        elif is_bbox:
            self.format_hint.setText("  N 新建 · 方框输出双色检测格式")
        else:
            self.format_hint.setText("  N 新建 · 依次点击四个角点")
