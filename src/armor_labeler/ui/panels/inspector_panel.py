"""Right inspector panel for editing color, class, decimal 4-corner coordinates, and review state."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...domain.models import Annotation
from ...domain.presets import PresetRegistry, ShapeType


class InspectorPanel(QWidget):
    """Displays and edits attributes & exact decimal coordinates of the selected annotation."""

    color_changed = Signal(int)
    class_changed = Signal(int)
    point_edited = Signal(int, float, float)  # (corner_idx, x, y)
    rotate_start_clicked = Signal()
    reverse_order_clicked = Signal()
    duplicate_clicked = Signal()
    delete_clicked = Signal()
    reviewed_toggled = Signal(bool)

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets = presets
        self._updating = False

        self.reviewed_cb = QCheckBox("当前图片已复核")
        self.reviewed_cb.toggled.connect(self._on_reviewed_toggled)

        # Attribute group
        self.attr_group = QGroupBox("目标属性")
        attr_form = QFormLayout(self.attr_group)
        self.preset_label = QLabel("—")
        self.color_label = QLabel("颜色:")
        self.color_combo = QComboBox()
        self.color_combo.currentIndexChanged.connect(self._on_color_changed)
        self.class_label = QLabel("类别:")
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        attr_form.addRow("预设:", self.preset_label)
        attr_form.addRow(self.color_label, self.color_combo)
        attr_form.addRow(self.class_label, self.class_combo)

        # Decimal coordinate table
        self.coord_group = QGroupBox("角点原图像素坐标")
        coord_grid = QGridLayout(self.coord_group)
        self._point_labels: list[QLabel] = []
        self._spin_boxes: list[tuple[QDoubleSpinBox, QDoubleSpinBox]] = []
        for idx in range(4):
            lbl = QLabel(f"P{idx}")
            sx = QDoubleSpinBox()
            sy = QDoubleSpinBox()
            for sp in (sx, sy):
                sp.setRange(-10000.0, 50000.0)
                sp.setDecimals(2)
                sp.setSingleStep(1.0)
            sx.valueChanged.connect(lambda _v, i=idx: self._on_spin_changed(i))
            sy.valueChanged.connect(lambda _v, i=idx: self._on_spin_changed(i))
            coord_grid.addWidget(lbl, idx, 0)
            coord_grid.addWidget(sx, idx, 1)
            coord_grid.addWidget(sy, idx, 2)
            self._point_labels.append(lbl)
            self._spin_boxes.append((sx, sy))

        # Corner order & target action buttons
        order_row = QHBoxLayout()
        self.rotate_btn = QPushButton("起点轮换")
        self.rotate_btn.clicked.connect(self.rotate_start_clicked.emit)
        self.reverse_btn = QPushButton("反转点序")
        self.reverse_btn.clicked.connect(self.reverse_order_clicked.emit)
        order_row.addWidget(self.rotate_btn)
        order_row.addWidget(self.reverse_btn)

        action_row = QHBoxLayout()
        self.dup_btn = QPushButton("复制")
        self.dup_btn.clicked.connect(self.duplicate_clicked.emit)
        self.del_btn = QPushButton("删除 (Del)")
        self.del_btn.clicked.connect(self.delete_clicked.emit)
        action_row.addWidget(self.dup_btn)
        action_row.addWidget(self.del_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.reviewed_cb)
        layout.addWidget(self.attr_group)
        layout.addWidget(self.coord_group)
        layout.addLayout(order_row)
        layout.addLayout(action_row)
        layout.addStretch(1)

        self.set_annotation(None)

    def set_reviewed(self, reviewed: bool) -> None:
        self._updating = True
        self.reviewed_cb.setChecked(bool(reviewed))
        self._updating = False

    def set_annotation(self, ann: Annotation | None) -> None:
        self._updating = True
        has_ann = ann is not None
        self.attr_group.setEnabled(has_ann)
        self.coord_group.setEnabled(has_ann)
        self.dup_btn.setEnabled(has_ann)
        self.del_btn.setEnabled(has_ann)

        if ann is None:
            self.preset_label.setText("未选中目标")
            self.rotate_btn.setEnabled(False)
            self.reverse_btn.setEnabled(False)
            self._updating = False
            return

        preset = self.presets.get(ann.preset_id)
        self.preset_label.setText(preset.name)

        self.color_combo.clear()
        for idx, name in enumerate(preset.color_names):
            self.color_combo.addItem(f"{idx}: {name}", idx)
        self.color_combo.setCurrentIndex(min(ann.color_id, preset.num_colors - 1))
        self.color_label.setVisible(preset.has_selectable_color)
        self.color_combo.setVisible(preset.has_selectable_color)

        self.class_combo.clear()
        for idx, name in enumerate(preset.class_names):
            self.class_combo.addItem(f"{idx}: {name}", idx)
        self.class_combo.setCurrentIndex(min(ann.class_id, preset.num_classes - 1))
        self.class_label.setVisible(preset.has_selectable_class)
        self.class_combo.setVisible(preset.has_selectable_class)

        is_corners = preset.shape_type == ShapeType.CORNERS
        self.rotate_btn.setEnabled(is_corners)
        self.reverse_btn.setEnabled(is_corners)

        for idx, (x, y) in enumerate(ann.points):
            self._point_labels[idx].setText(preset.point_names[idx])
            sx, sy = self._spin_boxes[idx]
            sx.setValue(float(x))
            sy.setValue(float(y))

        self._updating = False

    def _on_reviewed_toggled(self, checked: bool) -> None:
        if not self._updating:
            self.reviewed_toggled.emit(checked)

    def _on_color_changed(self) -> None:
        if not self._updating and self.color_combo.currentData() is not None:
            self.color_changed.emit(int(self.color_combo.currentData()))

    def _on_class_changed(self) -> None:
        if not self._updating and self.class_combo.currentData() is not None:
            self.class_changed.emit(int(self.class_combo.currentData()))

    def _on_spin_changed(self, idx: int) -> None:
        if not self._updating:
            sx, sy = self._spin_boxes[idx]
            self.point_edited.emit(idx, float(sx.value()), float(sy.value()))
