"""Right inspector panel: target list, color/class attributes (plus new defaults), 3-decimal coords."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from ...domain.geometry import validate_quad_geometry
from ...domain.models import Annotation
from ...domain.presets import PresetRegistry, ShapeType
from ..theme import annotation_color


class InspectorPanel(QWidget):
    """Displays target list, independent color/class, 3-decimal 4-corner table, and review toggles."""

    target_selected = Signal(object)  # annotation_id | None
    color_changed = Signal(int)
    class_changed = Signal(int)
    point_edited = Signal(int, float, float)  # (corner_idx, x, y)
    rotate_start_clicked = Signal()
    reverse_order_clicked = Signal()
    auto_order_clicked = Signal()
    duplicate_clicked = Signal()
    delete_clicked = Signal()
    allow_oob_toggled = Signal(bool)
    show_names_toggled = Signal(bool)
    show_loupe_toggled = Signal(bool)
    reviewed_toggled = Signal(bool)

    def __init__(self, presets: PresetRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self.presets = presets
        self._updating = False
        self._active_preset_id: str = presets.all()[0].preset_id

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        layout.addWidget(QLabel("目标 / 独立颜色与类别"))
        self.targets_list = QListWidget()
        self.targets_list.setMinimumHeight(110)
        self.targets_list.setMaximumHeight(220)
        self.targets_list.currentRowChanged.connect(self._on_target_row_changed)
        layout.addWidget(self.targets_list)

        attr_form = QFormLayout()
        self.color_label = QLabel("颜色分支")
        self.color_combo = QComboBox()
        self.color_combo.currentIndexChanged.connect(self._on_color_changed)
        self.class_label = QLabel("类别分支")
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        attr_form.addRow(self.color_label, self.color_combo)
        attr_form.addRow(self.class_label, self.class_combo)
        layout.addLayout(attr_form)

        self.details_label = QLabel("无选中目标；下方类别作为新建默认值。")
        self.details_label.setWordWrap(True)
        layout.addWidget(self.details_label)

        self.geometry_warning_label = QLabel()
        self.geometry_warning_label.setWordWrap(True)
        self.geometry_warning_label.setStyleSheet(
            "color: #ffb4b4; padding: 6px 8px; background: #471c20; "
            "border: 1px solid #d94854; border-radius: 4px; font-weight: 600;"
        )
        self.geometry_warning_label.setVisible(False)
        layout.addWidget(self.geometry_warning_label)

        self.coord_table = QTableWidget(4, 2)
        self.coord_table.setHorizontalHeaderLabels(["X / px", "Y / px"])
        self.coord_table.setVerticalHeaderLabels(["0 LT", "1 LB", "2 RB", "3 RT"])
        self.coord_table.setMaximumHeight(176)
        self.coord_table.horizontalHeader().setStretchLastSection(True)
        self._spin_boxes: list[tuple[QDoubleSpinBox, QDoubleSpinBox]] = []
        for idx in range(4):
            sx = QDoubleSpinBox()
            sy = QDoubleSpinBox()
            for sp in (sx, sy):
                sp.setRange(-1e7, 1e7)
                sp.setDecimals(3)
                sp.setSingleStep(1.0)
                sp.setKeyboardTracking(False)
            sx.valueChanged.connect(lambda _v, i=idx: self._on_spin_changed(i))
            sy.valueChanged.connect(lambda _v, i=idx: self._on_spin_changed(i))
            self.coord_table.setCellWidget(idx, 0, sx)
            self.coord_table.setCellWidget(idx, 1, sy)
            self._spin_boxes.append((sx, sy))
        layout.addWidget(self.coord_table)

        order_row = QHBoxLayout()
        self.rotate_btn = QPushButton("起点轮换")
        self.rotate_btn.clicked.connect(self.rotate_start_clicked.emit)
        self.reverse_btn = QPushButton("反转点序")
        self.reverse_btn.clicked.connect(self.reverse_order_clicked.emit)
        self.auto_order_btn = QPushButton("自动重排 [O]")
        self.auto_order_btn.setToolTip("按几何位置一键修正为标准 LT→LB→RB→RT 点序 (快捷键 O)")
        self.auto_order_btn.clicked.connect(self.auto_order_clicked.emit)
        order_row.addWidget(self.rotate_btn)
        order_row.addWidget(self.reverse_btn)
        order_row.addWidget(self.auto_order_btn)
        layout.addLayout(order_row)

        action_row = QHBoxLayout()
        self.dup_btn = QPushButton("复制目标")
        self.dup_btn.clicked.connect(self.duplicate_clicked.emit)
        self.del_btn = QPushButton("删除目标")
        self.del_btn.clicked.connect(self.delete_clicked.emit)
        action_row.addWidget(self.dup_btn)
        action_row.addWidget(self.del_btn)
        layout.addLayout(action_row)

        self.oob_cb = QCheckBox("允许点位超出图片（截断目标）")
        self.oob_cb.setChecked(True)
        self.oob_cb.toggled.connect(self._on_oob_toggled)
        layout.addWidget(self.oob_cb)

        self.show_names_cb = QCheckBox("显示目标名称")
        self.show_names_cb.setChecked(True)
        self.show_names_cb.toggled.connect(self._on_show_names_toggled)
        layout.addWidget(self.show_names_cb)

        self.show_loupe_cb = QCheckBox("放大镜与十字准星 [L]")
        self.show_loupe_cb.setChecked(True)
        self.show_loupe_cb.setToolTip(
            "新建或拖拽角点时显示全屏十字准星与自适应放大镜（默认 10×，至少为画布 3×）；\n"
            "• 按住 Shift：狙击降速，放大镜内 1:1 像素手感精细瞄准\n"
            "• Ctrl+滚轮：自由调节放大镜倍率（4× ~ 32×）\n"
            "• 按住 Alt：曝光增强时临时查看原图亮度"
        )
        self.show_loupe_cb.toggled.connect(self._on_show_loupe_toggled)
        layout.addWidget(self.show_loupe_cb)

        self.reviewed_cb = QCheckBox("当前图片已复核（含确认无目标）")
        self.reviewed_cb.toggled.connect(self._on_reviewed_toggled)
        layout.addWidget(self.reviewed_cb)

        self.preset_hint = QLabel()
        self.preset_hint.setWordWrap(True)
        self.preset_hint.setStyleSheet(
            "color: #a0aebe; padding: 8px; background: #18212e; border-radius: 5px;"
        )
        layout.addWidget(self.preset_hint)

        self._sync_target_state(None, (0, 0))

    def set_targets(
        self,
        annotations: Sequence[Annotation],
        selected_id: str | None,
    ) -> None:
        self._updating = True
        self.targets_list.clear()
        sel_row = -1
        for i, ann in enumerate(annotations):
            preset = self.presets.get(ann.preset_id)
            parts: list[str] = []
            if preset.has_selectable_color and ann.color_id < preset.num_colors:
                parts.append(preset.color_names[ann.color_id])
            if preset.shape_type == ShapeType.CORNERS and ann.class_id < preset.num_classes:
                parts.append(preset.class_names[ann.class_id])
            if not parts:
                parts.append(preset.color_names[0])
            shape_tag = "方框" if preset.shape_type == ShapeType.BBOX else "角点"
            warn_prefix = (
                "⚠ "
                if preset.shape_type == ShapeType.CORNERS and validate_quad_geometry(ann.points)
                else ""
            )
            item = QListWidgetItem(f"{warn_prefix}{i + 1} · {' / '.join(parts)} · {shape_tag}")
            item.setData(Qt.ItemDataRole.UserRole, ann.id)
            item.setForeground(annotation_color(ann.color_id, ann.preset_id))
            self.targets_list.addItem(item)
            if ann.id == selected_id:
                sel_row = i
        self.targets_list.setCurrentRow(sel_row)
        self._updating = False

    def set_active_preset(self, preset_id: str, defaults: tuple[int, int]) -> None:
        self._active_preset_id = preset_id
        preset = self.presets.get(preset_id)
        if preset_id == "bbox_single":
            self.preset_hint.setText("单目标框：只需画框，导出为单类别 YOLO 检测格式。")
        elif preset.shape_type == ShapeType.BBOX:
            self.preset_hint.setText("双色方框：蓝/红二选一，输出 color_id cx cy w h（归一化）。")
        else:
            self.preset_hint.setText(
                f"角点预设（{preset.name}）：独立颜色、类别与 4 原图像素角点，支持 10 列 TXT 或 YOLO-Pose 导出。"
            )
        # Refresh combos when no target is selected
        if self.targets_list.currentRow() < 0:
            self._sync_target_state(None, defaults)

    def set_reviewed(self, reviewed: bool) -> None:
        self._updating = True
        self.reviewed_cb.setChecked(bool(reviewed))
        self._updating = False

    def set_options(self, *, allow_oob: bool, show_names: bool, show_loupe: bool = True) -> None:
        self._updating = True
        self.oob_cb.setChecked(bool(allow_oob))
        self.show_names_cb.setChecked(bool(show_names))
        self.show_loupe_cb.setChecked(bool(show_loupe))
        self._updating = False

    def set_annotation(self, ann: Annotation | None, defaults: tuple[int, int] = (0, 0)) -> None:
        self._sync_target_state(ann, defaults)

    def _sync_target_state(self, ann: Annotation | None, defaults: tuple[int, int]) -> None:
        self._updating = True
        preset_id = ann.preset_id if ann is not None else self._active_preset_id
        preset = self.presets.get(preset_id)
        is_corners = preset.shape_type == ShapeType.CORNERS

        self.color_combo.clear()
        for idx, name in enumerate(preset.color_names):
            self.color_combo.addItem(f"{idx} · {name}", idx)
        self.color_label.setVisible(preset.has_selectable_color)
        self.color_combo.setVisible(preset.has_selectable_color)

        self.class_combo.clear()
        for idx, name in enumerate(preset.class_names):
            self.class_combo.addItem(f"{idx} · {name}", idx)
        self.class_label.setVisible(is_corners and preset.has_selectable_class)
        self.class_combo.setVisible(is_corners and preset.has_selectable_class)

        self.coord_table.setVerticalHeaderLabels(
            [f"{i} {name}" for i, name in enumerate(preset.point_names)]
        )

        has_ann = ann is not None
        self.dup_btn.setEnabled(has_ann)
        self.del_btn.setEnabled(has_ann)
        self.rotate_btn.setEnabled(has_ann and is_corners)
        self.reverse_btn.setEnabled(has_ann and is_corners)
        self.auto_order_btn.setEnabled(has_ann and is_corners)

        if ann is not None:
            self.color_combo.setCurrentIndex(min(ann.color_id, preset.num_colors - 1))
            self.class_combo.setCurrentIndex(min(ann.class_id, preset.num_classes - 1))
            score = f" · score {ann.confidence:.4f}" if ann.confidence is not None else ""
            self.details_label.setText(f"{preset.name} · {ann.source.value}{score} · {ann.id[:8]}")
            issues = validate_quad_geometry(ann.points) if is_corners else ()
            if issues:
                self.geometry_warning_label.setText(self._format_geometry_warning(issues))
                self.geometry_warning_label.setVisible(True)
            else:
                self.geometry_warning_label.setVisible(False)
        else:
            def_col, def_cls = defaults
            self.color_combo.setCurrentIndex(min(max(0, def_col), preset.num_colors - 1))
            self.class_combo.setCurrentIndex(min(max(0, def_cls), preset.num_classes - 1))
            hint = "仅需画目标框。" if preset_id == "bbox_single" else "下方属性作为新建默认值。"
            self.details_label.setText(f"新建预设：{preset.name}；{hint}")
            self.geometry_warning_label.setVisible(False)

        for idx in range(4):
            sx, sy = self._spin_boxes[idx]
            sx.setEnabled(has_ann)
            sy.setEnabled(has_ann)
            if ann is not None:
                sx.setValue(float(ann.points[idx][0]))
                sy.setValue(float(ann.points[idx][1]))
            else:
                sx.setValue(0.0)
                sy.setValue(0.0)

        self._updating = False

    def _on_target_row_changed(self, row: int) -> None:
        if self._updating:
            return
        if row < 0:
            self.target_selected.emit(None)
            return
        item = self.targets_list.item(row)
        self.target_selected.emit(item.data(Qt.ItemDataRole.UserRole) if item else None)

    def _on_reviewed_toggled(self, checked: bool) -> None:
        if not self._updating:
            self.reviewed_toggled.emit(checked)

    def _on_oob_toggled(self, checked: bool) -> None:
        if not self._updating:
            self.allow_oob_toggled.emit(checked)

    @staticmethod
    def _format_geometry_warning(issues: tuple[str, ...]) -> str:
        reasons: list[str] = []
        if "self_intersecting" in issues:
            reasons.append("四边形自交")
        if "degenerate" in issues:
            reasons.append("面积过小或顶点重合")
        if "wrong_order" in issues:
            reasons.append("点序非标准 LT→LB→RB→RT")
        return f"⚠ {' / '.join(reasons)}，请按 O 或点击“自动重排”修正"

    def _on_show_names_toggled(self, checked: bool) -> None:
        if not self._updating:
            self.show_names_toggled.emit(checked)

    def _on_show_loupe_toggled(self, checked: bool) -> None:
        if not self._updating:
            self.show_loupe_toggled.emit(checked)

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
