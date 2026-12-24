"""Lightweight MainWindow shell assembling dual toolbars, panels, dialogs, and safe async workflows."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..application.autolabel_service import (
    AutoLabelBatchSummary,
    AutoLabelItemResult,
    AutoLabelService,
    merge_single_predictions,
)
from ..application.commands import (
    AddAnnotationCommand,
    Command,
    DeleteAnnotationCommand,
    ReplaceAnnotationCommand,
    ReplaceDocumentAnnotationsCommand,
    SetReviewedCommand,
    UndoStack,
)
from ..application.export_service import ExportService
from ..application.settings_service import AppSettings, InferenceSettings, SettingsService
from ..application.workspace_service import WorkspaceService, default_labels_dir
from ..capabilities import AppCapabilities
from ..domain.exposure import EXPOSURE_EV_STEP, clamp_exposure_ev, exposure_gain
from ..domain.geometry import (
    auto_order_corners,
    move_box_corner,
    reverse_corners_order,
    rotate_corners_start,
    translate_points,
)
from ..domain.models import AnnotationSource, BoxDrawMode, ImageDocument
from ..domain.presets import PresetRegistry, PresetSpec, ShapeType
from ..infrastructure.platform.image_io import read_image_bgr, read_image_size
from ..infrastructure.platform.paths import default_datasets_dir, default_workspace_dir
from ..infrastructure.storage.json_repository import JsonAnnotationRepository
from .canvas import CanvasWidget
from .dialogs import ConfigDialog, ExportDialog, HelpDialog
from .panels import FileListPanel, InferencePanel, InspectorPanel, PresetToolbar
from .workers import BatchInferenceWorker, SingleInferenceWorker


class MainWindow(QMainWindow):
    """Thin desktop shell delegating all domain/storage/inference logic to application services."""

    def __init__(
        self,
        capabilities: AppCapabilities,
        presets: PresetRegistry,
        settings_service: SettingsService,
        export_service: ExportService,
        autolabel_service: AutoLabelService | None = None,
        clear_inference_cache_fn=None,
    ):
        super().__init__()
        self.capabilities = capabilities
        self.presets = presets
        self.settings_service = settings_service
        self.export_service = export_service
        self.autolabel_service = autolabel_service
        self._clear_cache = clear_inference_cache_fn

        self.settings: AppSettings = self.settings_service.load()
        self._apply_custom_presets()
        if self.settings.active_preset_id not in self.presets:
            self.settings.active_preset_id = self.presets.all()[0].preset_id

        self.workspace: WorkspaceService | None = None
        self.current_doc: ImageDocument | None = None
        self._dirty = False
        self.undo_stack = UndoStack()
        self._active_worker: SingleInferenceWorker | BatchInferenceWorker | None = None

        self.resize(1520, 930)
        self._update_window_title()

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(self.settings.autosave_ms)
        self._autosave_timer.timeout.connect(self.save_current_document)

        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(500)
        self._settings_timer.timeout.connect(self._persist_settings)

        self._build_ui()
        self._apply_initial_settings()
        self.statusBar().showMessage(
            f"打开图片文件夹；或使用 --images 指定输入目录。({capabilities.tier.upper()} 模式)"
        )

    def _apply_custom_presets(self) -> None:
        for pid, p_dict in self.settings.custom_presets.items():
            payload = dict(p_dict)
            payload.setdefault("preset_id", pid)
            self.presets.register(PresetSpec.from_dict(payload))

    def _build_ui(self) -> None:
        # Row 1: Action Toolbar
        action_tb = QToolBar("标注操作", self)
        action_tb.setMovable(False)
        self.addToolBar(action_tb)
        self._add_action(action_tb, "打开文件夹", "Ctrl+O", self.open_directory_dialog)
        self._add_action(
            action_tb, "保存", "Ctrl+S", lambda: self.save_current_document(force=True)
        )
        action_tb.addSeparator()
        self._add_action(action_tb, "上一张 [A]", "A", lambda: self.file_panel.step_selection(-1))
        self._add_action(action_tb, "下一张 [D]", "D", lambda: self.file_panel.step_selection(1))
        self.new_action = self._add_action(
            action_tb, "新建角点 [N]", "N", self._start_new_annotation
        )
        self._add_action(action_tb, "适应画布 [F]", "F", self._fit_canvas)
        self._add_action(action_tb, "撤销", "Ctrl+Z", self.undo)
        self._add_action(action_tb, "重做", "Ctrl+Shift+Z", self.redo)
        self._add_action(action_tb, "删除", "Delete", self._on_delete_selected)
        self._add_action(action_tb, "取消工具", "Escape", self._cancel_tool)
        action_tb.addSeparator()

        if self.capabilities.inference_available and self.autolabel_service is not None:
            self._add_action(action_tb, "当前图推理 [I]", "I", self.run_single_inference)
        self._add_action(action_tb, "配置", None, self.open_config_dialog)
        self._add_action(action_tb, "导出", None, self._open_export_dialog)
        self._add_action(action_tb, "帮助", "F1", self._show_help)

        # Row 2: Format / Preset Toolbar (always visible even when Row 1 overflows)
        self.addToolBarBreak()
        format_tb = QToolBar("标注格式", self)
        format_tb.setMovable(False)
        self.toolbar_panel = PresetToolbar(self.presets)
        self.toolbar_panel.preset_changed.connect(self._on_preset_changed)
        self.toolbar_panel.box_mode_changed.connect(self._on_box_mode_changed)
        self.toolbar_panel.exposure_changed.connect(self._on_exposure_changed)
        self.toolbar_panel.exposure_highlight_protect_changed.connect(
            self._on_exposure_highlight_protect_changed
        )
        format_tb.addWidget(self.toolbar_panel)
        self.addToolBar(format_tb)

        self._add_window_shortcut("[", lambda: self._step_exposure(-EXPOSURE_EV_STEP))
        self._add_window_shortcut("]", lambda: self._step_exposure(EXPOSURE_EV_STEP))
        self._add_window_shortcut("Ctrl+0", self._reset_exposure)

        # Left Panel: Virtualized File List + Labels Dir Switcher
        self.file_panel = FileListPanel()
        self.file_panel.image_selected.connect(self._on_select_image)
        self.file_panel.change_labels_dir_clicked.connect(self.choose_labels_dialog)
        self.file_panel.list_view.installEventFilter(self)

        # Center: Canvas Widget
        self.canvas = CanvasWidget(self.presets)
        self.canvas.command_requested.connect(self._apply_command)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.status_changed.connect(self.statusBar().showMessage)
        self.canvas.loupe_zoom_changed.connect(self._on_loupe_zoom_changed)
        self.canvas.installEventFilter(self)

        # Right Scrollable Sidebar: Inspector + Optional Full-tier Inference Panel
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(330)
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.inspector_panel = InspectorPanel(self.presets)
        self.inspector_panel.target_selected.connect(self._on_inspector_target_selected)
        self.inspector_panel.color_changed.connect(self._on_inspector_color)
        self.inspector_panel.class_changed.connect(self._on_inspector_class)
        self.inspector_panel.point_edited.connect(self._on_inspector_point_edited)
        self.inspector_panel.rotate_start_clicked.connect(self._on_rotate_corners)
        self.inspector_panel.reverse_order_clicked.connect(self._on_reverse_corners)
        self.inspector_panel.auto_order_clicked.connect(self._on_auto_order_corners)
        self.inspector_panel.duplicate_clicked.connect(self._on_duplicate_selected)
        self.inspector_panel.delete_clicked.connect(self._on_delete_selected)
        self.inspector_panel.allow_oob_toggled.connect(self._on_allow_oob_changed)
        self.inspector_panel.show_names_toggled.connect(self._on_show_names_changed)
        self.inspector_panel.show_loupe_toggled.connect(self._on_show_loupe_changed)
        self.inspector_panel.reviewed_toggled.connect(self._on_reviewed_toggled)
        self.inspector_panel.targets_list.installEventFilter(self)
        right_layout.addWidget(self.inspector_panel)

        self.inference_panel: InferencePanel | None = None
        if self.capabilities.inference_available and self.autolabel_service is not None:
            self.inference_panel = InferencePanel(self.settings.inference)
            self.inference_panel.settings_changed.connect(self._on_inference_settings_changed)
            self.inference_panel.infer_current_clicked.connect(self.run_single_inference)
            self.inference_panel.infer_batch_clicked.connect(self.run_batch_inference)
            self.inference_panel.stop_clicked.connect(self._stop_inference)
            right_layout.addWidget(self.inference_panel)

        right_layout.addStretch(1)
        right_scroll.setWidget(right_container)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.file_panel)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_scroll)
        splitter.setSizes([260, 910, 350])
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

    def _add_action(self, toolbar: QToolBar, label: str, shortcut: str | None, slot) -> QAction:
        act = QAction(label, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        toolbar.addAction(act)
        return act

    def _add_window_shortcut(self, shortcut: str, slot) -> QAction:
        act = QAction(self)
        act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        self.addAction(act)
        return act

    def _apply_initial_settings(self) -> None:
        pid = self.settings.active_preset_id
        self.toolbar_panel.set_preset(pid)
        self.toolbar_panel.set_box_mode(self.settings.box_draw_mode)
        self.toolbar_panel.set_exposure_ev(self.settings.offline_exposure_ev)
        self.toolbar_panel.set_exposure_highlight_protect(self.settings.exposure_highlight_protect)
        self.canvas.active_preset_id = pid
        self.canvas.box_draw_mode = BoxDrawMode(self.settings.box_draw_mode)
        self.canvas.allow_out_of_bounds = self.settings.allow_out_of_bounds
        self.canvas.set_show_names(self.settings.show_names)
        self.canvas.set_show_loupe(self.settings.show_loupe)
        self.canvas.set_loupe_zoom(self.settings.loupe_zoom)
        self.canvas.set_exposure_highlight_protect(self.settings.exposure_highlight_protect)
        self.canvas.set_exposure_ev(self.settings.offline_exposure_ev)
        self.inspector_panel.set_options(
            allow_oob=self.settings.allow_out_of_bounds,
            show_names=self.settings.show_names,
            show_loupe=self.settings.show_loupe,
        )
        self._sync_preset_ui(pid)

    def _sync_preset_ui(self, preset_id: str) -> None:
        preset = self.presets.get(preset_id)
        self.new_action.setText(
            "新建方框 [N]" if preset.shape_type == ShapeType.BBOX else "新建角点 [N]"
        )
        self.inspector_panel.set_active_preset(
            preset_id, self.canvas.get_preset_defaults(preset_id)
        )

    def _update_window_title(self) -> None:
        tier = self.capabilities.tier.upper()
        prefix = "* " if self._dirty else ""
        if self.current_doc is not None:
            name = self.current_doc.image_path.name
            self.setWindowTitle(f"{prefix}{name} · Armor Labeler v2 [{tier}]")
        elif self.workspace is not None:
            self.setWindowTitle(f"{self.workspace.images_dir.name} · Armor Labeler v2 [{tier}]")
        else:
            self.setWindowTitle(f"Armor Labeler v2 [{tier}]")

    def _is_inferring(self) -> bool:
        return self._active_worker is not None and self._active_worker.isRunning()

    def _persist_settings(self) -> None:
        try:
            self.settings_service.save(self.settings)
        except Exception as exc:
            QMessageBox.warning(self, "配置保存失败", str(exc))

    # --- Workspace operations ---

    def _initial_workspace_browse_dir(self) -> str:
        last_dir = self.settings.last_images_dir.strip()
        if last_dir:
            candidate = Path(last_dir).expanduser()
            if candidate.is_dir():
                return str(candidate)
        return str(default_workspace_dir() or Path.home())

    def open_directory_dialog(self) -> None:
        if self._is_inferring():
            self.statusBar().showMessage("请先停止批量推理，再切换文件夹。")
            return
        start = self._initial_workspace_browse_dir()
        chosen = QFileDialog.getExistingDirectory(self, "选择图片目录", start)
        if chosen:
            self.open_workspace(Path(chosen))

    def choose_labels_dialog(self) -> None:
        if self.workspace is None:
            return
        if self._is_inferring():
            self.statusBar().showMessage("请先停止批量推理，再更换标签目录。")
            return
        start_dir = (
            self.workspace.labels_dir
            if self.workspace.labels_dir.is_dir()
            else self.workspace.images_dir.parent
        )
        chosen = QFileDialog.getExistingDirectory(self, "选择标签目录", str(start_dir))
        if chosen:
            self.open_workspace(self.workspace.images_dir, Path(chosen))

    def open_workspace(self, images_dir: Path, labels_dir: Path | None = None) -> None:
        if not self.save_current_document():
            return
        resolved_images = images_dir.expanduser().resolve(strict=True)
        use_sz = self.settings.active_preset_id == "armor_shenzhen_0526"
        resolved_labels = (
            labels_dir.expanduser().resolve()
            if labels_dir
            else default_labels_dir(resolved_images, shenzhen_suffix=use_sz)
        )
        repo = JsonAnnotationRepository(
            resolved_labels,
            sidecar=(resolved_labels == resolved_images),
        )
        self.workspace = WorkspaceService(
            images_dir=resolved_images,
            labels_dir=resolved_labels,
            repository=repo,
            presets=self.presets,
            image_size_reader=read_image_size,
        )
        entries = self.workspace.scan()
        self.file_panel.set_directories(resolved_images, resolved_labels)
        self.file_panel.set_entries(entries, self.workspace.summary_counts())
        self.settings.last_images_dir = str(resolved_images)
        self.settings.last_labels_dir = str(resolved_labels)
        self._settings_timer.start()

        self.current_doc = None
        self._dirty = False
        self.undo_stack.clear()
        self.canvas.set_image_bgr(None)
        self.canvas.set_annotations([])
        self._update_window_title()

        if entries:
            self.file_panel.select_relative_path(entries[0].relative_path)
        self.statusBar().showMessage(f"已打开 {resolved_images}（{len(entries)} 张图片）")

    def _on_select_image(self, relative_path: Path) -> None:
        if self.workspace is None:
            return
        if self.current_doc is not None and self.current_doc.relative_path == relative_path:
            return
        if not self.save_current_document():
            return
        try:
            img_path = self.workspace.images_dir / relative_path
            img_bgr = read_image_bgr(img_path)
            h, w = img_bgr.shape[:2]
            doc = self.workspace.load_document(relative_path, actual_size=(w, h))
        except Exception as exc:
            QMessageBox.critical(self, "读取失败，未覆盖标签", f"{relative_path}:\n{exc}")
            return

        self.current_doc = doc
        self._dirty = False
        self.undo_stack.clear()
        self.canvas.cancel_active_tool()
        self.canvas.set_image_bgr(img_bgr, fit=True)
        self.canvas.select_annotation(None, None)
        self._sync_ui_from_doc()
        self._update_window_title()
        self.statusBar().showMessage(
            f"{relative_path.as_posix()} · {len(doc.annotations)} 个目标 · 编辑后自动保存"
        )

    def save_current_document(self, force: bool = False) -> bool:
        self._autosave_timer.stop()
        if self.workspace is None or self.current_doc is None or (not self._dirty and not force):
            return True
        if not self.current_doc.annotations and not self.current_doc.empty_preset_id:
            self.current_doc.empty_preset_id = self.canvas.active_preset_id
        try:
            path = self.workspace.save_document(self.current_doc)
            self._dirty = False
            self.file_panel.refresh_entry(
                self.current_doc.relative_path, self.workspace.summary_counts()
            )
            self._update_window_title()
            self.statusBar().showMessage(
                f"已保存 {len(self.current_doc.annotations)} 个目标 → {path}"
            )
            return True
        except Exception as exc:
            QMessageBox.critical(self, "保存失败，当前编辑仍保留在内存", str(exc))
            return False

    # --- Command dispatch & undo/redo ---

    def _apply_command(self, cmd: Command) -> None:
        if self.current_doc is None:
            return
        self.undo_stack.push(cmd, self.current_doc)
        self._dirty = True
        self._sync_ui_from_doc()
        self._update_window_title()
        self._autosave_timer.start()

    def undo(self) -> None:
        if self.current_doc is not None and self.undo_stack.undo(self.current_doc):
            self.canvas.cancel_active_tool()
            self._dirty = True
            self._sync_ui_from_doc()
            self._update_window_title()
            self._autosave_timer.start()

    def redo(self) -> None:
        if self.current_doc is not None and self.undo_stack.redo(self.current_doc):
            self.canvas.cancel_active_tool()
            self._dirty = True
            self._sync_ui_from_doc()
            self._update_window_title()
            self._autosave_timer.start()

    def _sync_ui_from_doc(self) -> None:
        if self.current_doc is None:
            return
        self.canvas.set_annotations(self.current_doc.annotations)
        self.inspector_panel.set_targets(self.current_doc.annotations, self.canvas.selected_id)
        self.inspector_panel.set_reviewed(self.current_doc.reviewed)
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        preset_id = ann.preset_id if ann is not None else self.canvas.active_preset_id
        self.inspector_panel.set_annotation(ann, self.canvas.get_preset_defaults(preset_id))

    # --- Toolbar & Inspector slots ---

    def _on_canvas_selection_changed(self, ann_id: str | None, _pt_idx: int | None) -> None:
        if self.current_doc is not None:
            self.inspector_panel.set_targets(self.current_doc.annotations, ann_id)
        ann = self.canvas.get_annotation(ann_id)
        preset_id = ann.preset_id if ann is not None else self.canvas.active_preset_id
        self.inspector_panel.set_annotation(ann, self.canvas.get_preset_defaults(preset_id))

    def _on_inspector_target_selected(self, ann_id: str | None) -> None:
        if ann_id != self.canvas.selected_id:
            self.canvas.select_annotation(ann_id, None)

    def _on_preset_changed(self, preset_id: str) -> None:
        self.canvas.cancel_active_tool()
        self.canvas.active_preset_id = preset_id
        self.settings.active_preset_id = preset_id
        if (
            self.current_doc is not None
            and not self.current_doc.annotations
            and not self.current_doc.saved
        ):
            self.current_doc.empty_preset_id = preset_id
        self._sync_preset_ui(preset_id)
        self._settings_timer.start()
        self.statusBar().showMessage("已切换新建预设；已有目标保留原格式。按 N 开始标注。")

    def _on_box_mode_changed(self, mode: str) -> None:
        self.canvas.cancel_active_tool()
        self.canvas.box_draw_mode = BoxDrawMode(mode)
        self.settings.box_draw_mode = mode
        self._settings_timer.start()

    def _on_exposure_changed(self, ev: float) -> None:
        clamped = round(clamp_exposure_ev(ev), 1)
        self.canvas.set_exposure_ev(clamped)
        self.settings.offline_exposure_ev = clamped
        self._settings_timer.start()
        if clamped > 0.0:
            mode = "高光保护" if self.settings.exposure_highlight_protect else "线性"
            self.statusBar().showMessage(
                f"离线曝光：+{clamped:.1f} EV（{exposure_gain(clamped):.1f}× · {mode}，仅影响画布显示）"
            )
        else:
            self.statusBar().showMessage("离线曝光已归零（原图显示）")

    def _on_exposure_highlight_protect_changed(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.canvas.set_exposure_highlight_protect(flag)
        self.settings.exposure_highlight_protect = flag
        self._settings_timer.start()
        mode = "高光保护（灯条防过曝）" if flag else "纯线性增益"
        self.statusBar().showMessage(f"离线曝光曲线已切换为：{mode}")

    def _step_exposure(self, delta: float) -> None:
        target = round(clamp_exposure_ev(self.settings.offline_exposure_ev + delta), 1)
        if abs(target - self.settings.offline_exposure_ev) < 1e-6:
            return
        self.toolbar_panel.set_exposure_ev(target)
        self._on_exposure_changed(target)

    def _reset_exposure(self) -> None:
        if self.settings.offline_exposure_ev == 0.0:
            return
        self.toolbar_panel.set_exposure_ev(0.0)
        self._on_exposure_changed(0.0)

    def _on_allow_oob_changed(self, allow: bool) -> None:
        self.canvas.allow_out_of_bounds = allow
        self.settings.allow_out_of_bounds = allow
        self._settings_timer.start()

    def _on_show_names_changed(self, show: bool) -> None:
        self.canvas.set_show_names(show)
        self.settings.show_names = show
        self._settings_timer.start()

    def _on_show_loupe_changed(self, show: bool) -> None:
        self.canvas.set_show_loupe(show)
        self.settings.show_loupe = bool(show)
        self._settings_timer.start()
        self.statusBar().showMessage(
            "光标放大镜与十字准星已开启（按住 Shift 精细 1:1 瞄准，Ctrl+滚轮调倍率）"
            if show
            else "光标放大镜与十字准星已关闭"
        )

    def _on_loupe_zoom_changed(self, zoom: float) -> None:
        self.settings.loupe_zoom = float(zoom)
        self._settings_timer.start()
        self.statusBar().showMessage(
            f"放大镜基础倍率：{zoom:.0f}×（当前等效 {self.canvas.effective_loupe_zoom:.0f}×，按住 Shift 精细 1:1 瞄准）"
        )

    def _start_new_annotation(self) -> None:
        if self.current_doc is not None:
            self.canvas.select_annotation(None, None)
            self.canvas.start_creation()

    def _fit_canvas(self) -> None:
        self.canvas.fit_view()

    def _cancel_tool(self) -> None:
        self.canvas.cancel_active_tool()

    def _on_inspector_color(self, color_id: int) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        preset_id = ann.preset_id if ann is not None else self.canvas.active_preset_id
        _, cur_cls = self.canvas.get_preset_defaults(preset_id)
        self.canvas.set_preset_defaults(preset_id, color_id, cur_cls)
        if ann is not None and ann.color_id != color_id:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(
                        color_id=color_id, source=AnnotationSource.MANUAL, confidence=None
                    ),
                )
            )

    def _on_inspector_class(self, class_id: int) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        preset_id = ann.preset_id if ann is not None else self.canvas.active_preset_id
        cur_col, _ = self.canvas.get_preset_defaults(preset_id)
        self.canvas.set_preset_defaults(preset_id, cur_col, class_id)
        if ann is not None and ann.class_id != class_id:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(
                        class_id=class_id, source=AnnotationSource.MANUAL, confidence=None
                    ),
                )
            )

    def _on_inspector_point_edited(self, idx: int, x: float, y: float) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is None:
            return
        cx, cy = self.canvas.clamp_if_needed((x, y))
        preset = self.presets.get(ann.preset_id)
        if preset.shape_type == ShapeType.BBOX:
            try:
                pts = move_box_corner(ann.points, idx, (cx, cy))
            except ValueError:
                self._sync_ui_from_doc()
                return
        else:
            pts_list = list(ann.points)
            pts_list[idx] = (cx, cy)
            pts = tuple(pts_list)
        self._apply_command(
            ReplaceAnnotationCommand(
                before=ann,
                after=ann.with_updates(points=pts, source=AnnotationSource.MANUAL, confidence=None),
            )
        )

    def _on_rotate_corners(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None and self.presets.get(ann.preset_id).shape_type == ShapeType.CORNERS:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(
                        points=rotate_corners_start(ann.points, 1),
                        source=AnnotationSource.MANUAL,
                        confidence=None,
                    ),
                )
            )

    def _on_reverse_corners(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None and self.presets.get(ann.preset_id).shape_type == ShapeType.CORNERS:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(
                        points=reverse_corners_order(ann.points),
                        source=AnnotationSource.MANUAL,
                        confidence=None,
                    ),
                )
            )

    def _on_auto_order_corners(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is None or self.presets.get(ann.preset_id).shape_type != ShapeType.CORNERS:
            return
        ordered = auto_order_corners(ann.points)
        if ordered == ann.points:
            self.statusBar().showMessage("当前角点已是标准 LT→LB→RB→RT 顺序。")
            return
        self._apply_command(
            ReplaceAnnotationCommand(
                before=ann,
                after=ann.with_updates(
                    points=ordered,
                    source=AnnotationSource.MANUAL,
                    confidence=None,
                ),
            )
        )
        self.statusBar().showMessage("已自动重排角点为标准 LT→LB→RB→RT 顺序。")

    def _clamped_translate(self, ann, dx: float, dy: float):
        if not self.canvas.allow_out_of_bounds and self.current_doc is not None:
            orig = ann.points
            dx = max(
                -min(p[0] for p in orig), min(self.current_doc.width - max(p[0] for p in orig), dx)
            )
            dy = max(
                -min(p[1] for p in orig), min(self.current_doc.height - max(p[1] for p in orig), dy)
            )
        return translate_points(ann.points, dx, dy)

    def _on_duplicate_selected(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is None:
            return
        dup = ann.with_updates(
            id=str(uuid4()),
            points=self._clamped_translate(ann, 8.0, 8.0),
            source=AnnotationSource.MANUAL,
            confidence=None,
        )
        self._apply_command(AddAnnotationCommand(dup))
        self.canvas.select_annotation(dup.id, None)

    def _on_delete_selected(self) -> None:
        if self.canvas.selected_id is not None:
            self._apply_command(DeleteAnnotationCommand(self.canvas.selected_id))

    def _on_reviewed_toggled(self, checked: bool) -> None:
        if self.current_doc is not None:
            self._apply_command(
                SetReviewedCommand(checked, empty_preset_id=self.canvas.active_preset_id)
            )

    def open_config_dialog(self) -> None:
        if self._is_inferring():
            self.statusBar().showMessage("请先停止推理，再更改配置。")
            return
        dlg = ConfigDialog(self.settings, self)
        if dlg.exec() != ConfigDialog.DialogCode.Accepted or dlg.result_settings is None:
            return
        self.settings = dlg.result_settings
        self._apply_custom_presets()
        self._persist_settings()
        self.toolbar_panel.refresh_presets(self.settings.active_preset_id)
        self.toolbar_panel.set_exposure_ev(self.settings.offline_exposure_ev)
        self.toolbar_panel.set_exposure_highlight_protect(self.settings.exposure_highlight_protect)
        self.canvas.set_exposure_highlight_protect(self.settings.exposure_highlight_protect)
        self.canvas.set_exposure_ev(self.settings.offline_exposure_ev)
        self.canvas.set_show_loupe(self.settings.show_loupe)
        self.canvas.set_loupe_zoom(self.settings.loupe_zoom)
        self.inspector_panel.set_options(
            allow_oob=self.settings.allow_out_of_bounds,
            show_names=self.settings.show_names,
            show_loupe=self.settings.show_loupe,
        )
        if self.inference_panel is not None:
            self.inference_panel.sync_from_settings(self.settings.inference)
            self.inference_panel.set_provider_status("下次推理将应用新配置")
        self._sync_ui_from_doc()
        self.statusBar().showMessage(f"配置已保存到 {self.settings_service.config_path}")

    def _default_export_output_parent(self) -> Path:
        datasets_dir = default_datasets_dir()
        if datasets_dir is not None:
            return datasets_dir
        if self.workspace is not None:
            return self.workspace.images_dir.parent
        return Path.home()

    def _open_export_dialog(self) -> None:
        if self.workspace is None or not self.save_current_document():
            return
        dlg = ExportDialog(self._default_export_output_parent(), self)
        if dlg.exec() != ExportDialog.DialogCode.Accepted:
            return
        try:
            result = self.export_service.export(self.workspace, dlg.build_options())
            QMessageBox.information(
                self,
                "导出完成",
                f"已导出 {result.exported_images} 张图片、{result.exported_annotations} 个目标\n"
                f"输出目录：{result.output_dir}\n\n图片未复制，manifest.json 记录源图映射。",
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def _show_help(self) -> None:
        HelpDialog(self.capabilities.tier, self).exec()

    # --- Full-tier inference slots ---

    def _on_inference_settings_changed(self, inf_settings: InferenceSettings) -> None:
        self.settings.inference = inf_settings
        self._settings_timer.start()

    def run_single_inference(self) -> None:
        if (
            self.autolabel_service is None
            or self.inference_panel is None
            or self.current_doc is None
            or self._is_inferring()
        ):
            return
        if not self.settings.inference.model_path:
            self.inference_panel._browse_model()
            if not self.settings.inference.model_path:
                return
        worker = SingleInferenceWorker(
            service=self.autolabel_service,
            image_path=self.current_doc.image_path,
            relative_path=self.current_doc.relative_path,
            settings=self.settings.inference,
            preset_id=self.canvas.active_preset_id,
        )
        worker.finished_item.connect(self._on_single_inference_done)
        worker.failed.connect(self._on_inference_failed)
        self._active_worker = worker
        self.inference_panel.set_busy(True)
        self.inference_panel.set_provider_status("正在加载模型…")
        worker.start()

    def _on_single_inference_done(self, item: AutoLabelItemResult) -> None:
        self._active_worker = None
        if self.inference_panel is not None:
            self.inference_panel.set_busy(False)
            self.inference_panel.set_provider_status(item.provider)
        self._commit_single_prediction(item)

    def _commit_single_prediction(self, item: AutoLabelItemResult) -> None:
        # Flush active numeric editor so async merge never clobbers an unblurred spinbox
        focused = QApplication.focusWidget()
        if isinstance(focused, QDoubleSpinBox):
            focused.interpretText()

        mode = self.settings.inference.single_infer_mode
        iou_thresh = self.settings.inference.iou

        if self.current_doc is not None and self.current_doc.relative_path == item.relative_path:
            if self.canvas.is_dragging_edit:
                QTimer.singleShot(100, lambda: self._commit_single_prediction(item))
                return
            merge = merge_single_predictions(
                self.current_doc.annotations,
                item.annotations,
                mode=mode,
                iou_threshold=iou_thresh,
            )
            if merge.changed:
                self._apply_command(
                    ReplaceDocumentAnnotationsCommand(
                        before=list(self.current_doc.annotations),
                        after=list(merge.merged),
                    )
                )
            parts: list[str] = []
            if merge.replaced_model:
                parts.append(f"替换 {merge.replaced_model} 个旧预测")
            parts.append(f"新增 {merge.added} 个")
            if merge.skipped_duplicates:
                parts.append(f"去重跳过 {merge.skipped_duplicates} 个")
            suffix = "（待复核）" if merge.changed else "（无变更）"
            self.statusBar().showMessage(f"预标注完成：{'、'.join(parts)}{suffix}")
        elif self.workspace is not None:
            # User navigated away during single-image inference: safely merge & save to disk
            try:
                doc = self.workspace.load_document(
                    item.relative_path, actual_size=(item.image_width, item.image_height)
                )
                merge = merge_single_predictions(
                    doc.annotations,
                    item.annotations,
                    mode=mode,
                    iou_threshold=iou_thresh,
                )
                if not merge.changed:
                    return
                doc.annotations = list(merge.merged)
                doc.reviewed = False
                self.workspace.save_document(doc)
                self.file_panel.refresh_entry(item.relative_path, self.workspace.summary_counts())
            except Exception as exc:
                self.statusBar().showMessage(f"后台合并保存失败：{exc}")

    def run_batch_inference(self) -> None:
        if (
            self.autolabel_service is None
            or self.inference_panel is None
            or self.workspace is None
            or self._is_inferring()
        ):
            return
        if not self.settings.inference.model_path:
            self.inference_panel._browse_model()
            if not self.settings.inference.model_path:
                return
        if not self.save_current_document():
            return
        unsaved = self.workspace.unsaved_entries()
        if not unsaved:
            self.statusBar().showMessage("所有图片已有标签；批量推理无需处理。")
            return

        def should_skip(rel: Path) -> bool:
            return (
                self.current_doc is not None
                and self.current_doc.relative_path == rel
                and self._dirty
            )

        worker = BatchInferenceWorker(
            service=self.autolabel_service,
            workspace=self.workspace,
            settings=self.settings.inference,
            preset_id=self.canvas.active_preset_id,
            should_skip_fn=should_skip,
        )
        worker.progress.connect(self._on_batch_progress)
        worker.finished_batch.connect(self._on_batch_done)
        worker.failed.connect(self._on_inference_failed)
        self._active_worker = worker
        self.inference_panel.set_busy(True, total=len(unsaved))
        self.inference_panel.set_provider_status("正在加载模型…")
        worker.start()

    def _on_batch_progress(self, done: int, total: int, item: AutoLabelItemResult) -> None:
        if self.inference_panel is not None:
            self.inference_panel.set_progress(done, total)
            if item.provider:
                self.inference_panel.set_provider_status(item.provider)
        if self.workspace is not None:
            self.file_panel.refresh_entry(item.relative_path, self.workspace.summary_counts())
        if (
            not item.error
            and self.current_doc is not None
            and self.current_doc.relative_path == item.relative_path
            and not self._dirty
        ):
            self.current_doc.annotations = list(item.annotations)
            self.current_doc.reviewed = False
            self.current_doc.saved = True
            self._sync_ui_from_doc()
        self.statusBar().showMessage(f"推理进度 {done}/{total}；自动结果待复核")

    def _on_batch_done(self, summary: AutoLabelBatchSummary) -> None:
        self._active_worker = None
        if self.inference_panel is not None:
            self.inference_panel.set_busy(False)
            if summary.provider:
                self.inference_panel.set_provider_status(summary.provider)
        state = "已停止" if summary.cancelled else "完成"
        self.statusBar().showMessage(
            f"批量推理{state}：保存 {summary.saved} / 跳过已有 {summary.skipped_existing} / 失败 {summary.failed}"
        )

    def _on_inference_failed(self, msg: str) -> None:
        self._active_worker = None
        if self.inference_panel is not None:
            self.inference_panel.set_busy(False)
            self.inference_panel.set_provider_status("加载或推理失败")
        QMessageBox.critical(self, "推理失败", msg)

    def _stop_inference(self) -> None:
        if isinstance(self._active_worker, BatchInferenceWorker):
            self._active_worker.request_cancel()
            self.statusBar().showMessage("将在当前图片推理结束后停止，已保存结果保留。")

    # --- Keyboard workflow, nudging & safe close ---

    @staticmethod
    def _is_text_input_focused() -> bool:
        focused = QApplication.focusWidget()
        return isinstance(focused, QLineEdit | QAbstractSpinBox | QPlainTextEdit | QComboBox)

    def _active_target_preset(self):
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        preset_id = ann.preset_id if ann is not None else self.canvas.active_preset_id
        return ann, self.presets.get(preset_id)

    def _quick_select_class(self, class_id: int) -> bool:
        ann, preset = self._active_target_preset()
        if preset.shape_type != ShapeType.CORNERS or not (0 <= class_id < preset.num_classes):
            return False
        self._on_inspector_class(class_id)
        if ann is None:
            self.inspector_panel.set_annotation(
                None, self.canvas.get_preset_defaults(preset.preset_id)
            )
        scope = "当前目标" if ann is not None else "新建默认"
        self.statusBar().showMessage(
            f"{scope}类别已切换：{class_id} · {preset.class_names[class_id]}"
        )
        return True

    def _quick_select_color(self, color_id: int) -> bool:
        ann, preset = self._active_target_preset()
        if not preset.has_selectable_color or not (0 <= color_id < preset.num_colors):
            return False
        self._on_inspector_color(color_id)
        if ann is None:
            self.inspector_panel.set_annotation(
                None, self.canvas.get_preset_defaults(preset.preset_id)
            )
        scope = "当前目标" if ann is not None else "新建默认"
        self.statusBar().showMessage(
            f"{scope}颜色已切换：{color_id} · {preset.color_names[color_id]}"
        )
        return True

    def _cycle_color(self) -> bool:
        ann, preset = self._active_target_preset()
        if not preset.has_selectable_color:
            return False
        cur_col = (
            ann.color_id
            if ann is not None
            else self.canvas.get_preset_defaults(preset.preset_id)[0]
        )
        return self._quick_select_color((cur_col + 1) % preset.num_colors)

    def _cycle_selected_target(self) -> None:
        if self.current_doc is None or not self.current_doc.annotations:
            return
        anns = self.current_doc.annotations
        if self.canvas.selected_id is None:
            nxt_idx = 0
        else:
            cur_idx = next((i for i, a in enumerate(anns) if a.id == self.canvas.selected_id), -1)
            nxt_idx = (cur_idx + 1) % len(anns)
        self.canvas.select_annotation(anns[nxt_idx].id, None)

    def _toggle_loupe(self) -> None:
        new_state = not self.settings.show_loupe
        self.inspector_panel.show_loupe_cb.setChecked(new_state)

    def _review_and_next_unreviewed(self) -> None:
        if self.workspace is None or self.current_doc is None:
            return
        if self.canvas.is_creating:
            return
        current_rel = self.current_doc.relative_path
        if not self.current_doc.reviewed:
            self._apply_command(
                SetReviewedCommand(True, empty_preset_id=self.canvas.active_preset_id)
            )
        if not self.save_current_document(force=True):
            return
        nxt = self.file_panel.select_next_unreviewed(current_rel)
        if nxt is not None:
            self.statusBar().showMessage(f"已复核并跳转至下一张未复核：{nxt.as_posix()}")
        else:
            self.statusBar().showMessage("已复核；当前列表所有图片均已复核！")

    def eventFilter(self, watched, event: QEvent) -> bool:
        if (
            watched is self.canvas
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Tab
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and not self.canvas.is_creating
            and self.current_doc is not None
            and self.current_doc.annotations
        ):
            self._cycle_selected_target()
            return True
        if (
            watched in (self.file_panel.list_view, self.inspector_panel.targets_list)
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            self._review_and_next_unreviewed()
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.canvas.set_space_pan(True)
            return

        if event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat():
            self.canvas.set_loupe_raw_preview(True)
            return

        if event.key() == Qt.Key.Key_Shift and not event.isAutoRepeat():
            self.canvas.set_precision_aim(True)
            return

        if (
            not self._is_text_input_focused()
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            key = event.key()
            if Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
                if self._quick_select_class(key - Qt.Key.Key_1):
                    return
            elif key == Qt.Key.Key_0:
                if self._quick_select_class(9):
                    return
            elif key == Qt.Key.Key_B:
                if self._quick_select_color(0):
                    return
            elif key == Qt.Key.Key_R:
                if self._quick_select_color(1):
                    return
            elif key == Qt.Key.Key_G:
                if self._quick_select_color(2):
                    return
            elif key == Qt.Key.Key_C:
                if self._cycle_color():
                    return
            elif key == Qt.Key.Key_O:
                self._on_auto_order_corners()
                return
            elif key == Qt.Key.Key_L:
                self._toggle_loupe()
                return
            elif key == Qt.Key.Key_Tab:
                self._cycle_selected_target()
                return
            elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._review_and_next_unreviewed()
                return

        delta_map = {
            Qt.Key.Key_Left: (-1.0, 0.0),
            Qt.Key.Key_Right: (1.0, 0.0),
            Qt.Key.Key_Up: (0.0, -1.0),
            Qt.Key.Key_Down: (0.0, 1.0),
        }
        if event.key() in delta_map and self.canvas.selected_id is not None:
            ann = self.canvas.get_annotation(self.canvas.selected_id)
            if ann is not None and self.current_doc is not None:
                step = 10.0 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
                dx, dy = delta_map[event.key()][0] * step, delta_map[event.key()][1] * step
                if self.canvas.selected_point_idx is not None:
                    px, py = ann.points[self.canvas.selected_point_idx]
                    self._on_inspector_point_edited(
                        self.canvas.selected_point_idx, px + dx, py + dy
                    )
                else:
                    pts = self._clamped_translate(ann, dx, dy)
                    self._apply_command(
                        ReplaceAnnotationCommand(
                            before=ann,
                            after=ann.with_updates(
                                points=pts, source=AnnotationSource.MANUAL, confidence=None
                            ),
                        )
                    )
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.canvas.set_space_pan(False)
            return
        if event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat():
            self.canvas.set_loupe_raw_preview(False)
            return
        if event.key() == Qt.Key.Key_Shift and not event.isAutoRepeat():
            self.canvas.set_precision_aim(False)
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._is_inferring():
            self._stop_inference()
            QMessageBox.information(
                self, "推理进行中", "已请求停止推理，请等待当前帧结束后再关闭。"
            )
            event.ignore()
            return
        if not self.save_current_document():
            event.ignore()
            return
        if self._settings_timer.isActive():
            self._settings_timer.stop()
            self._persist_settings()
        if self._clear_cache is not None:
            self._clear_cache()
        event.accept()
