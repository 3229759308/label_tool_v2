"""Lightweight MainWindow shell assembling panels, shortcuts, and autosave without business bloat."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..application.autolabel_service import (
    AutoLabelBatchSummary,
    AutoLabelItemResult,
    AutoLabelService,
)
from ..application.commands import (
    AddAnnotationCommand,
    AppendAnnotationsCommand,
    Command,
    DeleteAnnotationCommand,
    ReplaceAnnotationCommand,
    SetReviewedCommand,
    UndoStack,
)
from ..application.export_service import ExportService
from ..application.settings_service import AppSettings, InferenceSettings, SettingsService
from ..application.workspace_service import WorkspaceService, default_labels_dir
from ..capabilities import AppCapabilities
from ..domain.geometry import (
    clamp_points,
    move_box_corner,
    reverse_corners_order,
    rotate_corners_start,
    translate_points,
)
from ..domain.models import AnnotationSource, BoxDrawMode, ImageDocument
from ..domain.presets import PresetRegistry, ShapeType
from ..infrastructure.platform.image_io import read_image_bgr, read_image_size
from ..infrastructure.storage.json_repository import JsonAnnotationRepository
from .canvas import CanvasWidget
from .dialogs import ExportDialog, HelpDialog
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
        if self.settings.active_preset_id not in self.presets:
            self.settings.active_preset_id = self.presets.all()[0].preset_id

        self.workspace: WorkspaceService | None = None
        self.current_doc: ImageDocument | None = None
        self._dirty = False
        self.undo_stack = UndoStack()
        self._active_worker: SingleInferenceWorker | BatchInferenceWorker | None = None

        self.setWindowTitle(f"Armor Labeler v2 [{capabilities.tier.upper()}]")
        self.resize(1380, 860)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(self.settings.autosave_ms)
        self._autosave_timer.timeout.connect(self.save_current_document)

        self._build_ui()
        self._build_menus_and_shortcuts()
        self._apply_initial_settings()

    def _build_ui(self) -> None:
        self.toolbar_panel = PresetToolbar(self.presets)
        self.toolbar_panel.preset_changed.connect(self._on_preset_changed)
        self.toolbar_panel.box_mode_changed.connect(self._on_box_mode_changed)
        self.toolbar_panel.allow_oob_changed.connect(self._on_allow_oob_changed)
        self.toolbar_panel.new_annotation_clicked.connect(self._start_new_annotation)
        self.toolbar_panel.export_clicked.connect(self._open_export_dialog)

        self.file_panel = FileListPanel()
        self.file_panel.image_selected.connect(self._on_select_image)

        self.canvas = CanvasWidget(self.presets)
        self.canvas.command_requested.connect(self._apply_command)
        self.canvas.selection_changed.connect(self._on_selection_changed)

        self.inspector_panel = InspectorPanel(self.presets)
        self.inspector_panel.color_changed.connect(self._on_inspector_color)
        self.inspector_panel.class_changed.connect(self._on_inspector_class)
        self.inspector_panel.point_edited.connect(self._on_inspector_point_edited)
        self.inspector_panel.rotate_start_clicked.connect(self._on_rotate_corners)
        self.inspector_panel.reverse_order_clicked.connect(self._on_reverse_corners)
        self.inspector_panel.duplicate_clicked.connect(self._on_duplicate_selected)
        self.inspector_panel.delete_clicked.connect(self._on_delete_selected)
        self.inspector_panel.reviewed_toggled.connect(self._on_reviewed_toggled)

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.inspector_panel, stretch=1)

        # Dynamically mount Full-tier inference panel ONLY when inference plugin is active
        self.inference_panel: InferencePanel | None = None
        if self.capabilities.inference_available and self.autolabel_service is not None:
            self.inference_panel = InferencePanel(self.settings.inference)
            self.inference_panel.settings_changed.connect(self._on_inference_settings_changed)
            self.inference_panel.infer_current_clicked.connect(self.run_single_inference)
            self.inference_panel.infer_batch_clicked.connect(self.run_batch_inference)
            self.inference_panel.stop_clicked.connect(self._stop_inference)
            right_layout.addWidget(self.inference_panel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.file_panel)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_container)
        splitter.setSizes([280, 820, 300])

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(self.toolbar_panel)
        root_layout.addWidget(splitter, stretch=1)
        self.setCentralWidget(central)
        self.statusBar().showMessage(f"就绪 ({self.capabilities.tier.upper()} 模式)")

    def _build_menus_and_shortcuts(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        self._add_action(file_menu, "打开图片目录...", "Ctrl+O", self.open_directory_dialog)
        self._add_action(file_menu, "保存当前标注", "Ctrl+S", self.save_current_document)
        self._add_action(file_menu, "导出数据集...", None, self._open_export_dialog)

        edit_menu = self.menuBar().addMenu("编辑")
        self._add_action(edit_menu, "撤销", "Ctrl+Z", self.undo)
        self._add_action(edit_menu, "重做", "Ctrl+Shift+Z", self.redo)
        self._add_action(edit_menu, "新建目标", "N", self._start_new_annotation)
        self._add_action(edit_menu, "删除选中目标", "Delete", self._on_delete_selected)
        self._add_action(edit_menu, "取消当前工具", "Escape", self.canvas.cancel_active_tool)

        view_menu = self.menuBar().addMenu("视图")
        self._add_action(view_menu, "上一张", "A", lambda: self.file_panel.step_selection(-1))
        self._add_action(view_menu, "下一张", "D", lambda: self.file_panel.step_selection(1))
        self._add_action(view_menu, "适应画布", "F", self.canvas.fit_view)

        if self.inference_panel is not None:
            infer_menu = self.menuBar().addMenu("预标注")
            self._add_action(infer_menu, "推理当前图片", "I", self.run_single_inference)
            self._add_action(infer_menu, "批量推理未保存图片", None, self.run_batch_inference)

        help_menu = self.menuBar().addMenu("帮助")
        self._add_action(help_menu, "快捷键说明", "F1", self._show_help)

    def _add_action(self, menu, label: str, shortcut: str | None, slot) -> QAction:
        act = QAction(label, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _apply_initial_settings(self) -> None:
        self.toolbar_panel.set_preset(self.settings.active_preset_id)
        self.toolbar_panel.set_box_mode(self.settings.box_draw_mode)
        self.toolbar_panel.oob_checkbox.setChecked(self.settings.allow_out_of_bounds)
        self.canvas.active_preset_id = self.settings.active_preset_id
        self.canvas.box_draw_mode = BoxDrawMode(self.settings.box_draw_mode)
        self.canvas.allow_out_of_bounds = self.settings.allow_out_of_bounds

    # --- Workspace operations ---

    def open_directory_dialog(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择图片目录", self.settings.last_images_dir
        )
        if chosen:
            self.open_workspace(Path(chosen))

    def open_workspace(self, images_dir: Path, labels_dir: Path | None = None) -> None:
        self.save_current_document()
        resolved_images = images_dir.expanduser().resolve(strict=True)
        resolved_labels = (
            labels_dir.expanduser().resolve() if labels_dir else default_labels_dir(resolved_images)
        )
        repo = JsonAnnotationRepository(resolved_labels)
        self.workspace = WorkspaceService(
            images_dir=resolved_images,
            labels_dir=resolved_labels,
            repository=repo,
            presets=self.presets,
            image_size_reader=read_image_size,
        )
        entries = self.workspace.scan()
        self.file_panel.set_entries(entries, self.workspace.summary_counts())
        self.settings.last_images_dir = str(resolved_images)
        self.settings.last_labels_dir = str(resolved_labels)
        self.settings_service.save(self.settings)

        if entries:
            self.file_panel.select_relative_path(entries[0].relative_path)
        else:
            self.current_doc = None
            self.canvas.set_image_bgr(None)
        self.statusBar().showMessage(f"已打开 {resolved_images} ({len(entries)} 张图片)")

    def _on_select_image(self, relative_path: Path) -> None:
        if self.workspace is None:
            return
        if self.current_doc is not None and self.current_doc.relative_path == relative_path:
            return
        self.save_current_document()
        try:
            doc = self.workspace.load_document(relative_path)
            img_bgr = read_image_bgr(doc.image_path)
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", f"无法打开 {relative_path}:\n{exc}")
            return

        self.current_doc = doc
        self._dirty = False
        self.undo_stack.clear()
        self.canvas.cancel_active_tool()
        self.canvas.set_image_bgr(img_bgr, fit=True)
        self.canvas.set_annotations(doc.annotations)
        self.canvas.select_annotation(None, None)
        self.inspector_panel.set_reviewed(doc.reviewed)
        self.statusBar().showMessage(f"{relative_path.as_posix()} ({doc.width}x{doc.height})")

    def save_current_document(self) -> None:
        self._autosave_timer.stop()
        if self.workspace is None or self.current_doc is None or not self._dirty:
            return
        try:
            self.workspace.save_document(self.current_doc)
            self._dirty = False
            self.file_panel.refresh_entry(
                self.current_doc.relative_path, self.workspace.summary_counts()
            )
            self.statusBar().showMessage(f"已保存 {self.current_doc.relative_path.as_posix()}")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    # --- Command dispatch & undo/redo ---

    def _apply_command(self, cmd: Command) -> None:
        if self.current_doc is None:
            return
        self.undo_stack.push(cmd, self.current_doc)
        self._dirty = True
        self._sync_ui_from_doc()
        self._autosave_timer.start()

    def undo(self) -> None:
        if self.current_doc is not None and self.undo_stack.undo(self.current_doc):
            self._dirty = True
            self._sync_ui_from_doc()
            self._autosave_timer.start()

    def redo(self) -> None:
        if self.current_doc is not None and self.undo_stack.redo(self.current_doc):
            self._dirty = True
            self._sync_ui_from_doc()
            self._autosave_timer.start()

    def _sync_ui_from_doc(self) -> None:
        if self.current_doc is None:
            return
        self.canvas.set_annotations(self.current_doc.annotations)
        self.inspector_panel.set_reviewed(self.current_doc.reviewed)
        self.inspector_panel.set_annotation(self.canvas.get_annotation(self.canvas.selected_id))

    # --- Inspector & toolbar slots ---

    def _on_selection_changed(self, ann_id: str | None, _pt_idx: int | None) -> None:
        self.inspector_panel.set_annotation(self.canvas.get_annotation(ann_id))

    def _on_preset_changed(self, preset_id: str) -> None:
        self.canvas.cancel_active_tool()
        self.canvas.active_preset_id = preset_id
        self.settings.active_preset_id = preset_id
        self.settings_service.save(self.settings)

    def _on_box_mode_changed(self, mode: str) -> None:
        self.canvas.cancel_active_tool()
        self.canvas.box_draw_mode = BoxDrawMode(mode)
        self.settings.box_draw_mode = mode
        self.settings_service.save(self.settings)

    def _on_allow_oob_changed(self, allow: bool) -> None:
        self.canvas.allow_out_of_bounds = allow
        self.settings.allow_out_of_bounds = allow
        self.settings_service.save(self.settings)

    def _start_new_annotation(self) -> None:
        if self.current_doc is not None:
            self.canvas.start_creation()

    def _on_inspector_color(self, color_id: int) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None and ann.color_id != color_id:
            self.canvas.default_color_id = color_id
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(color_id=color_id, source=AnnotationSource.MANUAL),
                )
            )

    def _on_inspector_class(self, class_id: int) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None and ann.class_id != class_id:
            self.canvas.default_class_id = class_id
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(class_id=class_id, source=AnnotationSource.MANUAL),
                )
            )

    def _on_inspector_point_edited(self, idx: int, x: float, y: float) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is None:
            return
        preset = self.presets.get(ann.preset_id)
        if preset.shape_type == ShapeType.BBOX:
            try:
                pts = move_box_corner(ann.points, idx, (x, y))
            except ValueError:
                return
        else:
            pts_list = list(ann.points)
            pts_list[idx] = (x, y)
            pts = tuple(pts_list)
        self._apply_command(
            ReplaceAnnotationCommand(
                before=ann,
                after=ann.with_updates(points=pts, source=AnnotationSource.MANUAL),
            )
        )

    def _on_rotate_corners(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(points=rotate_corners_start(ann.points, 1)),
                )
            )

    def _on_reverse_corners(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is not None:
            self._apply_command(
                ReplaceAnnotationCommand(
                    before=ann,
                    after=ann.with_updates(points=reverse_corners_order(ann.points)),
                )
            )

    def _on_duplicate_selected(self) -> None:
        ann = self.canvas.get_annotation(self.canvas.selected_id)
        if ann is None:
            return
        from uuid import uuid4

        dup = ann.with_updates(
            id=str(uuid4()),
            points=translate_points(ann.points, 12.0, 12.0),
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

    def _open_export_dialog(self) -> None:
        if self.workspace is None:
            return
        self.save_current_document()
        dlg = ExportDialog(self.workspace.images_dir.parent, self)
        if dlg.exec() != ExportDialog.DialogCode.Accepted:
            return
        try:
            result = self.export_service.export(self.workspace, dlg.build_options())
            QMessageBox.information(
                self,
                "导出完成",
                f"已导出 {result.exported_images} 张图片、{result.exported_annotations} 个目标\n"
                f"输出目录：{result.output_dir}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def _show_help(self) -> None:
        HelpDialog(self.capabilities.tier, self).exec()

    # --- Full-tier inference slots ---

    def _on_inference_settings_changed(self, inf_settings: InferenceSettings) -> None:
        self.settings.inference = inf_settings
        self.settings_service.save(self.settings)

    def run_single_inference(self) -> None:
        if (
            self.autolabel_service is None
            or self.inference_panel is None
            or self.current_doc is None
            or self._active_worker is not None
        ):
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
        worker.start()

    def _on_single_inference_done(self, item: AutoLabelItemResult) -> None:
        self._active_worker = None
        if self.inference_panel is not None:
            self.inference_panel.set_busy(False)
            self.inference_panel.set_provider_status(item.provider)
        if self.current_doc is not None and self.current_doc.relative_path == item.relative_path:
            if item.annotations:
                self._apply_command(AppendAnnotationsCommand(list(item.annotations)))
            self.statusBar().showMessage(f"预标注完成：新增 {len(item.annotations)} 个候选")

    def run_batch_inference(self) -> None:
        if (
            self.autolabel_service is None
            or self.inference_panel is None
            or self.workspace is None
            or self._active_worker is not None
        ):
            return
        self.save_current_document()
        worker = BatchInferenceWorker(
            service=self.autolabel_service,
            workspace=self.workspace,
            settings=self.settings.inference,
            preset_id=self.canvas.active_preset_id,
        )
        worker.progress.connect(self._on_batch_progress)
        worker.finished_batch.connect(self._on_batch_done)
        worker.failed.connect(self._on_inference_failed)
        self._active_worker = worker
        self.inference_panel.set_busy(True, total=len(self.workspace.unsaved_entries()))
        worker.start()

    def _on_batch_progress(self, done: int, total: int, item: AutoLabelItemResult) -> None:
        if self.inference_panel is not None:
            self.inference_panel.set_progress(done, total)
            if item.provider:
                self.inference_panel.set_provider_status(item.provider)
        if self.workspace is not None:
            self.file_panel.refresh_entry(item.relative_path, self.workspace.summary_counts())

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
        QMessageBox.critical(self, "推理失败", msg)

    def _stop_inference(self) -> None:
        if isinstance(self._active_worker, BatchInferenceWorker):
            self._active_worker.request_cancel()

    # --- Keyboard nudging & window close safety ---

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.canvas.set_space_pan(True)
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
                    pts = translate_points(ann.points, dx, dy)
                    if not self.canvas.allow_out_of_bounds:
                        pts = clamp_points(pts, self.current_doc.width, self.current_doc.height)
                    self._apply_command(
                        ReplaceAnnotationCommand(
                            before=ann,
                            after=ann.with_updates(points=pts, source=AnnotationSource.MANUAL),
                        )
                    )
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.canvas.set_space_pan(False)
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._stop_inference()
            QMessageBox.information(
                self, "推理进行中", "已请求停止推理，请等待当前帧结束后再关闭。"
            )
            event.ignore()
            return
        self.save_current_document()
        if self._clear_cache is not None:
            self._clear_cache()
        event.accept()
