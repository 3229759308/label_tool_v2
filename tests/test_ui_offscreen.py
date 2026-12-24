"""Offscreen PySide6 GUI regression tests covering Lite & Full parity, tools, ConfigDialog, and save."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from armor_labeler.capabilities import detect_capabilities
from armor_labeler.domain import PresetSpec
from armor_labeler.main import build_parser, create_main_window
from armor_labeler.ui.dialogs import ConfigDialog

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _make_sample_dir(tmp_path: Path) -> Path:
    img_dir = tmp_path / "中文样本目录"
    img_dir.mkdir(parents=True)
    for name in ("白旧3_01.png", "白旧3_02.png"):
        arr = np.full((240, 320, 3), 60, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        buf.tofile(str(img_dir / name))
    return img_dir


def test_lite_tier_mounts_without_inference_panel(qapp, tmp_path: Path, monkeypatch):
    del qapp
    cfg_path = tmp_path / "settings.json"
    parser = build_parser()

    # Lite mode: inference_panel must NOT be mounted, single default schema hides preset dropdown
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    lite_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert lite_win.inference_panel is None
    assert "[LITE]" in lite_win.windowTitle()
    assert not lite_win.toolbar_panel.preset_combo.isVisibleTo(lite_win.toolbar_panel)
    assert lite_win.file_panel.change_labels_btn is not None
    assert lite_win.inspector_panel.targets_list is not None
    assert lite_win.inspector_panel.show_names_cb.isChecked()
    lite_win.close()


@pytest.mark.full
def test_full_tier_mounts_inference_panel(qapp, tmp_path: Path, monkeypatch):
    del qapp
    monkeypatch.delenv("ARMOR_LABELER_FORCE_LITE", raising=False)
    if not detect_capabilities().inference_available:
        pytest.skip("Optional Full-tier inference dependencies are not installed")

    cfg_path = tmp_path / "settings.json"
    parser = build_parser()

    # Full mode: inference_panel MUST be mounted with dynamic adapter list & single_mode controls
    full_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert full_win.inference_panel is not None
    assert full_win.inference_panel.preprocess_combo.count() == 2
    assert full_win.inference_panel.output_space_combo.count() == 2
    assert full_win.inference_panel.single_mode_combo.count() == 2
    assert full_win.inference_panel.adapter_combo.count() >= 4  # auto + 3 built-in plugins
    assert full_win.inference_panel.single_mode_combo.currentData() == "dedup_append"
    assert "[FULL]" in full_win.windowTitle()

    # Stale legacy model_path falls back to shared /data/models directory
    models_dir = tmp_path / "data" / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setenv("ARMOR_LABELER_MODELS_DIR", str(models_dir))
    full_win.inference_panel.model_edit.setText(str(tmp_path / "deleted_models" / "old.onnx"))
    assert Path(full_win.inference_panel._initial_model_browse_path()) == models_dir.resolve()
    full_win.close()


def test_canvas_corners_bbox_defaults_review_reset_and_config_dialog(
    qapp, tmp_path: Path, monkeypatch
):
    del qapp
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    img_dir = _make_sample_dir(tmp_path)
    lbl_dir = tmp_path / "labels"
    cfg_path = tmp_path / "settings.json"

    args = build_parser().parse_args(
        ["--images", str(img_dir), "--labels", str(lbl_dir), "--config", str(cfg_path)]
    )
    win = create_main_window(args)
    win.canvas.resize(640, 480)
    win.canvas.fit_view()

    assert win.current_doc is not None
    assert len(win.current_doc.annotations) == 0

    # Set default color=1 (Red) & class=1 (前哨站) before creating a new target
    win.toolbar_panel.set_preset("armor_v2")
    win.inspector_panel.color_combo.setCurrentIndex(1)
    win.inspector_panel.class_combo.setCurrentIndex(1)

    # 1. Create 4-corner armor with CreateCornersTool (including right-click pop)
    win._start_new_annotation()
    pts_img = [(40.0, 40.0), (40.0, 120.0), (140.0, 120.0), (140.0, 40.0)]
    tool = win.canvas._active_tool
    tool.on_mouse_press(
        win.canvas, win.canvas.viewport.image_to_widget(*pts_img[0]), Qt.MouseButton.LeftButton
    )
    tool.on_mouse_press(
        win.canvas, win.canvas.viewport.image_to_widget(99.0, 99.0), Qt.MouseButton.LeftButton
    )
    tool.on_mouse_press(
        win.canvas, win.canvas.viewport.image_to_widget(0.0, 0.0), Qt.MouseButton.RightButton
    )
    assert len(tool.draft.points) == 1
    for px, py in pts_img[1:]:
        tool.on_mouse_press(
            win.canvas, win.canvas.viewport.image_to_widget(px, py), Qt.MouseButton.LeftButton
        )

    assert len(win.current_doc.annotations) == 1
    assert win.current_doc.annotations[0].color_id == 1
    assert win.current_doc.annotations[0].class_id == 1
    assert win.inspector_panel.targets_list.count() == 1

    # 2. Mark reviewed, then verify editing an annotation resets reviewed=False and undo restores it
    win.inspector_panel.reviewed_cb.setChecked(True)
    assert win.current_doc.reviewed
    win._on_rotate_corners()
    assert not win.current_doc.reviewed
    win.undo()
    assert win.current_doc.reviewed

    # 3. Register a custom 5-point preset and verify dynamic 5-click creation + 5-row inspector table
    five_pt = PresetSpec(
        preset_id="rune_5pt",
        name="5点有序目标",
        color_names=("蓝", "红"),
        class_names=("目标",),
        point_names=("R", "LT", "LB", "RB", "RT"),
    )
    win.presets.register(five_pt)
    win.toolbar_panel.refresh_presets("rune_5pt")
    win._start_new_annotation()
    pts_5 = [(200.0, 90.0), (180.0, 50.0), (180.0, 140.0), (260.0, 140.0), (260.0, 50.0)]
    tool5 = win.canvas._active_tool
    for px, py in pts_5:
        tool5.on_mouse_press(
            win.canvas, win.canvas.viewport.image_to_widget(px, py), Qt.MouseButton.LeftButton
        )

    assert len(win.current_doc.annotations) == 2
    assert len(win.current_doc.annotations[1].points) == 5
    assert win.inspector_panel.coord_table.rowCount() == 5
    assert win.inspector_panel.targets_list.count() == 2

    # 4. Toggle show_names and save to disk
    win.inspector_panel.show_names_cb.setChecked(False)
    assert not win.canvas.show_names
    win.save_current_document()
    saved_file = lbl_dir / "白旧3_01.png.json"
    assert saved_file.is_file()
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert saved_data["image"]["width"] == 320

    # 5. ConfigDialog live validation
    dlg = ConfigDialog(win.settings, win)
    dlg._validate_and_accept()
    assert dlg.result_settings is not None
    win.close()


def test_offline_exposure_controls_preview_persistence_and_raw_protection(
    qapp, tmp_path: Path, monkeypatch
):
    del qapp
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    img_dir = tmp_path / "dark_frames"
    img_dir.mkdir(parents=True)
    for name in ("dark_01.png", "dark_02.png"):
        arr = np.full((120, 160, 3), 10, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        buf.tofile(str(img_dir / name))

    cfg_path = tmp_path / "settings.json"
    args = build_parser().parse_args(["--images", str(img_dir), "--config", str(cfg_path)])
    win = create_main_window(args)

    assert win.canvas.exposure_ev == 0.0
    assert win.canvas._pixmap is not None
    assert win.canvas._pixmap.toImage().pixelColor(10, 10).red() == 10
    assert not win.toolbar_panel.exposure_reset_btn.isEnabled()

    # Adjust slider to +3.0 EV (slider value 30 -> 8x gain: 10 -> 80)
    win.toolbar_panel.exposure_slider.setValue(30)
    assert win.toolbar_panel.exposure_spin.value() == pytest.approx(3.0)
    assert win.toolbar_panel.exposure_gain_label.text() == "8.0×"
    assert win.toolbar_panel.exposure_reset_btn.isEnabled()
    assert win.canvas.exposure_ev == pytest.approx(3.0)
    assert win.canvas._pixmap.toImage().pixelColor(10, 10).red() == 80
    # Raw image in memory and on disk remains untouched
    assert win.canvas._raw_image_bgr is not None
    assert int(win.canvas._raw_image_bgr[10, 10, 0]) == 10

    # Switching to next image preserves current offline exposure boost
    win.file_panel.step_selection(1)
    assert win.current_doc is not None
    assert win.current_doc.relative_path.name == "dark_02.png"
    assert win.canvas.exposure_ev == pytest.approx(3.0)
    assert win.canvas._pixmap.toImage().pixelColor(10, 10).red() == 80

    # Step shortcuts (+0.5 EV / -0.5 EV) and persistence on close
    win._step_exposure(0.5)
    assert win.settings.offline_exposure_ev == pytest.approx(3.5)
    win.close()

    reopened = create_main_window(args)
    assert reopened.settings.offline_exposure_ev == pytest.approx(3.5)
    assert reopened.canvas.exposure_ev == pytest.approx(3.5)
    assert reopened.toolbar_panel.exposure_slider.value() == 35

    # Reset button restores 0.0 EV (original pixel value 10)
    reopened.toolbar_panel.exposure_reset_btn.click()
    assert reopened.canvas.exposure_ev == 0.0
    assert reopened.canvas._pixmap is not None
    assert reopened.canvas._pixmap.toImage().pixelColor(10, 10).red() == 10
    assert not reopened.toolbar_panel.exposure_reset_btn.isEnabled()
    reopened.close()


def test_unified_data_defaults_for_workspace_export_and_stale_paths(
    qapp, tmp_path: Path, monkeypatch
):
    del qapp
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    data_root = tmp_path / "data"
    corpus_dir = data_root / "workspace" / "corpus"
    inbox_clip = data_root / "workspace" / "inbox" / "manual" / "clip_a"
    datasets_dir = data_root / "datasets"
    models_dir = data_root / "models"
    for d in (corpus_dir, inbox_clip, datasets_dir, models_dir):
        d.mkdir(parents=True)

    arr = np.full((120, 160, 3), 50, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(inbox_clip / "f0000001.png"))

    monkeypatch.setenv("ARMOR_LABELER_DATA_DIR", str(data_root))
    monkeypatch.delenv("ARMOR_LABELER_WORKSPACE_DIR", raising=False)
    monkeypatch.delenv("ARMOR_LABELER_DATASETS_DIR", raising=False)
    monkeypatch.delenv("ARMOR_LABELER_MODELS_DIR", raising=False)

    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "last_images_dir": str(tmp_path / "deleted_legacy_dir"),
            }
        ),
        encoding="utf-8",
    )

    win = create_main_window(build_parser().parse_args(["--config", str(cfg_path)]))
    # Stale last_images_dir falls back cleanly to /data/workspace/corpus
    assert Path(win._initial_workspace_browse_dir()) == corpus_dir.resolve()
    # Export dialog default parent resolves to /data/datasets
    assert win._default_export_output_parent() == datasets_dir.resolve()

    # Opening workspace/inbox clip activates co-located sidecar mode automatically
    win.open_workspace(inbox_clip)
    assert win.workspace is not None
    assert win.workspace.labels_dir == inbox_clip.resolve()
    assert "同目录 Sidecar" in win.file_panel.labels_dir_label.text()
    win.close()


def test_p0_highlight_protect_loupe_quad_validation_and_keyboard_workflow(
    qapp, tmp_path: Path, monkeypatch
):
    del qapp
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    img_dir = tmp_path / "p0_frames"
    img_dir.mkdir(parents=True)
    for name in ("f01.png", "f02.png", "f03.png"):
        # Left strip dark (10), middle bright halo (60), right saturated core (255)
        arr = np.full((240, 320, 3), 10, dtype=np.uint8)
        arr[:, 100:200, :] = 60
        arr[:, 200:, :] = 255
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        buf.tofile(str(img_dir / name))

    cfg_path = tmp_path / "settings.json"
    args = build_parser().parse_args(["--images", str(img_dir), "--config", str(cfg_path)])
    win = create_main_window(args)
    win.canvas.resize(640, 480)
    win.canvas.fit_view()

    # 1. Offline exposure highlight protection vs linear toggle
    assert win.settings.exposure_highlight_protect is True
    win.toolbar_panel.exposure_slider.setValue(30)  # +3.0 EV
    assert win.canvas._pixmap is not None
    qimg_prot = win.canvas._pixmap.toImage()
    assert qimg_prot.pixelColor(20, 20).red() == 80
    assert qimg_prot.pixelColor(150, 20).red() < 255
    assert qimg_prot.pixelColor(250, 20).red() == 255

    win.toolbar_panel.exposure_protect_cb.setChecked(False)
    qimg_lin = win.canvas._pixmap.toImage()
    assert qimg_lin.pixelColor(150, 20).red() == 255
    assert win.canvas._raw_image_bgr is not None
    assert int(win.canvas._raw_image_bgr[20, 150, 0]) == 60

    # 2. Create a self-intersecting bowtie quad while exercising crosshair & loupe rendering
    win.toolbar_panel.set_preset("armor_v2")
    win._start_new_annotation()
    assert win.canvas.is_loupe_active
    win.canvas._cursor_widget_pos = QPointF(200.0, 180.0)
    assert not win.canvas.grab().isNull()
    win.canvas.set_loupe_raw_preview(True)
    assert not win.canvas.grab().isNull()
    win.canvas.set_loupe_raw_preview(False)

    bowtie = [(40.0, 40.0), (140.0, 120.0), (40.0, 120.0), (140.0, 40.0)]
    tool = win.canvas._active_tool
    for px, py in bowtie:
        tool.on_mouse_press(
            win.canvas, win.canvas.viewport.image_to_widget(px, py), Qt.MouseButton.LeftButton
        )

    assert win.current_doc is not None
    assert len(win.current_doc.annotations) == 1
    assert win.inspector_panel.geometry_warning_label.isVisibleTo(win.inspector_panel)
    assert win.inspector_panel.targets_list.item(0).text().startswith("⚠ ")
    assert not win.canvas.grab().isNull()

    # 3. Auto-reorder via shortcut 'O' fixes bowtie into canonical LT->LB->RB->RT (and undoable)
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_O, Qt.KeyboardModifier.NoModifier)
    )
    np.testing.assert_allclose(
        win.current_doc.annotations[0].points,
        ((40.0, 40.0), (40.0, 120.0), (140.0, 120.0), (140.0, 40.0)),
        atol=1e-6,
    )
    assert not win.inspector_panel.geometry_warning_label.isVisibleTo(win.inspector_panel)
    assert not win.inspector_panel.targets_list.item(0).text().startswith("⚠ ")

    # 4. Pure keyboard attribute switching (1~9 class, B/R/G/C color, L loupe toggle, Tab target cycle)
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_2, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.annotations[0].class_id == 1
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.annotations[0].color_id == 1
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_G, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.annotations[0].color_id == 2
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.annotations[0].color_id == 0
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_B, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.annotations[0].color_id == 0

    win._on_duplicate_selected()
    assert len(win.current_doc.annotations) == 2
    second_id = win.canvas.selected_id
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    )
    assert win.canvas.selected_id != second_id

    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier)
    )
    assert not win.canvas.show_loupe
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier)
    )
    assert win.canvas.show_loupe

    # 5. Enter marks current image reviewed, saves to disk, and jumps to next unreviewed image
    assert win.current_doc.relative_path.name == "f01.png"
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.relative_path.name == "f02.png"
    assert win.workspace is not None
    assert win.workspace.load_document(Path("f01.png")).reviewed is True

    # Press Enter again -> f02 reviewed & saved (empty), jumps to f03
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert win.current_doc.relative_path.name == "f03.png"
    assert win.workspace.load_document(Path("f02.png")).reviewed is True

    # 6. Single-image inference commit deduplicates repeated runs & supports replace_model
    from armor_labeler.application import AutoLabelItemResult
    from armor_labeler.domain import Annotation, AnnotationSource

    pred_a = Annotation(
        "armor_v2",
        0,
        0,
        ((30.0, 30.0), (30.0, 90.0), (90.0, 90.0), (90.0, 30.0)),
        confidence=0.90,
        source=AnnotationSource.MODEL,
    )
    pred_a_dup = Annotation(
        "armor_v2",
        0,
        0,
        ((32.0, 31.0), (31.0, 91.0), (91.0, 90.0), (92.0, 31.0)),
        confidence=0.95,
        source=AnnotationSource.MODEL,
    )
    manual_b = Annotation(
        "armor_v2",
        1,
        1,
        ((180.0, 60.0), (180.0, 120.0), (240.0, 120.0), (240.0, 60.0)),
        source=AnnotationSource.MANUAL,
    )
    win.current_doc.annotations.append(manual_b)
    win._sync_ui_from_doc()

    item1 = AutoLabelItemResult(
        relative_path=Path("f03.png"),
        image_width=320,
        image_height=240,
        annotations=(pred_a,),
        provider="FakeCPU",
    )
    item2 = AutoLabelItemResult(
        relative_path=Path("f03.png"),
        image_width=320,
        image_height=240,
        annotations=(pred_a_dup,),
        provider="FakeCPU",
    )

    win.settings.inference.single_infer_mode = "dedup_append"
    win._commit_single_prediction(item1)
    assert len(win.current_doc.annotations) == 2
    # Second identical/overlapping run does NOT stack a 3rd duplicate box
    win._commit_single_prediction(item2)
    assert len(win.current_doc.annotations) == 2

    # replace_model swaps old model prediction for pred_a_dup while preserving manual_b
    win.settings.inference.single_infer_mode = "replace_model"
    win._commit_single_prediction(item2)
    assert len(win.current_doc.annotations) == 2
    assert {a.id for a in win.current_doc.annotations} == {manual_b.id, pred_a_dup.id}
    win.undo()
    assert {a.id for a in win.current_doc.annotations} == {manual_b.id, pred_a.id}
    win.close()


def test_adaptive_loupe_zoom_and_shift_precision_damping_on_large_image(
    qapp, tmp_path: Path, monkeypatch
):
    del qapp
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    img_dir = tmp_path / "large_frames"
    img_dir.mkdir(parents=True)
    # 1600x1200 image fitted into 800x600 canvas -> viewport.zoom ~= 0.5 (1 screen px = 2 img px)
    arr = np.full((1200, 1600, 3), 40, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(img_dir / "big.png"))

    cfg_path = tmp_path / "settings.json"
    win = create_main_window(
        build_parser().parse_args(["--images", str(img_dir), "--config", str(cfg_path)])
    )
    win.canvas.resize(800, 600)
    win.canvas.fit_view()

    # Adaptive loupe zoom: at least base zoom (10x) and at least 3x main canvas zoom (capped 32x)
    assert win.canvas.loupe_base_zoom == pytest.approx(10.0)
    assert win.canvas.effective_loupe_zoom == pytest.approx(10.0)
    win.canvas.viewport.zoom = 5.0
    assert win.canvas.effective_loupe_zoom == pytest.approx(15.0)
    win.canvas.viewport.zoom = 12.0
    assert win.canvas.effective_loupe_zoom == pytest.approx(32.0)

    # Restore fit (~0.5 zoom) and adjust base loupe zoom via adjust_loupe_zoom (Ctrl+Wheel backend)
    win.canvas.fit_view()
    win.canvas.adjust_loupe_zoom(4.0)
    assert win.canvas.loupe_base_zoom == pytest.approx(14.0)
    assert win.settings.loupe_zoom == pytest.approx(14.0)
    win.canvas.set_loupe_zoom(10.0)

    # Start creating corners and move mouse near (400, 300) in widget space
    win.toolbar_panel.set_preset("armor_v2")
    win._start_new_annotation()
    start_w = QPointF(400.0, 300.0)
    win.canvas.mouseMoveEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseMove,
            start_w,
            start_w,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    start_img = win.canvas._active_tool.draft.cursor_pos
    assert start_img is not None

    # Hold Shift -> precision aim engages at 1:1 loupe-pixel ratio (1 / 10.0 img px per screen px)
    win.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier)
    )
    assert win.canvas.is_precision_aim_active
    moved_w = QPointF(420.0, 310.0)  # +20 screen px in X, +10 screen px in Y
    win.canvas.mouseMoveEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseMove,
            moved_w,
            moved_w,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ShiftModifier,
        )
    )
    damped_img = win.canvas._precision_img_pos
    assert damped_img is not None
    # Without Shift, +20 screen px at zoom~0.5 would jump ~40 img px; with Shift it moves exact +2.0 img px!
    assert damped_img[0] - start_img[0] == pytest.approx(2.0, abs=1e-3)
    assert damped_img[1] - start_img[1] == pytest.approx(1.0, abs=1e-3)
    assert not win.canvas.grab().isNull()

    # Clicking while holding Shift places the corner at the EXACT damped coordinate, not raw moved_w
    win.canvas.mousePressEvent(
        QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            moved_w,
            moved_w,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
        )
    )
    placed = win.canvas._active_tool.draft.points[0]
    assert placed[0] == pytest.approx(damped_img[0], abs=1e-3)
    assert placed[1] == pytest.approx(damped_img[1], abs=1e-3)

    # Releasing Shift exits precision aim cleanly
    win.keyReleaseEvent(
        QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_Shift, Qt.KeyboardModifier.NoModifier)
    )
    assert not win.canvas.is_precision_aim_active
    win.close()
