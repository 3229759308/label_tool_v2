"""Offscreen PySide6 GUI regression tests covering Lite & Full parity, tools, ConfigDialog, and save."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from armor_labeler.capabilities import detect_capabilities
from armor_labeler.domain import BoxDrawMode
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

    # Lite mode: inference_panel must NOT be mounted, manual panels & labels switcher present
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    lite_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert lite_win.inference_panel is None
    assert "[LITE]" in lite_win.windowTitle()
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

    # Full mode: inference_panel MUST be mounted with preprocess & output_space controls
    full_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert full_win.inference_panel is not None
    assert full_win.inference_panel.preprocess_combo.count() == 2
    assert full_win.inference_panel.output_space_combo.count() == 2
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

    # 3. Switch to bbox_two_color + drag mode and create a box
    win.toolbar_panel.set_preset("bbox_two_color")
    win.toolbar_panel.set_box_mode(BoxDrawMode.DRAG.value)
    win._start_new_annotation()
    drag_tool = win.canvas._active_tool
    p1 = win.canvas.viewport.image_to_widget(180.0, 50.0)
    p2 = win.canvas.viewport.image_to_widget(260.0, 140.0)
    drag_tool.on_mouse_press(win.canvas, p1, Qt.MouseButton.LeftButton)
    drag_tool.on_mouse_move(win.canvas, p2)
    drag_tool.on_mouse_release(win.canvas, p2, Qt.MouseButton.LeftButton)

    assert len(win.current_doc.annotations) == 2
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
