"""Offscreen PySide6 GUI regression tests covering Lite & Full tiers, Canvas tools, and autosave."""

from __future__ import annotations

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

    # Lite mode: inference_panel must NOT be mounted
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    lite_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert lite_win.inference_panel is None
    assert "[LITE]" in lite_win.windowTitle()
    lite_win.close()


@pytest.mark.full
def test_full_tier_mounts_inference_panel(qapp, tmp_path: Path, monkeypatch):
    del qapp
    monkeypatch.delenv("ARMOR_LABELER_FORCE_LITE", raising=False)
    if not detect_capabilities().inference_available:
        pytest.skip("Optional Full-tier inference dependencies are not installed")

    cfg_path = tmp_path / "settings.json"
    parser = build_parser()

    # Full mode: inference_panel MUST be mounted
    full_win = create_main_window(parser.parse_args(["--config", str(cfg_path)]))
    assert full_win.inference_panel is not None
    assert "[FULL]" in full_win.windowTitle()
    full_win.close()


def test_canvas_corners_and_bbox_tools_undo_and_save(qapp, tmp_path: Path, monkeypatch):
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

    # 1. Create 4-corner armor with CreateCornersTool (including right-click pop)
    win.toolbar_panel.set_preset("armor_v2")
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
    assert len(tool.draft.points) == 1  # Right-click undid wrong second point
    for px, py in pts_img[1:]:
        tool.on_mouse_press(
            win.canvas, win.canvas.viewport.image_to_widget(px, py), Qt.MouseButton.LeftButton
        )

    assert len(win.current_doc.annotations) == 1
    assert win.current_doc.annotations[0].preset_id == "armor_v2"

    # 2. Switch to bbox_two_color + drag mode and create a box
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
    assert win.current_doc.annotations[1].preset_id == "bbox_two_color"

    # 3. Undo & redo work cleanly
    win.undo()
    assert len(win.current_doc.annotations) == 1
    win.redo()
    assert len(win.current_doc.annotations) == 2

    # 4. Mark reviewed and save to disk
    win.inspector_panel.reviewed_cb.setChecked(True)
    win.save_current_document()
    assert (lbl_dir / "白旧3_01.png.json").is_file()
    win.close()
