"""Application layer tests: Command undo merging, WorkspaceService, ExportService, AutoLabelService."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from armor_labeler.application import (
    AddAnnotationCommand,
    AppSettings,
    AutoLabelService,
    ExportOptions,
    ExportService,
    InferenceSettings,
    ReplaceAnnotationCommand,
    SettingsService,
    UndoStack,
    WorkspaceService,
)
from armor_labeler.application.workspace_service import default_labels_dir
from armor_labeler.domain import (
    Annotation,
    AnnotationSource,
    CancelToken,
    ExportFormat,
    ImageDocument,
    PresetRegistry,
    ReviewStatus,
    box_points,
)
from armor_labeler.infrastructure.exporters import default_exporters
from armor_labeler.infrastructure.platform.image_io import read_image_bgr, read_image_size
from armor_labeler.infrastructure.storage import JsonAnnotationRepository


def _create_workspace(tmp_path: Path) -> tuple[WorkspaceService, PresetRegistry, Path]:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    for name in ("a.png", "sub/b.png", "c.png"):
        p = img_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.imwrite(str(p), frame)

    presets = PresetRegistry()
    repo = JsonAnnotationRepository(lbl_dir)
    ws = WorkspaceService(img_dir, lbl_dir, repo, presets, read_image_size)
    ws.scan()
    return ws, presets, tmp_path


def test_undo_stack_merges_continuous_drag_commands(tmp_path: Path):
    doc = ImageDocument(
        image_path=tmp_path / "a.png",
        relative_path=Path("a.png"),
        width=320,
        height=240,
    )
    stack = UndoStack()
    ann0 = Annotation("armor_v2", 0, 1, ((10.0, 10.0), (10.0, 40.0), (40.0, 40.0), (40.0, 10.0)))
    stack.push(AddAnnotationCommand(ann0), doc)

    ann1 = ann0.with_updates(points=((15.0, 10.0), (10.0, 40.0), (40.0, 40.0), (40.0, 10.0)))
    ann2 = ann0.with_updates(points=((25.0, 10.0), (10.0, 40.0), (40.0, 40.0), (40.0, 10.0)))
    stack.push(ReplaceAnnotationCommand(ann0, ann1, merge_key="drag_1"), doc)
    stack.push(ReplaceAnnotationCommand(ann1, ann2, merge_key="drag_1"), doc)

    assert doc.annotations[0].points[0] == (25.0, 10.0)
    # Single undo reverts entire merged drag back to ann0!
    assert stack.undo(doc)
    assert doc.annotations[0].points[0] == (10.0, 10.0)
    assert stack.redo(doc)
    assert doc.annotations[0].points[0] == (25.0, 10.0)


def test_export_service_zero_copy_manifest_and_corrupt_abort(tmp_path: Path):
    ws, presets, root = _create_workspace(tmp_path)

    # Save a.png with armor_v2 (including an OOB corner allowed in custom_10col)
    doc_a = ws.load_document(Path("a.png"))
    doc_a.annotations.append(
        Annotation("armor_v2", 1, 0, ((-4.0, 20.0), (10.0, 60.0), (50.0, 60.0), (50.0, 20.0)))
    )
    doc_a.reviewed = True
    ws.save_document(doc_a)

    # Save sub/b.png as reviewed empty image for armor_v2
    doc_b = ws.load_document(Path("sub/b.png"))
    doc_b.reviewed = True
    doc_b.empty_preset_id = "armor_v2"
    ws.save_document(doc_b)

    exp_svc = ExportService(default_exporters(), presets)
    res = exp_svc.export(
        ws,
        ExportOptions(
            output_parent=root / "exports",
            corner_format=ExportFormat.CUSTOM_10COL,
            reviewed_only=True,
            relative_image_root=True,
            export_name="export_v2",
        ),
    )

    assert res.exported_images == 2
    assert res.exported_annotations == 1
    manifest_file = res.manifest_paths[0]
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["format"] == "custom-head-pixels"
    assert manifest["point_names"] == ["LT", "LB", "RB", "RT"]
    assert len(manifest["images"]) == 2
    # Verify relative image_root resolves cleanly back to ws.images_dir without copying images
    assert (manifest_file.parent / manifest["image_root"]).resolve() == ws.images_dir

    # YOLO-Pose export must reject OOB point AND clean up temporary staging dir (no leftover files!)
    export_parent = root / "exports"
    before_entries = set(export_parent.iterdir())
    with pytest.raises(ValueError, match="out-of-bounds"):
        exp_svc.export(
            ws,
            ExportOptions(
                output_parent=export_parent,
                corner_format=ExportFormat.YOLO_POSE,
                reviewed_only=True,
                export_name="export_yolo_fail",
            ),
        )
    assert set(export_parent.iterdir()) == before_entries

    # Dimension mismatch check protects against swapped/resized image files
    with pytest.raises(ValueError, match="does not match"):
        ws.load_document(Path("a.png"), actual_size=(640, 480))

    # Corrupt JSON in c.png must abort export & block overwrite
    bad_json = ws.repository.label_path_for(Path("c.png"))
    bad_json.write_text("{broken json", encoding="utf-8")
    ws.scan()
    assert ws.summary_counts()[ReviewStatus.CORRUPT] == 1
    with pytest.raises(ValueError, match="corrupt"):
        exp_svc.export(
            ws,
            ExportOptions(output_parent=root / "exports", export_name="export_corrupt_abort"),
        )


def test_batch_autolabel_protects_existing_labels_and_supports_cancel(tmp_path: Path):
    ws, presets, _ = _create_workspace(tmp_path)

    # Pre-save a.png manually -> batch must skip it
    doc_a = ws.load_document(Path("a.png"))
    doc_a.annotations.append(Annotation("bbox_two_color", 0, 0, box_points((10, 10), (50, 50))))
    doc_a.reviewed = True
    ws.save_document(doc_a)

    cancel = CancelToken()
    seen: list[Path] = []

    def fake_predict(_img, _settings, preset):
        return [
            Annotation(
                preset_id=preset.preset_id,
                color_id=0,
                class_id=0,
                points=((20.0, 20.0), (20.0, 60.0), (60.0, 60.0), (60.0, 20.0)),
                confidence=0.91,
                source=AnnotationSource.MODEL,
            )
        ], "FakeCPU"

    svc = AutoLabelService(fake_predict, read_image_bgr, presets)

    def on_progress(_done, _total, item):
        seen.append(item.relative_path)
        cancel.cancel()  # Cancel right after first unsaved image

    summary = svc.run_batch_unsaved(
        workspace=ws,
        settings=InferenceSettings(),
        preset_id="armor_v2",
        cancel_token=cancel,
        on_progress=on_progress,
    )
    assert summary.skipped_existing == 1
    assert summary.processed == 1
    assert summary.saved == 1
    assert summary.cancelled
    # Existing manual reviewed file untouched
    reloaded_a = ws.load_document(Path("a.png"))
    assert reloaded_a.reviewed
    assert reloaded_a.annotations[0].preset_id == "bbox_two_color"
    # Newly auto-labeled image saved as PENDING (reviewed=False)
    reloaded_auto = ws.load_document(seen[0])
    assert not reloaded_auto.reviewed
    assert reloaded_auto.annotations[0].source == AnnotationSource.MODEL


def test_settings_service_persists_and_validates_offline_exposure(tmp_path: Path):
    cfg_path = tmp_path / "settings.json"
    svc = SettingsService(cfg_path)

    # Missing field in older settings defaults gracefully to 0.0 EV
    cfg_path.write_text('{"schema_version": 2, "active_preset_id": "armor_v2"}\n', encoding="utf-8")
    loaded = svc.load()
    assert loaded.offline_exposure_ev == 0.0

    # Round-trip save/load preserves configured exposure
    loaded.offline_exposure_ev = 3.5
    svc.save(loaded)
    reloaded = svc.load()
    assert reloaded.offline_exposure_ev == 3.5

    # Out-of-range values fail strict validation
    with pytest.raises(ValueError, match="offline_exposure_ev"):
        AppSettings.from_dict({"offline_exposure_ev": -0.5})
    with pytest.raises(ValueError, match="offline_exposure_ev"):
        AppSettings.from_dict({"offline_exposure_ev": 6.5})


def test_default_labels_dir_matches_unified_data_workspace_sidecar_rules(tmp_path: Path):
    corpus_clip = tmp_path / "data" / "workspace" / "corpus" / "旧步兵3" / "蓝旧3_2m"
    inbox_clip = tmp_path / "data" / "workspace" / "inbox" / "manual" / "新步兵" / "clip01"
    quarantine_clip = tmp_path / "data" / "workspace" / "quarantine" / "20261209_invalid" / "clip01"
    other_ws_dir = tmp_path / "workspace" / "misc_images"
    external_dir = tmp_path / "external_raw"
    sidecar_external = tmp_path / "external_with_sidecar"

    for d in (
        corpus_clip,
        inbox_clip,
        quarantine_clip,
        other_ws_dir,
        external_dir,
        sidecar_external,
    ):
        d.mkdir(parents=True)
    (sidecar_external / "sample.png.json").write_text("{}", encoding="utf-8")

    # Unified /data/workspace/{corpus,inbox,quarantine} and existing sidecars stay co-located
    assert default_labels_dir(corpus_clip) == corpus_clip.resolve()
    assert default_labels_dir(inbox_clip) == inbox_clip.resolve()
    assert default_labels_dir(quarantine_clip) == quarantine_clip.resolve()
    assert default_labels_dir(sidecar_external) == sidecar_external.resolve()

    # Non-sidecar directories outside corpus/inbox/quarantine retain sibling *_labels convention
    assert default_labels_dir(other_ws_dir) == other_ws_dir.resolve().with_name(
        "misc_images_labels"
    )
    assert default_labels_dir(external_dir) == external_dir.resolve().with_name(
        "external_raw_labels"
    )
    assert default_labels_dir(external_dir, shenzhen_suffix=True) == (
        external_dir.resolve().with_name("external_raw_shenzhen_labels")
    )
