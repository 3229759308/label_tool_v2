"""Infrastructure tests: Chinese/Unicode image I/O, atomic .bak writes, legacy v1 JSON compat."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from armor_labeler.domain import Annotation, ImageDocument, PresetRegistry
from armor_labeler.infrastructure.platform.image_io import read_image_bgr, read_image_size
from armor_labeler.infrastructure.platform.paths import (
    default_data_dir,
    default_datasets_dir,
    default_models_dir,
    default_workspace_dir,
)
from armor_labeler.infrastructure.storage import JsonAnnotationRepository


def test_unicode_chinese_path_image_io(tmp_path: Path):
    chinese_dir = tmp_path / "测试目录 空格"
    chinese_dir.mkdir(parents=True)
    img_path = chinese_dir / "白旧3_2m_亮_f0000000.png"

    arr = np.full((120, 160, 3), 88, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(img_path))

    loaded = read_image_bgr(img_path)
    assert loaded.shape == (120, 160, 3)
    assert read_image_size(img_path) == (160, 120)


def test_atomic_backup_and_nested_legacy_v1_json_compatibility(tmp_path: Path):
    presets = PresetRegistry()
    repo = JsonAnnotationRepository(tmp_path / "labels")

    # Exact legacy v1 nested schema: {"schema_version": 1, "image": {"relative_path", "width", "height"}, ...}
    rel = Path("sub/sample.png")
    legacy_file = repo.label_path_for(rel)
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_payload = {
        "schema_version": 1,
        "image": {"relative_path": "sub/sample.png", "width": 640, "height": 480},
        "reviewed": True,
        "annotations": [
            {
                "id": "legacy-1",
                "color_id": 1,
                "class_id": 3,
                "points": [[10, 10], [10, 50], [50, 50], [50, 10]],
                "confidence": 0.88,
                "source": "model",
            }
        ],
    }
    legacy_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = repo.load(tmp_path / rel, rel, presets)
    assert loaded.reviewed
    assert (loaded.width, loaded.height) == (640, 480)
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].preset_id == "armor_corners"
    assert loaded.annotations[0].class_id == 3

    # Saving updates file atomically and creates .json.bak backup of previous version
    doc2 = ImageDocument(
        image_path=tmp_path / rel,
        relative_path=rel,
        width=640,
        height=480,
        annotations=[Annotation("armor_v2", 0, 1, ((20, 20), (20, 60), (60, 60), (60, 20)))],
        reviewed=False,
    )
    repo.save(doc2, presets)
    bak = legacy_file.with_name(f"{legacy_file.name}.bak")
    assert bak.is_file()
    assert json.loads(bak.read_text(encoding="utf-8"))["schema_version"] == 1
    saved_json = json.loads(legacy_file.read_text(encoding="utf-8"))
    assert saved_json["schema_version"] == 2
    assert saved_json["image"] == {"relative_path": "sub/sample.png", "width": 640, "height": 480}


def test_sidecar_mode_portable_across_root_and_subfolder_depth(tmp_path: Path):
    presets = PresetRegistry()
    corpus_root = tmp_path / "corpus"
    clip_dir = corpus_root / "旧步兵3" / "蓝旧3_2m_正常"
    clip_dir.mkdir(parents=True)
    img_path = clip_dir / "蓝旧3_2m_正常_f0000000.png"
    arr = np.full((120, 160, 3), 64, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(img_path))

    # Save when opened at corpus root -> sidecar JSON sits beside image with portable basename
    root_repo = JsonAnnotationRepository(corpus_root, sidecar=True)
    rel_from_root = img_path.relative_to(corpus_root)
    doc = ImageDocument(
        image_path=img_path,
        relative_path=rel_from_root,
        width=160,
        height=120,
        annotations=[
            Annotation("armor_shenzhen_0526", 0, 3, ((10, 10), (10, 50), (50, 50), (50, 10)))
        ],
        reviewed=True,
    )
    saved_path = root_repo.save(doc, presets)
    assert saved_path == clip_dir / "蓝旧3_2m_正常_f0000000.png.json"
    saved_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved_json["image"]["relative_path"] == "蓝旧3_2m_正常_f0000000.png"

    # Load from both corpus root and individual clip subfolder without corruption
    loaded_from_root = root_repo.load(img_path, rel_from_root, presets)
    assert loaded_from_root.reviewed
    assert len(loaded_from_root.annotations) == 1

    clip_repo = JsonAnnotationRepository(clip_dir, sidecar=True)
    loaded_from_clip = clip_repo.load(img_path, Path(img_path.name), presets)
    assert loaded_from_clip.reviewed
    assert len(loaded_from_clip.annotations) == 1


def test_real_corpus_sidecar_labels_load_cleanly_if_mounted():
    corpus_dir = Path("/data/workspace/corpus")
    if not corpus_dir.is_dir():
        pytest.skip("Real corpus dataset not mounted under /data/workspace/corpus")

    presets = PresetRegistry()
    repo = JsonAnnotationRepository(
        corpus_dir,
        default_legacy_preset_id="armor_shenzhen_0526",
        sidecar=True,
    )
    sample_jsons = sorted(corpus_dir.rglob("*.png.json"))[:20]
    assert sample_jsons, "Expected sidecar label JSON files under /data/workspace/corpus"
    for jf in sample_jsons:
        img_path = jf.with_name(jf.name[: -len(".json")])
        if not img_path.is_file():
            continue
        doc = repo.load(img_path, img_path.relative_to(corpus_dir), presets)
        assert doc.width > 0
        assert doc.height > 0


def test_shared_data_layout_default_paths_and_env_fallbacks(tmp_path: Path, monkeypatch):
    data_root = tmp_path / "data"
    corpus_dir = data_root / "workspace" / "corpus"
    datasets_dir = data_root / "datasets"
    models_dir = data_root / "models"
    for d in (
        corpus_dir,
        data_root / "workspace" / "inbox" / "manual",
        data_root / "workspace" / "quarantine",
        datasets_dir,
        models_dir / "teachers",
        models_dir / "releases",
    ):
        d.mkdir(parents=True)

    for key in (
        "ARMOR_LABELER_DATA_DIR",
        "ARMOR_DATA_DIR",
        "ARMOR_LABELER_WORKSPACE_DIR",
        "ARMOR_LABELER_DATASETS_DIR",
        "ARMOR_LABELER_MODELS_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    # ARMOR_DATA_DIR resolves all standard /data subdirectories
    monkeypatch.setenv("ARMOR_DATA_DIR", str(data_root))
    assert default_data_dir() == data_root.resolve()
    assert default_workspace_dir() == corpus_dir.resolve()
    assert default_datasets_dir() == datasets_dir.resolve()
    assert default_models_dir() == models_dir.resolve()

    # Non-existent ARMOR_LABELER_DATA_DIR falls back cleanly to ARMOR_DATA_DIR
    monkeypatch.setenv("ARMOR_LABELER_DATA_DIR", str(tmp_path / "missing_data"))
    assert default_data_dir() == data_root.resolve()

    # Explicit overrides take precedence when valid
    inbox_dir = data_root / "workspace" / "inbox" / "manual"
    monkeypatch.setenv("ARMOR_LABELER_WORKSPACE_DIR", str(inbox_dir))
    assert default_workspace_dir() == inbox_dir.resolve()
