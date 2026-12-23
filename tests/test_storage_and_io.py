"""Infrastructure tests: Chinese/Unicode image I/O, atomic .bak writes, legacy v1 JSON compat."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from armor_labeler.domain import Annotation, ImageDocument, PresetRegistry
from armor_labeler.infrastructure.platform.image_io import read_image_bgr, read_image_size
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


def test_atomic_backup_and_legacy_v1_json_compatibility(tmp_path: Path):
    presets = PresetRegistry()
    repo = JsonAnnotationRepository(tmp_path / "labels")

    # Simulate legacy v1 JSON (no preset_id field, schema_version=1)
    rel = Path("sub/sample.png")
    legacy_file = repo.label_path_for(rel)
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_payload = {
        "schema_version": 1,
        "image": "sub/sample.png",
        "image_width": 640,
        "image_height": 480,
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
    assert json.loads(legacy_file.read_text(encoding="utf-8"))["schema_version"] == 2
