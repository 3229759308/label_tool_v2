"""Architecture fitness tests enforcing strict layer dependency boundaries & Lite isolation."""

from __future__ import annotations

import ast
from pathlib import Path

from armor_labeler.capabilities import detect_capabilities

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "armor_labeler"


def _collect_imported_roots(directory: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for py_file in sorted(directory.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
                imports.add(node.module)
        found[str(py_file.relative_to(SRC_ROOT))] = imports
    return found


def test_domain_layer_has_zero_ui_cv_or_inference_dependencies():
    forbidden = {
        "PySide6",
        "cv2",
        "openvino",
        "onnxruntime",
        "onnx",
        "application",
        "infrastructure",
        "ui",
    }
    by_file = _collect_imported_roots(SRC_ROOT / "domain")
    assert by_file, "Expected domain Python files"
    for rel, imports in by_file.items():
        bad = forbidden.intersection(imports)
        assert not bad, f"domain/{rel} violates architecture boundary by importing: {bad}"


def test_application_layer_has_zero_qt_or_infrastructure_imports():
    forbidden = {"PySide6", "ui", "infrastructure", "cv2", "openvino", "onnxruntime"}
    by_file = _collect_imported_roots(SRC_ROOT / "application")
    assert by_file, "Expected application Python files"
    for rel, imports in by_file.items():
        bad = forbidden.intersection(imports)
        assert not bad, f"application/{rel} violates architecture boundary by importing: {bad}"


def test_force_lite_capability_disables_inference_cleanly(monkeypatch):
    monkeypatch.setenv("ARMOR_LABELER_FORCE_LITE", "1")
    caps = detect_capabilities()
    assert caps.tier == "lite"
    assert not caps.inference_available
    assert caps.available_backends == ()
