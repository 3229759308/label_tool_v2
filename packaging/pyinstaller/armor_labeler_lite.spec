# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Armor Labeler v2 — LITE tier (manual annotation only, zero inference deps)."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parents[1]
SRC = ROOT / "src"

a = Analysis(
    [str(ROOT / "packaging" / "pyinstaller" / "entrypoint.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=[(str(ROOT / "configs"), "configs")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "armor_labeler.infrastructure.inference",
        "openvino",
        "onnxruntime",
        "onnx",
        "torch",
        "torchvision",
        "scipy",
        "matplotlib",
        "pytest",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="armor-labeler-lite",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="armor-labeler-lite",
)
