# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Armor Labeler v2 — FULL tier (Lite + OpenVINO & ONNX Runtime plugins)."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parents[1]
SRC = ROOT / "src"

pathex = [str(SRC)]
datas = [(str(ROOT / "configs"), "configs")]
binaries = []
hiddenimports = [
    "armor_labeler.infrastructure.inference",
    "armor_labeler.infrastructure.inference.plugin",
]

# Work around PyInstaller 6.12 + setuptools>=71 where pkg_resources -> jaraco.context
# imports vendored `backports.tarfile` without PyInstaller discovering setuptools._vendor.
try:
    import setuptools

    vendor_dir = Path(setuptools.__file__).resolve().parent / "_vendor"
    if vendor_dir.is_dir():
        pathex.append(str(vendor_dir))
        if (vendor_dir / "backports").is_dir():
            hiddenimports += ["backports", "backports.tarfile"]
except Exception:
    pass

for pkg in ("openvino", "onnxruntime", "onnx"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "packaging" / "pyinstaller" / "entrypoint.py")],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="armor-labeler-full",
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
    name="armor-labeler-full",
)
