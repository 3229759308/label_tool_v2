"""Composition Root & CLI entrypoint (`armor-labeler`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication

from .application.autolabel_service import AutoLabelService
from .application.export_service import ExportService
from .application.settings_service import SettingsService
from .capabilities import detect_capabilities
from .domain.presets import PresetRegistry
from .infrastructure.exporters import default_exporters
from .infrastructure.platform.image_io import read_image_bgr
from .infrastructure.platform.logging_setup import configure_logging
from .infrastructure.platform.paths import app_config_path, bundled_configs_dir
from .ui.main_window import MainWindow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Armor Labeler v2 (Lite / Full)")
    parser.add_argument("--images", type=Path, default=None, help="Directory of images to open")
    parser.add_argument("--labels", type=Path, default=None, help="Optional labels directory")
    parser.add_argument("--config", type=Path, default=None, help="Optional settings JSON path")
    parser.add_argument(
        "--model", type=Path, default=None, help="Override inference model (.onnx/.xml)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Initialize MainWindow headlessly and exit 0 (for CI & packaging checks)",
    )
    return parser


def create_main_window(args: argparse.Namespace) -> MainWindow:
    capabilities = detect_capabilities()
    presets = PresetRegistry()
    presets.load_directory(bundled_configs_dir() / "presets")

    cfg_path = args.config.expanduser().resolve() if args.config else app_config_path()
    settings_service = SettingsService(cfg_path)
    export_service = ExportService(exporters=default_exporters(), presets=presets)

    autolabel_service: AutoLabelService | None = None
    clear_cache_fn = None
    if capabilities.inference_available:
        from .infrastructure.inference.plugin import InferencePlugin

        plugin = InferencePlugin()
        autolabel_service = AutoLabelService(
            predictor_fn=plugin.predict,
            image_reader_fn=read_image_bgr,
            presets=presets,
        )
        clear_cache_fn = plugin.clear_cache

    window = MainWindow(
        capabilities=capabilities,
        presets=presets,
        settings_service=settings_service,
        export_service=export_service,
        autolabel_service=autolabel_service,
        clear_inference_cache_fn=clear_cache_fn,
    )

    if args.model is not None and window.inference_panel is not None:
        resolved = str(args.model.expanduser().resolve())
        window.settings.inference.model_path = resolved
        window.inference_panel.model_edit.setText(resolved)

    if args.images is not None:
        window.open_workspace(args.images, args.labels)

    return window


def main(argv: list[str] | None = None) -> int:
    cv2.setNumThreads(1)
    configure_logging()
    args = build_parser().parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    window = create_main_window(args)

    if args.smoke_test:
        window.close()
        return 0

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
