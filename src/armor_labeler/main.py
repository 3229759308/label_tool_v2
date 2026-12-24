"""Composition Root & CLI entrypoint (`armor-labeler`)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QLibraryInfo, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QMessageBox

from .application.autolabel_service import AutoLabelService
from .application.export_service import ExportService
from .application.settings_service import SettingsService
from .capabilities import detect_capabilities
from .domain.presets import PresetRegistry
from .infrastructure.exporters import default_exporters
from .infrastructure.platform.image_io import read_image_bgr
from .infrastructure.platform.logging_setup import configure_logging
from .infrastructure.platform.paths import APP_NAME, app_config_path, bundled_configs_dir
from .ui.main_window import MainWindow
from .ui.theme import DARK_STYLESHEET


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
        help="Initialize MainWindow, run real Qt event loop briefly, and exit 0",
    )
    return parser


def _install_exception_handler(log_path: Path | None) -> None:
    logger = logging.getLogger(APP_NAME)
    previous = sys.excepthook

    def report(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt | SystemExit):
            previous(exc_type, exc, tb)
            return
        logger.error("Unhandled application error", exc_info=(exc_type, exc, tb))
        msg = str(exc) + (f"\n\n日志：{log_path}" if log_path else "")
        QMessageBox.critical(QApplication.activeWindow(), "程序错误", msg)

    sys.excepthook = report


def create_main_window(args: argparse.Namespace) -> MainWindow:
    capabilities = detect_capabilities()
    presets = PresetRegistry()
    presets.load_directory(bundled_configs_dir() / "presets")

    cfg_path = args.config.expanduser().resolve() if args.config else app_config_path()
    settings_service = SettingsService(cfg_path)
    export_service = ExportService(exporters=default_exporters(), presets=presets)

    autolabel_service: AutoLabelService | None = None
    clear_cache_fn = None
    model_adapters = ()
    if capabilities.inference_available:
        from .infrastructure.inference.plugin import InferencePlugin

        plugin = InferencePlugin()
        for spec in plugin.adapters.provided_presets():
            presets.register(spec)
        model_adapters = plugin.adapters.all()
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
        model_adapters=model_adapters,
        clear_inference_cache_fn=clear_cache_fn,
    )

    if args.model is not None and window.inference_panel is not None:
        resolved = str(args.model.expanduser().resolve())
        window.settings.inference.model_path = resolved
        if Path(resolved).name.casefold() == "shenzhen-0526.onnx" and args.config is None:
            window.settings.inference.adapter = "shenzhen_0526"
        window.inference_panel.sync_from_settings(window.settings.inference)

    if args.images is not None:
        window.open_workspace(args.images, args.labels)

    return window


def _configure_qt_runtime() -> None:
    # Prevent opencv-python wheel from overriding PySide6 platform plugins or fonts
    qt_plugins = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    if qt_plugins:
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(Path(qt_plugins) / "platforms")
    if "cv2" in os.environ.get("QT_QPA_FONTDIR", ""):
        os.environ.pop("QT_QPA_FONTDIR", None)


def main(argv: list[str] | None = None) -> int:
    cv2.setNumThreads(1)
    log_path = configure_logging()
    _configure_qt_runtime()
    args = build_parser().parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Armor Labeler v2")
    app.setOrganizationName("RoboMasterVision")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    bundled_font = bundled_configs_dir().parent / "fonts" / "NotoSansCJK-Regular.ttc"
    if bundled_font.is_file():
        QFontDatabase.addApplicationFont(str(bundled_font))
        app.setFont(QFont("Noto Sans CJK SC", 10))

    _install_exception_handler(log_path)

    window = create_main_window(args)
    window.show()

    if args.smoke_test:

        def finish() -> None:
            sys.stdout.write("ARMOR_LABELER_SMOKE_OK\n")
            sys.stdout.flush()
            window.close()
            app.quit()

        QTimer.singleShot(250, finish)

    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
