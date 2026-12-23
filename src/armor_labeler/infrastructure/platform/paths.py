"""Cross-platform configuration, resource, and log paths (Windows %APPDATA% & Linux XDG)."""

from __future__ import annotations

import sys
from pathlib import Path

from platformdirs import user_config_dir, user_log_dir

APP_NAME = "armor-labeler-v2"
APP_AUTHOR = "RoboMasterVision"


def bundled_configs_dir() -> Path:
    """Locate shipped configs/ directory both in source mode and frozen PyInstaller bundles."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidate = Path(meipass) / "configs"
            if candidate.is_dir():
                return candidate
        return Path(sys.executable).resolve().parent / "_internal" / "configs"
    return Path(__file__).resolve().parents[4] / "configs"


def app_config_path() -> Path:
    """Writable per-user settings JSON path."""
    return Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "settings.json"


def app_log_path() -> Path:
    """Writable per-user rotating log file path."""
    return Path(user_log_dir(APP_NAME, APP_AUTHOR)) / "armor_labeler.log"
