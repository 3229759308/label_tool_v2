"""Cross-platform configuration, resource, shared data/models, and log paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from platformdirs import user_config_dir, user_log_dir

APP_NAME = "armor-labeler-v2"
APP_AUTHOR = "RoboMasterVision"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def bundled_configs_dir() -> Path:
    """Locate shipped configs/ directory both in source mode and frozen PyInstaller bundles."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidate = Path(meipass) / "configs"
            if candidate.is_dir():
                return candidate
        return Path(sys.executable).resolve().parent / "_internal" / "configs"
    return repo_root() / "configs"


def _resolve_existing_dir(raw: str) -> Path | None:
    text = raw.strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    if not candidate.is_absolute():
        rel_to_repo = (repo_root() / candidate).resolve()
        if rel_to_repo.is_dir():
            return rel_to_repo
    return None


def default_data_dir() -> Path | None:
    """Resolve the shared data root (ARMOR_LABELER_DATA_DIR -> ARMOR_DATA_DIR -> /data -> ../data)."""
    for env_key in ("ARMOR_LABELER_DATA_DIR", "ARMOR_DATA_DIR"):
        resolved = _resolve_existing_dir(os.environ.get(env_key, ""))
        if resolved is not None:
            return resolved
    if Path("/data").is_dir():
        return Path("/data")
    sibling = repo_root().parent / "data"
    if sibling.is_dir():
        return sibling
    return None


def default_workspace_dir() -> Path | None:
    """Resolve the default labeling image workspace under shared /data."""
    env_ws = _resolve_existing_dir(os.environ.get("ARMOR_LABELER_WORKSPACE_DIR", ""))
    if env_ws is not None:
        return env_ws
    data_dir = default_data_dir()
    if data_dir is not None:
        for rel in ("workspace/corpus", "workspace/inbox", "workspace", ""):
            candidate = data_dir / rel if rel else data_dir
            if candidate.is_dir():
                return candidate
    return None


def default_datasets_dir() -> Path | None:
    """Resolve the shared versioned datasets export root under /data/datasets."""
    env_datasets = _resolve_existing_dir(os.environ.get("ARMOR_LABELER_DATASETS_DIR", ""))
    if env_datasets is not None:
        return env_datasets
    data_dir = default_data_dir()
    if data_dir is not None:
        datasets_dir = data_dir / "datasets"
        if datasets_dir.is_dir():
            return datasets_dir
    return None


def default_models_dir() -> Path | None:
    """Resolve the shared model library directory under /data/models."""
    env_models = _resolve_existing_dir(os.environ.get("ARMOR_LABELER_MODELS_DIR", ""))
    if env_models is not None:
        return env_models
    data_dir = default_data_dir()
    if data_dir is not None:
        models_dir = data_dir / "models"
        if models_dir.is_dir():
            return models_dir
    return None


def default_plugins_dirs() -> list[Path]:
    """Return existing external model plugin directories in load order."""
    candidates: list[Path] = [bundled_configs_dir() / "plugins"]
    models_dir = default_models_dir()
    if models_dir is not None:
        candidates.append(models_dir / "plugins")
    env_plugins = _resolve_existing_dir(os.environ.get("ARMOR_LABELER_PLUGINS_DIR", ""))
    if env_plugins is not None:
        candidates.append(env_plugins)

    seen: set[Path] = set()
    result: list[Path] = []
    for path in candidates:
        if path.is_dir():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                result.append(resolved)
    return result


def app_config_path() -> Path:
    """Writable per-user settings JSON path."""
    return Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "settings.json"


def app_log_path() -> Path:
    """Writable per-user rotating log file path."""
    return Path(user_log_dir(APP_NAME, APP_AUTHOR)) / "armor_labeler.log"
