"""Runtime capability detection separating Lite (manual-only) and Full (inference-enabled) tiers."""

from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AppCapabilities:
    """Detected runtime features without polluting business code with build-flag conditionals."""

    tier: str  # "lite" | "full"
    inference_available: bool
    has_openvino: bool
    has_onnxruntime: bool
    available_backends: tuple[str, ...]


def detect_capabilities() -> AppCapabilities:
    """Probe whether optional Full-tier inference plugins are installed and enabled."""
    if os.environ.get("ARMOR_LABELER_FORCE_LITE", "").strip().lower() in ("1", "true", "yes"):
        return AppCapabilities(
            tier="lite",
            inference_available=False,
            has_openvino=False,
            has_onnxruntime=False,
            available_backends=(),
        )

    plugin_ok = False
    try:
        importlib.import_module("armor_labeler.infrastructure.inference.plugin")
        plugin_ok = True
    except ImportError:
        plugin_ok = False

    if not plugin_ok:
        return AppCapabilities(
            tier="lite",
            inference_available=False,
            has_openvino=False,
            has_onnxruntime=False,
            available_backends=(),
        )

    has_ov = importlib.util.find_spec("openvino") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    backends: list[str] = []
    if has_ov:
        backends.append("openvino")
    if has_ort:
        backends.append("onnxruntime")

    inference_ok = bool(backends)
    return AppCapabilities(
        tier="full" if inference_ok else "lite",
        inference_available=inference_ok,
        has_openvino=has_ov,
        has_onnxruntime=has_ort,
        available_backends=tuple(backends),
    )
