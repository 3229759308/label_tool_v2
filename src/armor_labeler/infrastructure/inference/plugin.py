"""Full-tier InferencePlugin orchestrating SessionCache, backends, and dynamic model plugins."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ...application.settings_service import InferenceSettings
from ...domain.models import Annotation
from ...domain.ports import InferenceBackend
from ...domain.presets import PresetSpec
from ..platform.paths import default_plugins_dirs
from .adapters import ModelAdapterRegistry
from .backends import OnnxRuntimeBackend, OpenVINOBackend
from .session_cache import SessionCache


class InferencePlugin:
    """High-level Full-tier plugin injected into AutoLabelService at Composition Root."""

    def __init__(self, plugin_dirs: Iterable[Path] | None = None) -> None:
        self.cache = SessionCache()
        self.adapters = ModelAdapterRegistry()
        for pdir in default_plugins_dirs() if plugin_dirs is None else plugin_dirs:
            self.adapters.load_directory(pdir)
        self.adapters.load_entry_points()

    def _create_backend(self, model_path: Path, settings: InferenceSettings) -> InferenceBackend:
        suffix = model_path.suffix.lower()
        choice = settings.backend.lower()
        has_ov = importlib.util.find_spec("openvino") is not None
        has_ort = importlib.util.find_spec("onnxruntime") is not None

        if suffix == ".xml":
            if not has_ov:
                raise RuntimeError("OpenVINO is required to load .xml IR models")
            return OpenVINOBackend(model_path, cpu_threads=settings.cpu_threads)

        if suffix == ".onnx":
            if choice == "openvino":
                return OpenVINOBackend(model_path, cpu_threads=settings.cpu_threads)
            if choice == "onnxruntime":
                return OnnxRuntimeBackend(
                    model_path,
                    providers=settings.providers,
                    cpu_threads=settings.cpu_threads,
                    thread_spinning=settings.thread_spinning,
                )
            # Auto: prefer ORT when GPU provider is available, else OpenVINO CPU for speed
            if has_ort:
                import onnxruntime as ort

                avail = set(ort.get_available_providers())
                wants_gpu = any(
                    p in avail and p in ("CUDAExecutionProvider", "DmlExecutionProvider")
                    for p in settings.providers
                )
                if wants_gpu or not has_ov:
                    return OnnxRuntimeBackend(
                        model_path,
                        providers=settings.providers,
                        cpu_threads=settings.cpu_threads,
                        thread_spinning=settings.thread_spinning,
                    )
            if has_ov:
                return OpenVINOBackend(model_path, cpu_threads=settings.cpu_threads)
            raise RuntimeError("Neither openvino nor onnxruntime is installed")

        raise ValueError(f"Unsupported model extension '{suffix}'; expected .onnx or .xml")

    def predict(
        self,
        image_bgr: np.ndarray,
        settings: InferenceSettings,
        preset: PresetSpec,
    ) -> tuple[list[Annotation], str]:
        if not settings.model_path.strip():
            raise ValueError("No model path configured for auto-labeling")
        model_path = Path(settings.model_path).expanduser().resolve(strict=True)
        config_key = (
            settings.backend,
            tuple(settings.providers),
            int(settings.cpu_threads),
            bool(settings.thread_spinning),
        )
        backend = self.cache.get_or_create(
            model_path,
            config_key,
            lambda: self._create_backend(model_path, settings),
        )

        in_h, in_w = int(backend.input_shape[2]), int(backend.input_shape[3])
        cfg_dict = asdict(settings)

        # Explicit plugin selected -> preprocess and decode directly
        if settings.adapter != "auto":
            adapter = self.adapters.get(settings.adapter)
            blob, meta = adapter.preprocess(image_bgr, (in_h, in_w), cfg_dict)
            meta["model_metadata"] = backend.metadata
            raw_out = backend.run(blob)
            anns = adapter.decode(raw_out, meta, cfg_dict, preset)
            return anns, backend.active_provider

        # Auto-detect plugin: check metadata hint first, else run a single probe pass
        out_fields = backend.metadata.get("output_fields", "")
        if "xLT,yLT" in out_fields and "armor_v2_11col" in self.adapters.available_ids():
            adapter = self.adapters.get("armor_v2_11col")
            blob, meta = adapter.preprocess(image_bgr, (in_h, in_w), cfg_dict)
            meta["model_metadata"] = backend.metadata
            raw_out = backend.run(blob)
            return adapter.decode(raw_out, meta, cfg_dict, preset), backend.active_provider

        probe_adapter = self.adapters.all()[0]
        probe_blob, probe_meta = probe_adapter.preprocess(image_bgr, (in_h, in_w), cfg_dict)
        probe_meta["model_metadata"] = backend.metadata
        raw_out = backend.run(probe_blob)
        resolved = self.adapters.resolve("auto", raw_out, backend.metadata)
        if resolved.adapter_id == probe_adapter.adapter_id:
            anns = resolved.decode(raw_out, probe_meta, cfg_dict, preset)
        else:
            blob, meta = resolved.preprocess(image_bgr, (in_h, in_w), cfg_dict)
            meta["model_metadata"] = backend.metadata
            raw_out = backend.run(blob)
            anns = resolved.decode(raw_out, meta, cfg_dict, preset)
        return anns, backend.active_provider

    def clear_cache(self) -> None:
        self.cache.clear()
