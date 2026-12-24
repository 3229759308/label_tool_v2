"""Dynamic ModelAdapterRegistry supporting built-in, drop-in directory, and entry-point plugins."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
from pathlib import Path

import numpy as np

from ....domain.ports import ModelAdapter
from ....domain.presets import PresetSpec
from .armor_v2_11col import ArmorV2ElevenColAdapter
from .shenzhen_0526 import Shenzhen0526Adapter
from .v8n_0726 import V8n0726Adapter

logger = logging.getLogger(__name__)
ENTRY_POINT_GROUP = "armor_labeler.model_plugins"


class ModelAdapterRegistry:
    """Registry allowing built-in and external model interpreter plugins to plug in seamlessly."""

    def __init__(self, *, load_builtin: bool = True) -> None:
        self._adapters: dict[str, ModelAdapter] = {}
        if load_builtin:
            for adapter in (
                ArmorV2ElevenColAdapter(),
                V8n0726Adapter(),
                Shenzhen0526Adapter(),
            ):
                self.register(adapter)

    def register(self, adapter: ModelAdapter) -> None:
        self._adapters[adapter.adapter_id] = adapter

    def load_directory(self, directory: Path) -> list[str]:
        """Discover and register external `*.py` model plugins from a directory."""
        if not directory.is_dir():
            return []
        loaded: list[str] = []
        for py_file in sorted(directory.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            loaded.extend(self.load_file(py_file))
        return loaded

    def load_file(self, py_file: Path) -> list[str]:
        """Load one external Python plugin module defining `register_plugins(registry)` or `ADAPTERS`."""
        module_name = f"armor_labeler_plugin_{py_file.stem}_{abs(hash(py_file.resolve()))}"
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load plugin module from {py_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        before = set(self._adapters.keys())
        register_fn = getattr(module, "register_plugins", None)
        if callable(register_fn):
            register_fn(self)
        else:
            exported = getattr(module, "ADAPTERS", None)
            if exported is None and hasattr(module, "ADAPTER"):
                exported = [module.ADAPTER]
            if exported is not None:
                for item in exported:
                    adapter = item() if isinstance(item, type) else item
                    self.register(adapter)
        return sorted(set(self._adapters.keys()) - before)

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Load pip-installed model plugins declared under `armor_labeler.model_plugins`."""
        before = set(self._adapters.keys())
        for ep in importlib.metadata.entry_points(group=group):
            try:
                obj = ep.load()
                if callable(obj) and not hasattr(obj, "adapter_id"):
                    result = obj()
                    if hasattr(result, "adapter_id"):
                        self.register(result)
                    else:
                        obj(self)
                elif hasattr(obj, "adapter_id"):
                    self.register(obj)
            except Exception:
                logger.warning(
                    "Failed to load model plugin entry point '%s'", ep.name, exc_info=True
                )
        return sorted(set(self._adapters.keys()) - before)

    def get(self, adapter_id: str) -> ModelAdapter:
        if adapter_id not in self._adapters:
            raise KeyError(
                f"Unknown model adapter '{adapter_id}'. Available: {sorted(self._adapters)}"
            )
        return self._adapters[adapter_id]

    def all(self) -> tuple[ModelAdapter, ...]:
        return tuple(self._adapters.values())

    def provided_presets(self) -> tuple[PresetSpec, ...]:
        presets: list[PresetSpec] = []
        for adapter in self._adapters.values():
            presets.extend(getattr(adapter, "provided_presets", ()))
        return tuple(presets)

    def resolve(
        self,
        adapter_id: str,
        raw_output: np.ndarray,
        metadata: dict[str, str] | None = None,
    ) -> ModelAdapter:
        """Resolve an explicit adapter_id or auto-detect by querying registered plugins."""
        if adapter_id and adapter_id != "auto":
            return self.get(adapter_id)
        meta = metadata or {}
        for adapter in self._adapters.values():
            if adapter.can_decode(raw_output, meta):
                return adapter
        raise ValueError(
            f"Unable to auto-detect model adapter for output shape {raw_output.shape}; "
            "please select a plugin explicitly or install a matching model plugin."
        )

    def available_ids(self) -> tuple[str, ...]:
        return ("auto", *self._adapters.keys())
