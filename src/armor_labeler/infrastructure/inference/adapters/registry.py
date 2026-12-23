"""ModelAdapterRegistry with automatic detection from model output shapes."""

from __future__ import annotations

import numpy as np

from ....domain.ports import ModelAdapter
from .armor_v2_11col import ArmorV2ElevenColAdapter
from .shenzhen_0526 import Shenzhen0526Adapter
from .v8n_0726 import V8n0726Adapter


class ModelAdapterRegistry:
    """Registry allowing new model output protocols to plug in without editing UI/services."""

    def __init__(self) -> None:
        self._adapters: dict[str, ModelAdapter] = {}
        for adapter in (
            ArmorV2ElevenColAdapter(),
            V8n0726Adapter(),
            Shenzhen0526Adapter(),
        ):
            self.register(adapter)

    def register(self, adapter: ModelAdapter) -> None:
        self._adapters[adapter.adapter_id] = adapter

    def get(self, adapter_id: str) -> ModelAdapter:
        if adapter_id not in self._adapters:
            raise KeyError(
                f"Unknown model adapter '{adapter_id}'. Available: {sorted(self._adapters)}"
            )
        return self._adapters[adapter_id]

    def resolve(self, adapter_id: str, raw_output: np.ndarray) -> ModelAdapter:
        """Resolve an explicit adapter_id or auto-detect from model output shape."""
        if adapter_id and adapter_id != "auto":
            return self.get(adapter_id)
        if raw_output.ndim == 3 and raw_output.shape[0] == 1:
            if raw_output.shape[2] == 11:
                return self.get("armor_v2_11col")
            if raw_output.shape[2] == 22:
                return self.get("shenzhen_0526")
            if raw_output.shape[1] == 21 or raw_output.shape[2] == 21:
                return self.get("v8n_0726")
        raise ValueError(
            f"Unable to auto-detect model adapter for output shape {raw_output.shape}; "
            "please select an adapter explicitly in settings."
        )

    def available_ids(self) -> tuple[str, ...]:
        return ("auto", *sorted(self._adapters.keys()))
