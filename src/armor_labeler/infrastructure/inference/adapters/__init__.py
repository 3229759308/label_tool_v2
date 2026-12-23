"""Model protocol adapters decoupling model output layouts from UI and backends."""

from .armor_v2_11col import ArmorV2ElevenColAdapter
from .registry import ModelAdapterRegistry
from .shenzhen_0526 import Shenzhen0526Adapter
from .v8n_0726 import V8n0726Adapter

__all__ = [
    "ArmorV2ElevenColAdapter",
    "ModelAdapterRegistry",
    "Shenzhen0526Adapter",
    "V8n0726Adapter",
]
