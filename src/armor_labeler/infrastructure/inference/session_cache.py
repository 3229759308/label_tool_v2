"""Thread-safe inference backend session cache (invalidates automatically when file/config changes)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any

from ...domain.ports import InferenceBackend


class SessionCache:
    """Caches one active InferenceBackend keyed by model file stat + runtime configuration."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._key: tuple[Any, ...] | None = None
        self._backend: InferenceBackend | None = None

    @staticmethod
    def _file_stamp(path: Path) -> tuple[str, int, int]:
        resolved = path.expanduser().resolve(strict=True)
        st = resolved.stat()
        return (str(resolved), int(st.st_mtime_ns), int(st.st_size))

    def get_or_create(
        self,
        model_path: Path,
        config_key: tuple[Any, ...],
        factory: Callable[[], InferenceBackend],
    ) -> InferenceBackend:
        key = (self._file_stamp(model_path), config_key)
        with self._lock:
            if self._key == key and self._backend is not None:
                return self._backend
            backend = factory()
            self._key = key
            self._backend = backend
            return backend

    def clear(self) -> None:
        with self._lock:
            self._key = None
            self._backend = None
