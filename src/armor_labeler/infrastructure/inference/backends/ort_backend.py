"""ONNX Runtime backend supporting CUDA, Windows DirectML, and thread-throttled CPU fallback."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class OnnxRuntimeBackend:
    """Thread-throttled ONNX Runtime session with safe GPU -> CPU fallback."""

    def __init__(
        self,
        model_path: Path,
        providers: Sequence[str] = (
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ),
        cpu_threads: int = 2,
        thread_spinning: bool = False,
    ):
        import onnxruntime as ort

        self.model_path = model_path.expanduser().resolve(strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(cpu_threads))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        spin_val = "1" if thread_spinning else "0"
        options.add_session_config_entry("session.intra_op.allow_spinning", spin_val)
        options.add_session_config_entry("session.inter_op.allow_spinning", spin_val)

        available = set(ort.get_available_providers())
        requested = [p for p in providers if p in available]
        if not requested:
            if "CPUExecutionProvider" in providers and "CPUExecutionProvider" in available:
                requested = ["CPUExecutionProvider"]
            else:
                raise RuntimeError(
                    f"None of the requested ONNX Runtime providers {list(providers)} are available "
                    f"(available: {sorted(available)})"
                )

        if "CUDAExecutionProvider" in requested:
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload()
                except Exception:
                    logger.debug("Optional onnxruntime.preload_dlls() failed", exc_info=True)

        fallback_note = ""
        try:
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=requested
            )
        except Exception as exc:
            if "CPUExecutionProvider" not in providers:
                raise
            fallback_note = f" (fallback from {requested[0]}: {exc.__class__.__name__})"
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        self._input_shape = tuple(
            int(d) if isinstance(d, int) and d > 0 else fallback
            for d, fallback in zip(inp.shape, (1, 3, 640, 640), strict=False)
        )
        self._input_dtype = (
            np.dtype(np.float16) if inp.type == "tensor(float16)" else np.dtype(np.float32)
        )
        active = self._session.get_providers()[0]
        self._provider = f"ORT {active}{fallback_note}"
        self._metadata = dict(self._session.get_modelmeta().custom_metadata_map or {})

    @property
    def active_provider(self) -> str:
        return self._provider

    @property
    def input_shape(self) -> tuple[int, ...]:
        return self._input_shape

    @property
    def input_dtype(self) -> np.dtype:
        return self._input_dtype

    @property
    def metadata(self) -> dict[str, str]:
        return self._metadata

    def run(self, blob: np.ndarray) -> np.ndarray:
        inp = blob.astype(self._input_dtype, copy=False)
        out = self._session.run([self._output_name], {self._input_name: inp})[0]
        return np.asarray(out, dtype=np.float32)
