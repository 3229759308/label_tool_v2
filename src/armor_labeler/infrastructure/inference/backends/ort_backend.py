"""ONNX Runtime backend supporting CUDA, Windows DirectML, and thread-throttled CPU fallback."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

_CUDA = "CUDAExecutionProvider"
_DML = "DmlExecutionProvider"
_CPU = "CPUExecutionProvider"


class OnnxRuntimeBackend:
    """Thread-throttled ONNX Runtime session with explicit GPU -> CPU fallback diagnostics."""

    def __init__(
        self,
        model_path: Path,
        providers: Sequence[str] = (_CUDA, _DML, _CPU),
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

        requested_raw = list(dict.fromkeys(providers))
        available = set(ort.get_available_providers())
        cpu_allowed = _CPU in requested_raw
        gpu_requested = [p for p in requested_raw if p != _CPU]
        warnings: list[str] = []

        usable = [p for p in requested_raw if p in available]
        if not usable:
            raise RuntimeError(
                f"请求的 ONNX Runtime provider {requested_raw} 均不可用；当前可用：{sorted(available)}"
            )
        if gpu_requested and not any(p in available for p in gpu_requested):
            if not cpu_allowed:
                raise RuntimeError(
                    f"未检测到可用 GPU provider ({gpu_requested}) 且未启用 CPU 兜底；可用：{sorted(available)}"
                )
            warnings.append("GPU provider 不可用，已回退到 CPU")

        if _CUDA in usable:
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload()
                except Exception as exc:
                    warnings.append(f"CUDA 依赖预加载警告：{exc}")

        try:
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=usable
            )
        except Exception as exc:
            if not cpu_allowed or usable == [_CPU]:
                raise RuntimeError(f"ONNX Runtime 会话创建失败：{exc}") from exc
            warnings.append(f"GPU 初始化失败 ({exc.__class__.__name__})，已回退到 CPU")
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=[_CPU],
            )

        # Prevent silent mid-run CPU fallback after initialization succeeded
        disable_fallback = getattr(self._session, "disable_fallback", None)
        if callable(disable_fallback):
            disable_fallback()

        active_providers = list(self._session.get_providers())
        if gpu_requested and all(p == _CPU for p in active_providers) and not cpu_allowed:
            raise RuntimeError(f"GPU 未成功启用，且未配置 CPU 兜底；实际后端：{active_providers}")

        label_map = {_CUDA: "CUDA", _DML: "DirectML", _CPU: "CPU"}
        names = [label_map.get(p, p.removesuffix("ExecutionProvider")) for p in active_providers]
        gpu_active = any(p != _CPU for p in active_providers)
        if gpu_requested and not gpu_active and not warnings:
            warnings.append("GPU 初始化未生效，已回退到 CPU（请检查显卡驱动或 Docker GPU 透传）")
        summary = f"GPU · {' / '.join(names)}" if gpu_active else "CPU"
        if warnings:
            summary += " · " + "；".join(warnings)
        self._provider = f"ORT {summary}"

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
