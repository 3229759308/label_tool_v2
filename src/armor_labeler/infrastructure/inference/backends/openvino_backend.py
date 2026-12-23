"""OpenVINO 2025.2 CPU inference backend supporting both .xml IR and .onnx models."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OpenVINOBackend:
    """Fast CPU inference backend ideal for integrated-GPU laptops and Intel/AMD desktops."""

    def __init__(
        self,
        model_path: Path,
        device: str = "CPU",
        performance_hint: str = "LATENCY",
        cpu_threads: int = 0,
    ):
        import openvino as ov

        self.model_path = model_path.expanduser().resolve(strict=True)
        core = ov.Core()
        ov_model = core.read_model(str(self.model_path))
        config: dict[str, object] = {"PERFORMANCE_HINT": performance_hint}
        if cpu_threads > 0 and device == "CPU":
            config["INFERENCE_NUM_THREADS"] = int(cpu_threads)

        self._compiled = core.compile_model(ov_model, device, config)
        self._request = self._compiled.create_infer_request()
        self._input_port = self._compiled.input(0)
        self._output_port = self._compiled.output(0)

        pshape = self._input_port.get_partial_shape()
        self._input_shape = tuple(
            int(d.get_length()) if d.is_static else fallback
            for d, fallback in zip(pshape, (1, 3, 640, 640), strict=False)
        )
        self._input_dtype = (
            np.dtype(np.float16)
            if self._input_port.get_element_type() == ov.Type.f16
            else np.dtype(np.float32)
        )
        self._provider = f"OpenVINO {device}"
        self._metadata = self._read_onnx_metadata_if_available()

    def _read_onnx_metadata_if_available(self) -> dict[str, str]:
        if self.model_path.suffix.lower() != ".onnx":
            return {}
        try:
            import onnx

            model = onnx.load(str(self.model_path), load_external_data=False)
            return {p.key: p.value for p in model.metadata_props}
        except Exception:
            return {}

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
        out = self._request.infer([inp])[self._output_port]
        return np.asarray(out, dtype=np.float32)
