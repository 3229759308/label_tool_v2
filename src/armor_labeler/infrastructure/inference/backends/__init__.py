"""Execution backends for Full-tier local inference."""

from .openvino_backend import OpenVINOBackend
from .ort_backend import OnnxRuntimeBackend

__all__ = ["OnnxRuntimeBackend", "OpenVINOBackend"]
