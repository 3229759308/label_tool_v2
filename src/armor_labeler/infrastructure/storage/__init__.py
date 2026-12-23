"""Atomic persistence and native JSON annotation repository."""

from .atomic_io import atomic_write_text
from .json_repository import JsonAnnotationRepository

__all__ = ["JsonAnnotationRepository", "atomic_write_text"]
