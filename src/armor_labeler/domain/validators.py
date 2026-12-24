"""Strict domain value validators (pure Python + NumPy, zero external dependencies)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def validate_int(
    value: Any,
    name: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    """Validate that value is an integer (not bool) within [minimum, maximum]."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result < minimum or (maximum is not None and result > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name}={result} out of allowed range {bound}")
    return result


def validate_finite_float(value: Any, name: str) -> float:
    """Validate that value converts cleanly to a finite float."""
    if isinstance(value, bool | str | bytes):
        raise ValueError(f"{name} must be a finite numeric value")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric value") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {num}")
    return num


def validate_probability(value: Any, name: str) -> float:
    """Validate a probability/threshold scalar in [0, 1]."""
    num = validate_finite_float(value, name)
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {num}")
    return num


def validate_xy(point: Any) -> tuple[float, float]:
    """Validate a 2D (x, y) coordinate pair."""
    if not isinstance(point, list | tuple | np.ndarray) or len(point) != 2:
        raise ValueError("Each point must contain exactly two coordinates (x, y)")
    return validate_finite_float(point[0], "x"), validate_finite_float(point[1], "y")


def validate_ordered_points(
    points: Any,
    expected_count: int | None = None,
) -> tuple[tuple[float, float], ...]:
    """Validate an ordered sequence of K >= 1 finite (x, y) points."""
    if not isinstance(points, list | tuple | np.ndarray) or len(points) < 1:
        raise ValueError("Annotation must contain at least 1 ordered (x, y) point")
    if expected_count is not None and len(points) != expected_count:
        raise ValueError(
            f"Annotation must contain exactly {expected_count} ordered (x, y) points, "
            f"got {len(points)}"
        )
    return tuple(validate_xy(p) for p in points)


def validate_four_points(points: Any) -> tuple[tuple[float, float], ...]:
    """Validate an ordered sequence of 4 finite (x, y) points."""
    return validate_ordered_points(points, expected_count=4)
