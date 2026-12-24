"""Pure-NumPy non-destructive offline exposure (EV gain) with optional highlight roll-off."""

from __future__ import annotations

import numpy as np

from .validators import validate_finite_float

EXPOSURE_EV_MIN: float = 0.0
EXPOSURE_EV_MAX: float = 6.0
EXPOSURE_EV_STEP: float = 0.5
HIGHLIGHT_KNEE: float = 0.55


def validate_exposure_ev(value: object, name: str = "offline_exposure_ev") -> float:
    """Validate an offline exposure compensation value in [0.0, 6.0] EV."""
    num = validate_finite_float(value, name)
    if not (EXPOSURE_EV_MIN <= num <= EXPOSURE_EV_MAX):
        raise ValueError(f"{name} must lie in [{EXPOSURE_EV_MIN}, {EXPOSURE_EV_MAX}], got {num}")
    return num


def clamp_exposure_ev(ev: float) -> float:
    """Clamp a finite exposure value cleanly into [EXPOSURE_EV_MIN, EXPOSURE_EV_MAX]."""
    num = validate_finite_float(ev, "offline_exposure_ev")
    return min(max(num, EXPOSURE_EV_MIN), EXPOSURE_EV_MAX)


def exposure_gain(ev: float) -> float:
    """Convert exposure compensation in stops (EV) to linear gain 2**EV."""
    validated = validate_exposure_ev(ev)
    return float(2.0**validated)


def build_exposure_lut(ev: float, *, highlight_protect: bool = False) -> np.ndarray:
    """Build a 256-entry uint8 LUT for linear exposure boost or highlight-protected roll-off.

    When ``highlight_protect`` is True, shadows below ``HIGHLIGHT_KNEE`` keep the full linear
    ``2**EV`` gain (lifting dark armor plates/numbers), while bright pixels above the knee follow
    a smooth endpoint-normalized shoulder so lightbars stay distinct instead of clipping solid
    white.
    """
    validated = validate_exposure_ev(ev)
    if validated == 0.0:
        return np.arange(256, dtype=np.uint8)

    gain = exposure_gain(validated)
    if not highlight_protect:
        levels = np.arange(256, dtype=np.float32) * np.float32(gain)
        return np.clip(np.rint(levels), 0.0, 255.0).astype(np.uint8)

    u = np.arange(256, dtype=np.float64) / 255.0
    scaled = u * gain
    knee = HIGHLIGHT_KNEE
    headroom = 1.0 - knee
    max_excess = max(gain - knee, 1e-9)
    max_shoulder = max_excess / (max_excess + headroom)

    out = np.empty_like(scaled)
    linear_mask = scaled <= knee
    out[linear_mask] = scaled[linear_mask]
    excess = scaled[~linear_mask] - knee
    shoulder = (excess / (excess + headroom)) / max_shoulder
    out[~linear_mask] = knee + headroom * shoulder
    return np.clip(np.rint(out * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_offline_exposure(
    image_bgr: np.ndarray,
    ev: float,
    *,
    highlight_protect: bool = False,
) -> np.ndarray:
    """Apply non-destructive display exposure boost to an 8-bit image without mutating the source."""
    validated = validate_exposure_ev(ev)
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got {image_bgr.dtype}")
    if validated == 0.0:
        return image_bgr
    lut = build_exposure_lut(validated, highlight_protect=highlight_protect)
    return lut[image_bgr]
