"""Pure domain unit tests for geometry, extensible presets, and validation."""

from __future__ import annotations

import numpy as np
import pytest

from armor_labeler.domain import (
    EXPOSURE_EV_MAX,
    EXPOSURE_EV_MIN,
    Annotation,
    PresetRegistry,
    PresetSpec,
    ShapeType,
    apply_offline_exposure,
    auto_order_corners,
    box_points,
    build_exposure_lut,
    clamp_exposure_ev,
    exposure_gain,
    has_out_of_bounds_points,
    is_axis_aligned_box,
    is_canonical_corner_order,
    is_quad_self_intersecting,
    move_box_corner,
    point_in_polygon,
    reverse_corners_order,
    rotate_corners_start,
    validate_exposure_ev,
    validate_quad_geometry,
)
from armor_labeler.infrastructure.platform.paths import bundled_configs_dir


def test_box_geometry_and_corner_drag_preserves_rectangle():
    pts = box_points((120.0, 90.0), (20.0, 10.0))
    assert pts == ((20.0, 10.0), (20.0, 90.0), (120.0, 90.0), (120.0, 10.0))
    assert is_axis_aligned_box(pts)

    # Move LT (index 0) across opposite RB (120, 90) -> still yields canonical LT/LB/RB/RT box
    moved = move_box_corner(pts, 0, (160.0, 140.0))
    assert moved == ((120.0, 90.0), (120.0, 140.0), (160.0, 140.0), (160.0, 90.0))
    assert is_axis_aligned_box(moved)


def test_corner_order_rotation_and_reversal():
    pts = ((10.0, 10.0), (10.0, 50.0), (60.0, 50.0), (60.0, 10.0))
    assert rotate_corners_start(pts, 1) == ((10.0, 50.0), (60.0, 50.0), (60.0, 10.0), (10.0, 10.0))
    assert reverse_corners_order(pts) == ((10.0, 10.0), (60.0, 10.0), (60.0, 50.0), (10.0, 50.0))
    assert point_in_polygon(35.0, 30.0, pts)
    assert not point_in_polygon(5.0, 30.0, pts)
    assert has_out_of_bounds_points(
        ((-2.0, 10.0), (10.0, 50.0), (60.0, 50.0), (60.0, 10.0)), 100, 100
    )


def test_extensible_preset_has_no_legacy_class_or_color_ceiling():
    registry = PresetRegistry()
    registry.load_directory(bundled_configs_dir() / "presets")
    assert "armor_v2" in registry
    assert "bbox_two_color" in registry
    assert "bbox_single" in registry

    # Register custom preset exceeding legacy 4-color / 9-class limits
    custom = PresetSpec(
        preset_id="custom_12cls_5col",
        name="Custom Task",
        shape_type=ShapeType.CORNERS,
        color_names=("c0", "c1", "c2", "c3", "c4"),
        class_names=tuple(f"k{i}" for i in range(12)),
    )
    registry.register(custom)

    ann = Annotation(
        preset_id="custom_12cls_5col",
        color_id=4,
        class_id=11,
        points=((1.0, 2.0), (1.0, 20.0), (30.0, 20.0), (30.0, 2.0)),
    )
    ann.validate_against(custom)

    bad_bbox = Annotation(
        preset_id="bbox_single",
        color_id=0,
        class_id=0,
        points=((10.0, 10.0), (15.0, 50.0), (60.0, 50.0), (60.0, 10.0)),  # non-rectangular
    )
    with pytest.raises(ValueError, match="axis-aligned"):
        bad_bbox.validate_against(registry.get("bbox_single"))


def test_offline_exposure_gain_non_destructive_and_bounds():
    assert EXPOSURE_EV_MIN == 0.0
    assert EXPOSURE_EV_MAX == 6.0
    assert exposure_gain(0.0) == 1.0
    assert exposure_gain(3.0) == 8.0
    assert exposure_gain(6.0) == 64.0
    assert clamp_exposure_ev(-1.5) == 0.0
    assert clamp_exposure_ev(9.5) == 6.0

    src = np.array([[[0, 3, 10], [40, 128, 255]]], dtype=np.uint8)
    src_copy = src.copy()

    # 0.0 EV returns exact identity without mutation
    identity = apply_offline_exposure(src, 0.0)
    assert np.array_equal(identity, src)

    # +3.0 EV (8x) lifts dark pixels and clips saturated highlights cleanly
    boosted_3 = apply_offline_exposure(src, 3.0)
    expected_3 = np.array([[[0, 24, 80], [255, 255, 255]]], dtype=np.uint8)
    assert np.array_equal(boosted_3, expected_3)
    assert np.array_equal(src, src_copy)

    # +6.0 EV (64x) lifts extreme dark values (3 -> 192, 10 -> 255)
    boosted_6 = apply_offline_exposure(src, 6.0)
    expected_6 = np.array([[[0, 192, 255], [255, 255, 255]]], dtype=np.uint8)
    assert np.array_equal(boosted_6, expected_6)

    for bad in (-0.1, 6.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="offline_exposure_ev"):
            validate_exposure_ev(bad)
    with pytest.raises(ValueError, match="uint8"):
        apply_offline_exposure(src.astype(np.float32), 1.0)


def test_offline_exposure_highlight_protection_preserves_lightbars_while_lifting_shadows():
    lut = build_exposure_lut(3.0, highlight_protect=True)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8
    assert int(lut[0]) == 0
    assert int(lut[255]) == 255
    # Strictly non-decreasing across the full tone curve
    assert np.all(np.diff(lut.astype(np.int32)) >= 0)
    # Dark shadow pixel below knee retains full 8x linear boost
    assert int(lut[10]) == 80
    # Bright lightbar halo & core remain separated instead of clipping flat to 255
    assert int(lut[60]) < int(lut[128]) < int(lut[255]) == 255

    src = np.array([[[10, 60, 128], [0, 180, 255]]], dtype=np.uint8)
    src_copy = src.copy()
    protected = apply_offline_exposure(src, 3.0, highlight_protect=True)
    assert int(protected[0, 0, 0]) == 80
    assert int(protected[0, 0, 1]) < 255
    assert int(protected[0, 1, 2]) == 255
    assert np.array_equal(src, src_copy)


def test_quad_self_intersection_order_validation_and_auto_reorder():
    canonical = ((20.0, 10.0), (20.0, 90.0), (120.0, 90.0), (120.0, 10.0))
    assert not is_quad_self_intersecting(canonical)
    assert is_canonical_corner_order(canonical)
    assert validate_quad_geometry(canonical) == ()

    # Tilted armor (~35 deg) remains canonical without false warning
    tilted = ((86.0, 81.0), (75.0, 97.0), (114.0, 119.0), (125.0, 103.0))
    assert is_canonical_corner_order(tilted)
    assert auto_order_corners(tilted) == tilted

    # Self-intersecting bowtie (LT -> RB -> LB -> RT)
    bowtie = (canonical[0], canonical[2], canonical[1], canonical[3])
    assert is_quad_self_intersecting(bowtie)
    assert "self_intersecting" in validate_quad_geometry(bowtie)
    assert auto_order_corners(bowtie) == canonical

    # Clockwise-reversed quad (LT -> RT -> RB -> LB) and start-rotated quad (LB -> RB -> RT -> LT)
    clockwise = reverse_corners_order(canonical)
    shifted = rotate_corners_start(canonical, 1)
    assert validate_quad_geometry(clockwise) == ("wrong_order",)
    assert validate_quad_geometry(shifted) == ("wrong_order",)
    assert auto_order_corners(clockwise) == canonical
    assert auto_order_corners(shifted) == canonical

    # Collapsed vertices flagged as degenerate
    collapsed = ((10.0, 10.0), (10.0, 10.0), (50.0, 50.0), (50.0, 10.0))
    assert "degenerate" in validate_quad_geometry(collapsed)
