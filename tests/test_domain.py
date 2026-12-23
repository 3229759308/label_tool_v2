"""Pure domain unit tests for geometry, extensible presets, and validation."""

from __future__ import annotations

import pytest

from armor_labeler.domain import (
    Annotation,
    PresetRegistry,
    PresetSpec,
    ShapeType,
    box_points,
    has_out_of_bounds_points,
    is_axis_aligned_box,
    move_box_corner,
    point_in_polygon,
    reverse_corners_order,
    rotate_corners_start,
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
