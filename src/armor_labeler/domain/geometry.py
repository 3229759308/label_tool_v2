"""Pure 2D geometry operations for 4-corner quads and axis-aligned bounding boxes."""

from __future__ import annotations

from collections.abc import Sequence

from .validators import validate_finite_float, validate_four_points, validate_int, validate_xy

Points4 = tuple[tuple[float, float], ...]


def box_points(first: Sequence[float], second: Sequence[float]) -> Points4:
    """Build a positive-area axis-aligned box in LT, LB, RB, RT order."""
    x1, y1 = validate_xy(first)
    x2, y2 = validate_xy(second)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if left == right or top == bottom:
        raise ValueError("Bounding box width and height must be strictly positive")
    return ((left, top), (left, bottom), (right, bottom), (right, top))


def is_axis_aligned_box(points: Sequence[Sequence[float]], tol: float = 1e-4) -> bool:
    """Check whether 4 points form a positive-area axis-aligned box in LT, LB, RB, RT order."""
    pts = validate_four_points(points)
    try:
        canonical = box_points(pts[0], pts[2])
    except ValueError:
        return False
    return all(
        abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol
        for a, b in zip(pts, canonical, strict=True)
    )


def move_box_corner(
    points: Sequence[Sequence[float]],
    corner_index: int,
    new_position: Sequence[float],
) -> Points4:
    """Move one corner of an axis-aligned box while pinning the opposite corner."""
    idx = validate_int(corner_index, "corner_index", 0, 3)
    pts = validate_four_points(points)
    if not is_axis_aligned_box(pts):
        raise ValueError("Points do not represent a valid axis-aligned box in LT/LB/RB/RT order")
    opposite = pts[(idx + 2) % 4]
    return box_points(new_position, opposite)


def rotate_corners_start(points: Sequence[Sequence[float]], step: int = 1) -> Points4:
    """Cyclically rotate the 4-corner starting index without altering geometry."""
    pts = validate_four_points(points)
    shift = int(step) % 4
    return pts[shift:] + pts[:shift]


def reverse_corners_order(points: Sequence[Sequence[float]]) -> Points4:
    """Reverse corner winding order while keeping the starting point fixed (P0, P3, P2, P1)."""
    pts = validate_four_points(points)
    return (pts[0], pts[3], pts[2], pts[1])


def translate_points(
    points: Sequence[Sequence[float]],
    dx: float,
    dy: float,
) -> Points4:
    """Translate all 4 points by (dx, dy)."""
    pts = validate_four_points(points)
    vx = validate_finite_float(dx, "dx")
    vy = validate_finite_float(dy, "dy")
    return tuple((x + vx, y + vy) for x, y in pts)


def clamp_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Points4:
    """Clamp all 4 points into [0, width] x [0, height]."""
    pts = validate_four_points(points)
    w = float(validate_int(width, "width", 1))
    h = float(validate_int(height, "height", 1))
    return tuple((min(max(x, 0.0), w), min(max(y, 0.0), h)) for x, y in pts)


def corners_bounding_box(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Return tight (xmin, ymin, xmax, ymax) enclosing the 4 points."""
    pts = validate_four_points(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def has_out_of_bounds_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> bool:
    """Return True if any corner lies outside [0, width] x [0, height]."""
    pts = validate_four_points(points)
    return any(x < 0.0 or x > width or y < 0.0 or y > height for x, y in pts)


def point_in_polygon(
    px: float,
    py: float,
    polygon: Sequence[Sequence[float]],
) -> bool:
    """Ray-casting point-in-polygon test for hit-testing quads and boxes."""
    pts = validate_four_points(polygon)
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj != yi) else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside
