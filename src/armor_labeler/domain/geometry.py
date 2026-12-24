"""Pure 2D geometry operations for 4-corner quads and axis-aligned bounding boxes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import permutations

from .validators import validate_finite_float, validate_four_points, validate_int, validate_xy

Points4 = tuple[tuple[float, float], ...]
_GEOM_EPS = 1e-6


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


def bbox_iou(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Compute IoU between the tight axis-aligned bounding boxes of two 4-point shapes."""
    ax1, ay1, ax2, ay2 = corners_bounding_box(points_a)
    bx1, by1, bx2, by2 = corners_bounding_box(points_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def mean_corner_distance(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Return average Euclidean distance between corresponding corners of two 4-point shapes."""
    pts_a = validate_four_points(points_a)
    pts_b = validate_four_points(points_b)
    return 0.25 * sum(
        math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa, pb in zip(pts_a, pts_b, strict=True)
    )


def annotations_overlap(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
    *,
    iou_threshold: float = 0.50,
    corner_dist_ratio: float = 0.25,
) -> bool:
    """Return True if two 4-point shapes substantially overlap (by bbox IoU or relative corner distance)."""
    if bbox_iou(points_a, points_b) >= iou_threshold:
        return True
    ax1, ay1, ax2, ay2 = corners_bounding_box(points_a)
    bx1, by1, bx2, by2 = corners_bounding_box(points_b)
    diag = max(math.hypot(ax2 - ax1, ay2 - ay1), math.hypot(bx2 - bx1, by2 - by1))
    if diag <= _GEOM_EPS:
        return False
    return mean_corner_distance(points_a, points_b) <= corner_dist_ratio * diag


def has_out_of_bounds_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> bool:
    """Return True if any corner lies outside [0, width] x [0, height]."""
    pts = validate_four_points(points)
    return any(x < 0.0 or x > width or y < 0.0 or y > height for x, y in pts)


def quad_signed_area(points: Sequence[Sequence[float]]) -> float:
    """Return signed polygon area via shoelace formula (negative for image-space LT->LB->RB->RT)."""
    pts = validate_four_points(points)
    total = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _cross2d(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (
        min(a[0], b[0]) - _GEOM_EPS <= p[0] <= max(a[0], b[0]) + _GEOM_EPS
        and min(a[1], b[1]) - _GEOM_EPS <= p[1] <= max(a[1], b[1]) + _GEOM_EPS
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    o1 = _cross2d(a, b, c)
    o2 = _cross2d(a, b, d)
    o3 = _cross2d(c, d, a)
    o4 = _cross2d(c, d, b)

    if ((o1 > _GEOM_EPS and o2 < -_GEOM_EPS) or (o1 < -_GEOM_EPS and o2 > _GEOM_EPS)) and (
        (o3 > _GEOM_EPS and o4 < -_GEOM_EPS) or (o3 < -_GEOM_EPS and o4 > _GEOM_EPS)
    ):
        return True
    if abs(o1) <= _GEOM_EPS and _on_segment(c, a, b):
        return True
    if abs(o2) <= _GEOM_EPS and _on_segment(d, a, b):
        return True
    if abs(o3) <= _GEOM_EPS and _on_segment(a, c, d):
        return True
    return abs(o4) <= _GEOM_EPS and _on_segment(b, c, d)


def is_quad_self_intersecting(points: Sequence[Sequence[float]]) -> bool:
    """Return True if opposite edges of the 4-corner quad cross or touch."""
    pts = validate_four_points(points)
    return _segments_intersect(pts[0], pts[1], pts[2], pts[3]) or _segments_intersect(
        pts[1], pts[2], pts[3], pts[0]
    )


def validate_quad_geometry(
    points: Sequence[Sequence[float]], min_area: float = 1.0
) -> tuple[str, ...]:
    """Return geometric issue codes for a 4-corner quad (empty tuple means canonical LT->LB->RB->RT).

    Possible issue codes:
    - ``"degenerate"``: collapsed vertices or near-zero enclosed area
    - ``"self_intersecting"``: opposite edges cross (bowtie / crossed corner clicks)
    - ``"wrong_order"``: simple quad whose winding or corner assignment is not LT->LB->RB->RT
    """
    pts = validate_four_points(points)
    issues: list[str] = []

    has_dup = any(
        math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) < 1e-3
        for i in range(4)
        for j in range(i + 1, 4)
    )
    if is_quad_self_intersecting(pts):
        issues.append("self_intersecting")

    area = quad_signed_area(pts)
    if has_dup or abs(area) < min_area:
        issues.append("degenerate")

    if not issues:
        # In image space (x right, y down), LT->LB->RB->RT has negative signed area,
        # left edge left of right edge, and top corners above bottom corners on each side.
        left_mid_x = 0.5 * (pts[0][0] + pts[1][0])
        right_mid_x = 0.5 * (pts[2][0] + pts[3][0])
        canonical = (
            area < 0.0
            and left_mid_x < right_mid_x
            and pts[0][1] < pts[1][1]
            and pts[3][1] < pts[2][1]
        )
        if not canonical:
            issues.append("wrong_order")

    return tuple(issues)


def is_canonical_corner_order(points: Sequence[Sequence[float]]) -> bool:
    """Return True iff the 4 corners form a non-degenerate, non-self-intersecting LT->LB->RB->RT quad."""
    return len(validate_quad_geometry(points)) == 0


def auto_order_corners(points: Sequence[Sequence[float]]) -> Points4:
    """Reorder 4 arbitrary corners into canonical non-self-intersecting LT -> LB -> RB -> RT order."""
    pts = validate_four_points(points)
    best_perm: Points4 | None = None
    best_score = -math.inf

    for perm in permutations(pts):
        if is_quad_self_intersecting(perm):
            continue
        if quad_signed_area(perm) >= -_GEOM_EPS:
            continue
        # Maximize (right_x - left_x) + (bottom_y - top_y) across simple CCW quads
        x_span = (perm[2][0] + perm[3][0]) - (perm[0][0] + perm[1][0])
        y_span = (perm[1][1] + perm[2][1]) - (perm[0][1] + perm[3][1])
        score = x_span + y_span
        if score > best_score:
            best_score = score
            best_perm = perm

    if best_perm is not None:
        return best_perm

    # Fallback for degenerate / collinear points: split left-2 / right-2 then top / bottom
    by_x = sorted(pts, key=lambda p: (p[0], p[1]))
    left_two = sorted(by_x[:2], key=lambda p: p[1])
    right_two = sorted(by_x[2:], key=lambda p: p[1])
    return (left_two[0], left_two[1], right_two[1], right_two[0])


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
