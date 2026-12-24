"""Pure 2D geometry operations for arbitrary K >= 1 ordered point arrays and polygons."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import permutations

from .validators import (
    validate_finite_float,
    validate_int,
    validate_ordered_points,
)

OrderedPoints = tuple[tuple[float, float], ...]
_GEOM_EPS = 1e-6


def rotate_points_start(points: Sequence[Sequence[float]], step: int = 1) -> OrderedPoints:
    """Cyclically rotate the ordered point starting index without altering geometry."""
    pts = validate_ordered_points(points)
    shift = int(step) % len(pts)
    return pts[shift:] + pts[:shift]


def reverse_points_order(points: Sequence[Sequence[float]]) -> OrderedPoints:
    """Reverse point winding order while keeping the starting point fixed (P0, P{K-1}..P1)."""
    pts = validate_ordered_points(points)
    if len(pts) <= 2:
        return pts
    return (pts[0], *reversed(pts[1:]))


# Backward-compatible aliases
rotate_corners_start = rotate_points_start
reverse_corners_order = reverse_points_order


def translate_points(
    points: Sequence[Sequence[float]],
    dx: float,
    dy: float,
) -> OrderedPoints:
    """Translate all K points by (dx, dy)."""
    pts = validate_ordered_points(points)
    vx = validate_finite_float(dx, "dx")
    vy = validate_finite_float(dy, "dy")
    return tuple((x + vx, y + vy) for x, y in pts)


def clamp_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> OrderedPoints:
    """Clamp all K points into [0, width] x [0, height]."""
    pts = validate_ordered_points(points)
    w = float(validate_int(width, "width", 1))
    h = float(validate_int(height, "height", 1))
    return tuple((min(max(x, 0.0), w), min(max(y, 0.0), h)) for x, y in pts)


def points_bounding_box(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Return tight (xmin, ymin, xmax, ymax) enclosing all K points."""
    pts = validate_ordered_points(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


corners_bounding_box = points_bounding_box


def bbox_iou(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Compute IoU between the tight axis-aligned bounding boxes of two ordered-point shapes."""
    ax1, ay1, ax2, ay2 = points_bounding_box(points_a)
    bx1, by1, bx2, by2 = points_bounding_box(points_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def mean_point_distance(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Return average Euclidean distance between corresponding points of two same-length shapes."""
    pts_a = validate_ordered_points(points_a)
    pts_b = validate_ordered_points(points_b, expected_count=len(pts_a))
    return sum(
        math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa, pb in zip(pts_a, pts_b, strict=True)
    ) / len(pts_a)


mean_corner_distance = mean_point_distance


def annotations_overlap(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
    *,
    iou_threshold: float = 0.50,
    corner_dist_ratio: float = 0.25,
) -> bool:
    """Return True if two ordered-point shapes substantially overlap."""
    pts_a = validate_ordered_points(points_a)
    pts_b = validate_ordered_points(points_b)
    if bbox_iou(pts_a, pts_b) >= iou_threshold:
        return True
    if len(pts_a) != len(pts_b):
        return False
    ax1, ay1, ax2, ay2 = points_bounding_box(pts_a)
    bx1, by1, bx2, by2 = points_bounding_box(pts_b)
    diag = max(math.hypot(ax2 - ax1, ay2 - ay1), math.hypot(bx2 - bx1, by2 - by1))
    if diag <= _GEOM_EPS:
        return mean_point_distance(pts_a, pts_b) <= 6.0
    return mean_point_distance(pts_a, pts_b) <= corner_dist_ratio * diag


def has_out_of_bounds_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> bool:
    """Return True if any point lies outside [0, width] x [0, height]."""
    pts = validate_ordered_points(points)
    return any(x < 0.0 or x > width or y < 0.0 or y > height for x, y in pts)


def polygon_signed_area(points: Sequence[Sequence[float]]) -> float:
    """Return signed polygon area via shoelace formula (negative for image-space CCW)."""
    pts = validate_ordered_points(points)
    n = len(pts)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


quad_signed_area = polygon_signed_area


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


def is_polygon_self_intersecting(
    points: Sequence[Sequence[float]],
    *,
    closed: bool = True,
) -> bool:
    """Return True if any non-adjacent edges of an ordered K-point polygon/polyline cross."""
    pts = validate_ordered_points(points)
    n = len(pts)
    edge_count = n if closed else (n - 1)
    if edge_count < 4:
        return False
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(edge_count)]
    for i in range(edge_count):
        for j in range(i + 2, edge_count):
            if closed and i == 0 and j == edge_count - 1:
                continue
            if _segments_intersect(edges[i][0], edges[i][1], edges[j][0], edges[j][1]):
                return True
    return False


def is_quad_self_intersecting(points: Sequence[Sequence[float]]) -> bool:
    """Return True if opposite edges of a 4-point quad cross or touch."""
    return is_polygon_self_intersecting(points, closed=True)


def validate_points_geometry(
    points: Sequence[Sequence[float]],
    *,
    closed: bool = True,
    min_area: float = 1.0,
) -> tuple[str, ...]:
    """Return geometric issue codes for an ordered K-point array (empty tuple means healthy).

    Possible issue codes:
    - ``"degenerate"``: collapsed vertices or near-zero enclosed area (when closed & K >= 3)
    - ``"self_intersecting"``: non-adjacent edges cross
    - ``"wrong_order"``: closed 4-point quad whose winding/corners are not canonical LT->LB->RB->RT
    """
    pts = validate_ordered_points(points)
    n = len(pts)
    if n == 1:
        return ()

    issues: list[str] = []
    has_dup = any(
        math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) < 1e-3
        for i in range(n)
        for j in range(i + 1, n)
    )
    if is_polygon_self_intersecting(pts, closed=closed):
        issues.append("self_intersecting")

    area = polygon_signed_area(pts) if (closed and n >= 3) else 0.0
    if has_dup or (closed and n >= 3 and abs(area) < min_area):
        issues.append("degenerate")

    if not issues and closed and n == 4:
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


validate_quad_geometry = validate_points_geometry


def is_canonical_corner_order(points: Sequence[Sequence[float]]) -> bool:
    """Return True iff the points pass canonical geometry validation."""
    return len(validate_points_geometry(points, closed=True)) == 0


def auto_order_points(points: Sequence[Sequence[float]]) -> OrderedPoints:
    """Reorder K points into a clean non-self-intersecting canonical order (LT->LB->RB->RT for K=4)."""
    pts = validate_ordered_points(points)
    n = len(pts)
    if n <= 2:
        return pts

    if n == 4:
        best_perm: OrderedPoints | None = None
        best_score = -math.inf
        for perm in permutations(pts):
            if is_polygon_self_intersecting(perm, closed=True):
                continue
            if polygon_signed_area(perm) >= -_GEOM_EPS:
                continue
            x_span = (perm[2][0] + perm[3][0]) - (perm[0][0] + perm[1][0])
            y_span = (perm[1][1] + perm[2][1]) - (perm[0][1] + perm[3][1])
            score = x_span + y_span
            if score > best_score:
                best_score = score
                best_perm = perm
        if best_perm is not None:
            return best_perm
        by_x = sorted(pts, key=lambda p: (p[0], p[1]))
        left_two = sorted(by_x[:2], key=lambda p: p[1])
        right_two = sorted(by_x[2:], key=lambda p: p[1])
        return (left_two[0], left_two[1], right_two[1], right_two[0])

    # General K >= 3: order counter-clockwise in image space around centroid starting at top-leftmost
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    ordered = sorted(pts, key=lambda p: -math.atan2(p[1] - cy, p[0] - cx))
    tl_idx = min(range(n), key=lambda i: ordered[i][0] + ordered[i][1])
    return tuple(ordered[tl_idx:] + ordered[:tl_idx])


auto_order_corners = auto_order_points


def point_to_segment_distance(
    px: float,
    py: float,
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """Shortest Euclidean distance from (px, py) to segment a-b."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= _GEOM_EPS:
        return math.hypot(px - a[0], py - a[1])
    t = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / len_sq))
    return math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy))


def point_in_polygon(
    px: float,
    py: float,
    polygon: Sequence[Sequence[float]],
) -> bool:
    """Ray-casting point-in-polygon test for any K >= 3 polygon."""
    pts = validate_ordered_points(polygon)
    if len(pts) < 3:
        return False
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


def hit_test_ordered_points(
    px: float,
    py: float,
    points: Sequence[Sequence[float]],
    *,
    closed: bool = True,
    edge_tolerance: float = 8.0,
) -> bool:
    """Hit-test an ordered K-point shape (interior for closed K>=3, or near edges/points)."""
    pts = validate_ordered_points(points)
    n = len(pts)
    if n == 1:
        return math.hypot(px - pts[0][0], py - pts[0][1]) <= edge_tolerance
    if closed and n >= 3 and point_in_polygon(px, py, pts):
        return True
    edge_count = n if closed else (n - 1)
    return any(
        point_to_segment_distance(px, py, pts[i], pts[(i + 1) % n]) <= edge_tolerance
        for i in range(edge_count)
    )
