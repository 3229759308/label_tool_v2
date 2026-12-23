"""Pure NumPy NMS for 4-corner bounding boxes with optional class+color awareness."""

from __future__ import annotations

import numpy as np


def _xyxy_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], others[:, 0])
    yy1 = np.maximum(box[1], others[:, 1])
    xx2 = np.minimum(box[2], others[:, 2])
    yy2 = np.minimum(box[3], others[:, 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(
        0.0, others[:, 3] - others[:, 1]
    )
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def nms_quads(
    points: np.ndarray,  # (N, 4, 2)
    scores: np.ndarray,  # (N,)
    iou_threshold: float = 0.5,
    group_keys: np.ndarray | None = None,
) -> list[int]:
    """Greedy NMS on enclosing rectangles of 4-corner quads, optionally grouped by (color, class)."""
    n = len(scores)
    if n == 0:
        return []
    boxes = np.concatenate([points.min(axis=1), points.max(axis=1)], axis=-1).astype(np.float32)
    order = np.argsort(-scores)
    kept: list[int] = []

    while order.size > 0:
        cur = int(order[0])
        kept.append(cur)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _xyxy_iou(boxes[cur], boxes[rest])
        if group_keys is not None:
            same_group = group_keys[rest] == group_keys[cur]
            suppress = same_group & (ious > iou_threshold)
        else:
            suppress = ious > iou_threshold
        order = rest[~suppress]

    return kept
