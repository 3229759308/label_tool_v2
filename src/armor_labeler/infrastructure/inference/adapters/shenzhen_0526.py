"""Standalone adapter for legacy Shenzhen-0526 `[1, 25200, 22]` models (zero external coupling)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ....domain.models import Annotation, AnnotationSource
from ....domain.presets import PresetSpec
from ..nms import nms_quads
from ..preprocess import PreprocessMeta, prepare_blob

_COLOR_PRIORITY = (1, 0, 2, 3)
_CLASS_PRIORITY = (1, 2, 3, 4, 5, 0, 6, 7, 8)
_UNKNOWN_CLASS_ID = 9


class Shenzhen0526Adapter:
    """Decodes legacy Shenzhen-0526 `[1, N, 22]` models without depending on video_player."""

    adapter_id: str = "shenzhen_0526"
    default_preset_id: str = "armor_shenzhen_0526"

    def preprocess(
        self,
        image_bgr: np.ndarray,
        input_hw: tuple[int, int],
        config: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del config
        blob, meta = prepare_blob(
            image_bgr,
            input_hw=input_hw,
            mode="top_left",
            rgb=True,
            normalize=True,
            pad_value=0,
        )
        return blob, {"meta": meta}

    def decode(
        self,
        raw_output: np.ndarray,
        preprocess_meta: dict[str, Any],
        config: dict[str, Any],
        preset: PresetSpec,
    ) -> list[Annotation]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[2] != 22:
            raise ValueError(
                f"Expected [1, N, 22] output for shenzhen_0526, got {raw_output.shape}"
            )

        conf_thres = float(config.get("confidence", 0.70))
        iou_thres = float(config.get("iou", 0.30))
        meta: PreprocessMeta = preprocess_meta["meta"]

        rows = raw_output[0]
        scores = 1.0 / (1.0 + np.exp(-np.clip(rows[:, 8], -80.0, 80.0)))
        valid = np.isfinite(rows).all(axis=1) & (scores > conf_thres)
        if not valid.any():
            return []

        rows = rows[valid]
        scores = scores[valid]
        pts_in = rows[:, :8].reshape(-1, 4, 2)
        kept = nms_quads(pts_in, scores, iou_threshold=iou_thres, group_keys=None)

        results: list[Annotation] = []
        for idx in kept:
            row = rows[idx]
            colors = row[9:13]
            classes = row[13:22]
            color_id = _COLOR_PRIORITY[int(np.argmax(colors[list(_COLOR_PRIORITY)]))]
            class_id = _CLASS_PRIORITY[int(np.argmax(classes[list(_CLASS_PRIORITY)]))]
            if classes[class_id] <= 0.0:
                class_id = _UNKNOWN_CLASS_ID
            # Skip unknown class and out-of-preset IDs
            if class_id == _UNKNOWN_CLASS_ID:
                continue
            if color_id >= preset.num_colors or class_id >= preset.num_classes:
                continue
            pts_orig = meta.input_to_orig_points(pts_in[idx])
            results.append(
                Annotation(
                    preset_id=preset.preset_id,
                    color_id=int(color_id),
                    class_id=int(class_id),
                    points=tuple((float(x), float(y)) for x, y in pts_orig),
                    confidence=min(max(float(scores[idx]), 0.0), 1.0),
                    source=AnnotationSource.MODEL,
                )
            )
        return results
