"""Adapter for legacy v8n-0726 custom head (`[1, 21, 6300]` or `[1, 6300, 21]`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ....domain.models import Annotation, AnnotationSource
from ....domain.presets import PresetSpec
from ..nms import nms_quads
from ..preprocess import PreprocessMeta, prepare_blob


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


class V8n0726Adapter:
    """Decodes legacy 4-color + 9-class + 4-corner custom head models."""

    adapter_id: str = "v8n_0726"
    default_preset_id: str = "armor_corners"

    def preprocess(
        self,
        image_bgr: np.ndarray,
        input_hw: tuple[int, int],
        config: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mode = str(config.get("preprocess", "stretch"))
        if mode not in ("stretch", "letterbox"):
            mode = "stretch"
        blob, meta = prepare_blob(
            image_bgr,
            input_hw=input_hw,
            mode=mode,
            rgb=bool(config.get("rgb", True)),
            normalize=bool(config.get("normalize", True)),
        )
        return blob, {"meta": meta}

    def decode(
        self,
        raw_output: np.ndarray,
        preprocess_meta: dict[str, Any],
        config: dict[str, Any],
        preset: PresetSpec,
    ) -> list[Annotation]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1:
            raise ValueError(f"Expected 3D batch=1 output for v8n_0726, got {raw_output.shape}")

        arr = raw_output[0]
        if arr.shape[0] == 21 and arr.shape[1] != 21:
            rows = arr.T  # (N, 21)
        elif arr.shape[1] == 21:
            rows = arr
        else:
            raise ValueError(f"Expected 21 channels for v8n_0726, got {raw_output.shape}")

        color_scores = rows[:, 0:4]
        class_scores = rows[:, 4:13]
        if bool(config.get("scores_are_logits", False)):
            color_scores = _sigmoid(color_scores)
            class_scores = _sigmoid(class_scores)

        color_ids = color_scores.argmax(axis=1)
        class_ids = class_scores.argmax(axis=1)
        c_conf = color_scores[np.arange(len(rows)), color_ids]
        k_conf = class_scores[np.arange(len(rows)), class_ids]

        score_mode = str(config.get("score_mode", "product"))
        if score_mode == "min":
            scores = np.minimum(c_conf, k_conf)
        elif score_mode in ("cls", "class"):
            scores = k_conf
        elif score_mode == "color":
            scores = c_conf
        else:
            scores = c_conf * k_conf

        conf_thres = float(config.get("confidence", 0.70))
        iou_thres = float(config.get("iou", 0.50))
        class_aware = bool(config.get("class_aware_nms", True))
        out_coords = str(config.get("output_coordinates", "input"))

        valid = (
            np.isfinite(rows).all(axis=1)
            & (scores >= conf_thres)
            & (color_ids < preset.num_colors)
            & (class_ids < preset.num_classes)
        )
        if not valid.any():
            return []

        pts = rows[valid, 13:21].reshape(-1, 4, 2)
        if out_coords == "input":
            meta: PreprocessMeta = preprocess_meta["meta"]
            pts = meta.input_to_orig_points(pts)

        f_scores = scores[valid]
        f_colors = color_ids[valid]
        f_classes = class_ids[valid]
        groups = (f_colors * 100 + f_classes) if class_aware else None
        kept = nms_quads(pts, f_scores, iou_threshold=iou_thres, group_keys=groups)

        return [
            Annotation(
                preset_id=preset.preset_id,
                color_id=int(f_colors[i]),
                class_id=int(f_classes[i]),
                points=tuple((float(x), float(y)) for x, y in pts[i]),
                confidence=min(max(float(f_scores[i]), 0.0), 1.0),
                source=AnnotationSource.MODEL,
            )
            for i in kept
        ]
