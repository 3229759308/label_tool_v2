"""Native adapter for model_train_v2 `[1, N, 11]` ONNX & OpenVINO IR models."""

from __future__ import annotations

from typing import Any

import numpy as np

from ....domain.models import Annotation, AnnotationSource
from ....domain.presets import PresetSpec
from ..preprocess import PreprocessMeta, prepare_blob

EXPECTED_FIELDS = (
    "xLT",
    "yLT",
    "xLB",
    "yLB",
    "xRB",
    "yRB",
    "xRT",
    "yRT",
    "class_id",
    "color_id",
    "confidence",
)


class ArmorV2ElevenColAdapter:
    """Decodes the unified 11-column deployment contract produced by model_train_v2."""

    adapter_id: str = "armor_v2_11col"
    default_preset_id: str = "armor_v2"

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
            mode="letterbox",
            rgb=True,
            normalize=True,
            pad_value=114,
        )
        return blob, {"meta": meta}

    def decode(
        self,
        raw_output: np.ndarray,
        preprocess_meta: dict[str, Any],
        config: dict[str, Any],
        preset: PresetSpec,
    ) -> list[Annotation]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[2] != 11:
            raise ValueError(
                f"Expected [1, N, 11] output for armor_v2_11col, got {raw_output.shape}"
            )

        conf_thres = float(config.get("confidence", 0.70))
        meta: PreprocessMeta = preprocess_meta["meta"]

        rows = raw_output[0]
        valid = (
            np.isfinite(rows).all(axis=1)
            & (rows[:, 10] >= conf_thres)
            & (rows[:, 8] >= 0)
            & (rows[:, 8] < preset.num_classes)
            & (rows[:, 9] >= 0)
            & (rows[:, 9] < preset.num_colors)
        )
        rows = rows[valid]
        if len(rows) == 0:
            return []

        rows = rows[np.argsort(-rows[:, 10])]
        pts_in = rows[:, :8].reshape(-1, 4, 2)
        pts_orig = meta.input_to_orig_points(pts_in)

        results: list[Annotation] = []
        for row, pts in zip(rows, pts_orig, strict=True):
            ann = Annotation(
                preset_id=preset.preset_id,
                color_id=int(round(float(row[9]))),
                class_id=int(round(float(row[8]))),
                points=tuple((float(x), float(y)) for x, y in pts),
                confidence=min(max(float(row[10]), 0.0), 1.0),
                source=AnnotationSource.MODEL,
            )
            results.append(ann)
        return results
