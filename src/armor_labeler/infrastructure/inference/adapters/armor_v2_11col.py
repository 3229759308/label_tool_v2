"""Native plugin adapter for model_train_v2 `[1, N, 11]` ONNX & OpenVINO IR models."""

from __future__ import annotations

from typing import Any

import numpy as np

from ....domain.models import Annotation, AnnotationSource
from ....domain.presets import PresetSpec
from ..preprocess import PreprocessMeta, prepare_blob
from .label_mapping import map_color_and_class, parse_metadata_id_map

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
    display_name: str = "v2 统一 11 列 (ONNX/OV)"
    description: str = (
        "v2 11 列契约 · 640×640 RGB Letterbox (pad=114)\n"
        "输出 [1, N, 11]：xLT..yRT, class_id, color_id, conf\n"
        "自动按模型元数据名称映射至当前预设并还原原图像素坐标"
    )
    default_preset_id: str = "rm_armor"
    supports_custom_geometry: bool = False
    provided_presets: tuple[PresetSpec, ...] = ()

    def can_decode(self, raw_output: np.ndarray, metadata: dict[str, str]) -> bool:
        if "xLT,yLT" in metadata.get("output_fields", ""):
            return True
        return raw_output.ndim == 3 and raw_output.shape[0] == 1 and raw_output.shape[2] == 11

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
        if preset.num_points != 4:
            return []

        conf_thres = float(config.get("confidence", 0.70))
        meta: PreprocessMeta = preprocess_meta["meta"]
        model_meta = preprocess_meta.get("model_metadata") or {}
        src_colors = parse_metadata_id_map(model_meta.get("color_names"))
        src_classes = parse_metadata_id_map(model_meta.get("class_names"))

        rows = raw_output[0]
        valid = np.isfinite(rows).all(axis=1) & (rows[:, 10] >= conf_thres)
        rows = rows[valid]
        if len(rows) == 0:
            return []

        rows = rows[np.argsort(-rows[:, 10])]
        pts_in = rows[:, :8].reshape(-1, 4, 2)
        pts_orig = meta.input_to_orig_points(pts_in)

        results: list[Annotation] = []
        for row, pts in zip(rows, pts_orig, strict=True):
            raw_cls = round(float(row[8]))
            raw_col = round(float(row[9]))
            mapped = map_color_and_class(raw_col, raw_cls, src_colors, src_classes, preset)
            if mapped is None:
                continue
            color_id, class_id = mapped
            ann = Annotation(
                preset_id=preset.preset_id,
                color_id=color_id,
                class_id=class_id,
                points=tuple((float(x), float(y)) for x, y in pts),
                confidence=min(max(float(row[10]), 0.0), 1.0),
                source=AnnotationSource.MODEL,
            )
            results.append(ann)
        return results
