"""Plugin adapter for legacy v8n-0726 custom head (`[1, 21, 6300]` or `[1, 6300, 21]`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ....domain.models import Annotation, AnnotationSource
from ....domain.presets import PresetSpec
from ..nms import nms_quads
from ..preprocess import PreprocessMeta, prepare_blob
from .label_mapping import map_color_and_class

_V8N_COLORS = ("蓝", "红", "白", "紫")
_V8N_CLASSES = (
    "哨兵",
    "英雄",
    "工程",
    "3号步兵",
    "4号步兵",
    "5号步兵",
    "前哨站",
    "基地(底部)",
    "基地(顶部)",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


class V8n0726Adapter:
    """Decodes legacy 4-color + 9-class + 4-corner custom head models."""

    adapter_id: str = "v8n_0726"
    display_name: str = "旧 v8n-0726 (21 通道)"
    description: str = (
        "旧 v8n-0726 · 颜色 0:4 / 类别 4:13 / 点位 13:21\n"
        "自动按类别名称映射到当前预设并还原原图像素坐标"
    )
    default_preset_id: str = "rm_armor"
    supports_custom_geometry: bool = True
    provided_presets: tuple[PresetSpec, ...] = ()

    def can_decode(self, raw_output: np.ndarray, metadata: dict[str, str]) -> bool:
        del metadata
        return (
            raw_output.ndim == 3
            and raw_output.shape[0] == 1
            and (raw_output.shape[1] == 21 or raw_output.shape[2] == 21)
        )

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
        if preset.num_points != 4:
            return []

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

        valid = np.isfinite(rows).all(axis=1) & (scores >= conf_thres)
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

        results: list[Annotation] = []
        for i in kept:
            mapped = map_color_and_class(
                int(f_colors[i]), int(f_classes[i]), _V8N_COLORS, _V8N_CLASSES, preset
            )
            if mapped is None:
                continue
            color_id, class_id = mapped
            results.append(
                Annotation(
                    preset_id=preset.preset_id,
                    color_id=color_id,
                    class_id=class_id,
                    points=tuple((float(x), float(y)) for x, y in pts[i]),
                    confidence=min(max(float(f_scores[i]), 0.0), 1.0),
                    source=AnnotationSource.MODEL,
                )
            )
        return results
