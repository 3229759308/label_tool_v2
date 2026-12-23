"""Settings model and persistence service (shared across Lite & Full tiers)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..domain.models import BoxDrawMode


@dataclass(slots=True)
class InferenceSettings:
    """Full-tier inference parameters (ignored gracefully in Lite tier)."""

    backend: str = "auto"  # auto | openvino | onnxruntime
    adapter: str = "auto"  # auto | armor_v2_11col | v8n_0726 | shenzhen_0526
    model_path: str = ""
    confidence: float = 0.70
    iou: float = 0.50
    class_aware_nms: bool = True
    preprocess: str = "letterbox"  # letterbox | stretch
    output_coordinates: str = "input"  # input | original
    rgb: bool = True
    normalize: bool = True
    scores_are_logits: bool = False
    score_mode: str = "product"  # product | min | cls | color
    providers: list[str] = field(
        default_factory=lambda: [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
    )
    cpu_threads: int = 2
    thread_spinning: bool = False


@dataclass(slots=True)
class AppSettings:
    """Top-level persistent application settings."""

    schema_version: int = 2
    active_preset_id: str = "armor_v2"
    box_draw_mode: str = BoxDrawMode.TWO_CLICKS.value
    allow_out_of_bounds: bool = True
    autosave_ms: int = 900
    last_images_dir: str = ""
    last_labels_dir: str = ""
    inference: InferenceSettings = field(default_factory=InferenceSettings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        inf_raw = data.get("inference", {})
        if not isinstance(inf_raw, dict):
            inf_raw = {}
        # Migrate legacy flat v1 fields seamlessly if present
        inf_kwargs: dict[str, Any] = {}
        valid_inf = set(InferenceSettings.__dataclass_fields__)
        for k, v in inf_raw.items():
            if k in valid_inf:
                inf_kwargs[k] = v
        for legacy_k in (
            "model_path",
            "confidence",
            "iou",
            "preprocess",
            "output_coordinates",
            "providers",
            "cpu_threads",
            "thread_spinning",
            "rgb",
            "normalize",
            "scores_are_logits",
            "score_mode",
        ):
            if legacy_k in data and legacy_k not in inf_kwargs:
                inf_kwargs[legacy_k] = data[legacy_k]
        if "class_aware" in data and "class_aware_nms" not in inf_kwargs:
            inf_kwargs["class_aware_nms"] = bool(data["class_aware"])

        active_preset = data.get("active_preset_id") or data.get("annotation_preset") or "armor_v2"
        box_mode = (
            data.get("box_draw_mode") or data.get("box_method") or BoxDrawMode.TWO_CLICKS.value
        )
        if box_mode not in (BoxDrawMode.TWO_CLICKS.value, BoxDrawMode.DRAG.value):
            box_mode = BoxDrawMode.TWO_CLICKS.value

        return cls(
            schema_version=2,
            active_preset_id=str(active_preset),
            box_draw_mode=str(box_mode),
            allow_out_of_bounds=bool(data.get("allow_out_of_bounds", True)),
            autosave_ms=max(100, int(data.get("autosave_ms", 900))),
            last_images_dir=str(data.get("last_images_dir", "")),
            last_labels_dir=str(data.get("last_labels_dir", "")),
            inference=InferenceSettings(**inf_kwargs),
        )


class SettingsService:
    """Load and atomically persist user settings."""

    def __init__(self, config_path: Path):
        self.config_path = config_path

    def load(self) -> AppSettings:
        if not self.config_path.exists():
            return AppSettings()
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Settings file must contain a JSON object: {self.config_path}")
        return AppSettings.from_dict(raw)

    def save(self, settings: AppSettings) -> Path:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(settings.to_dict(), ensure_ascii=False, indent=2) + "\n"
        tmp = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.config_path)
        return self.config_path
