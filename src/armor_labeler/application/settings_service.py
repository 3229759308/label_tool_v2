"""Settings model, strict validator, and atomic persistence service (shared across Lite & Full)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..domain.exposure import validate_exposure_ev
from ..domain.models import BoxDrawMode
from ..domain.validators import validate_finite_float, validate_int, validate_probability


@dataclass(slots=True)
class InferenceSettings:
    """Full-tier inference parameters (ignored gracefully in Lite tier)."""

    backend: str = "auto"  # auto | openvino | onnxruntime
    adapter: str = "auto"  # auto | armor_v2_11col | v8n_0726 | shenzhen_0526
    model_path: str = ""
    input_width: int = 640
    input_height: int = 640
    confidence: float = 0.70
    iou: float = 0.50
    class_aware_nms: bool = True
    preprocess: str = "letterbox"  # letterbox | stretch
    output_coordinates: str = "input"  # input | original
    rgb: bool = True
    normalize: bool = True
    scores_are_logits: bool = False
    score_mode: str = "product"  # product | min | class | color
    single_infer_mode: str = "dedup_append"  # dedup_append | replace_model
    providers: list[str] = field(
        default_factory=lambda: [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
    )
    cpu_threads: int = 2
    thread_spinning: bool = False

    def validate(self) -> None:
        if self.backend not in ("auto", "openvino", "onnxruntime"):
            raise ValueError("inference.backend 必须为 auto、openvino 或 onnxruntime")
        if self.adapter not in ("auto", "armor_v2_11col", "v8n_0726", "shenzhen_0526"):
            raise ValueError(
                "inference.adapter 必须为 auto、armor_v2_11col、v8n_0726 或 shenzhen_0526"
            )
        validate_int(self.input_width, "inference.input_width", 1)
        validate_int(self.input_height, "inference.input_height", 1)
        validate_probability(self.confidence, "inference.confidence")
        validate_probability(self.iou, "inference.iou")
        if self.preprocess not in ("letterbox", "stretch"):
            raise ValueError("inference.preprocess 必须为 letterbox 或 stretch")
        if self.output_coordinates not in ("input", "original"):
            raise ValueError("inference.output_coordinates 必须为 input 或 original")
        if self.score_mode not in ("product", "min", "class", "cls", "color"):
            raise ValueError("inference.score_mode 必须为 product、min、class 或 color")
        if self.single_infer_mode not in ("dedup_append", "replace_model"):
            raise ValueError("inference.single_infer_mode 必须为 dedup_append 或 replace_model")
        validate_int(self.cpu_threads, "inference.cpu_threads", 1)
        if (
            not isinstance(self.providers, list)
            or not self.providers
            or any(not isinstance(p, str) or not p.strip() for p in self.providers)
        ):
            raise ValueError("inference.providers 必须是非空字符串列表")


@dataclass(slots=True)
class AppSettings:
    """Top-level persistent application settings."""

    schema_version: int = 2
    active_preset_id: str = "armor_v2"
    box_draw_mode: str = BoxDrawMode.TWO_CLICKS.value
    allow_out_of_bounds: bool = True
    show_names: bool = True
    show_loupe: bool = True
    loupe_zoom: float = 10.0
    offline_exposure_ev: float = 0.0
    exposure_highlight_protect: bool = True
    autosave_ms: int = 900
    last_images_dir: str = ""
    last_labels_dir: str = ""
    custom_presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    inference: InferenceSettings = field(default_factory=InferenceSettings)

    def validate(self) -> None:
        if self.box_draw_mode not in (BoxDrawMode.TWO_CLICKS.value, BoxDrawMode.DRAG.value):
            raise ValueError("box_draw_mode 必须为 two_clicks 或 drag")
        self.offline_exposure_ev = validate_exposure_ev(
            self.offline_exposure_ev, "offline_exposure_ev"
        )
        loupe_z = validate_finite_float(self.loupe_zoom, "loupe_zoom")
        if not (4.0 <= loupe_z <= 32.0):
            raise ValueError(f"loupe_zoom 必须在 4.0 ~ 32.0 之间，当前为 {loupe_z}")
        self.loupe_zoom = loupe_z
        validate_int(self.autosave_ms, "autosave_ms", 100)
        self.inference.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        if not isinstance(data, dict):
            raise ValueError("配置必须是 JSON 对象")
        inf_raw = data.get("inference", {})
        if not isinstance(inf_raw, dict):
            raise ValueError("inference 配置必须是 JSON 对象")

        valid_inf = set(InferenceSettings.__dataclass_fields__)
        inf_kwargs: dict[str, Any] = {k: v for k, v in inf_raw.items() if k in valid_inf}
        # Migrate legacy flat v1 fields seamlessly if present
        for legacy_k in (
            "model_path",
            "input_width",
            "input_height",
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
        if data.get("shenzhen_0526_labels"):
            active_preset = "armor_shenzhen_0526"
        box_mode = (
            data.get("box_draw_mode") or data.get("box_method") or BoxDrawMode.TWO_CLICKS.value
        )
        custom_presets = data.get("custom_presets", {})
        if not isinstance(custom_presets, dict):
            raise ValueError("custom_presets 必须是 JSON 对象")

        settings = cls(
            schema_version=2,
            active_preset_id=str(active_preset),
            box_draw_mode=str(box_mode),
            allow_out_of_bounds=bool(data.get("allow_out_of_bounds", True)),
            show_names=bool(data.get("show_names", True)),
            show_loupe=bool(data.get("show_loupe", True)),
            loupe_zoom=float(data.get("loupe_zoom", 10.0)),
            offline_exposure_ev=validate_exposure_ev(
                data.get("offline_exposure_ev", 0.0), "offline_exposure_ev"
            ),
            exposure_highlight_protect=bool(data.get("exposure_highlight_protect", True)),
            autosave_ms=int(data.get("autosave_ms", 900)),
            last_images_dir=str(data.get("last_images_dir", "")),
            last_labels_dir=str(data.get("last_labels_dir", "")),
            custom_presets=custom_presets,
            inference=InferenceSettings(**inf_kwargs),
        )
        settings.validate()
        return settings


class SettingsService:
    """Load and atomically persist user settings."""

    def __init__(self, config_path: Path):
        self.config_path = config_path

    def load(self) -> AppSettings:
        if not self.config_path.exists():
            return AppSettings()
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        return AppSettings.from_dict(raw)

    def save(self, settings: AppSettings) -> Path:
        settings.validate()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(settings.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        tmp = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.config_path)
        return self.config_path
