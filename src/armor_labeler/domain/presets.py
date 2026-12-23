"""Extensible annotation preset definitions and registry (no hardcoded class/color ceilings)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class ShapeType(StrEnum):
    """Geometry mode supported by a preset."""

    CORNERS = "corners"
    BBOX = "bbox"


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """Declarative specification for one annotation task preset."""

    preset_id: str
    name: str
    shape_type: ShapeType
    color_names: tuple[str, ...]
    class_names: tuple[str, ...]
    point_names: tuple[str, ...] = ("LT", "LB", "RB", "RT")

    def __post_init__(self) -> None:
        if not self.preset_id.strip():
            raise ValueError("preset_id must be non-empty")
        if not self.color_names:
            raise ValueError(f"Preset '{self.preset_id}' must define at least 1 color")
        if not self.class_names:
            raise ValueError(f"Preset '{self.preset_id}' must define at least 1 class")
        if len(self.point_names) != 4:
            raise ValueError(f"Preset '{self.preset_id}' must define exactly 4 point names")

    @property
    def num_colors(self) -> int:
        return len(self.color_names)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def has_selectable_color(self) -> bool:
        return self.num_colors > 1

    @property
    def has_selectable_class(self) -> bool:
        return self.num_classes > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "name": self.name,
            "shape_type": self.shape_type.value,
            "color_names": list(self.color_names),
            "class_names": list(self.class_names),
            "point_names": list(self.point_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PresetSpec:
        return cls(
            preset_id=str(data["preset_id"]),
            name=str(data["name"]),
            shape_type=ShapeType(str(data["shape_type"])),
            color_names=tuple(str(c) for c in data["color_names"]),
            class_names=tuple(str(c) for c in data["class_names"]),
            point_names=tuple(str(p) for p in data.get("point_names", ("LT", "LB", "RB", "RT"))),
        )


BUILTIN_PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec(
        preset_id="armor_v2",
        name="角点 · 装甲板 (v2)",
        shape_type=ShapeType.CORNERS,
        color_names=("蓝", "红", "暗"),
        class_names=("3 号步兵", "前哨站"),
        point_names=("LT", "LB", "RB", "RT"),
    ),
    PresetSpec(
        preset_id="armor_corners",
        name="角点 · 装甲板 (旧9类兼容)",
        shape_type=ShapeType.CORNERS,
        color_names=("蓝", "红", "白", "紫"),
        class_names=(
            "哨兵",
            "英雄",
            "工程",
            "3号步兵",
            "4号步兵",
            "5号步兵",
            "前哨站",
            "基地(底部)",
            "基地(顶部)",
        ),
        point_names=("LT", "LB", "RB", "RT"),
    ),
    PresetSpec(
        preset_id="armor_shenzhen_0526",
        name="角点 · Shenzhen 0526 (10类)",
        shape_type=ShapeType.CORNERS,
        color_names=("蓝", "红", "暗", "混色"),
        class_names=(
            "哨兵",
            "英雄",
            "工程",
            "3 号步兵",
            "4 号步兵",
            "5 号步兵",
            "前哨站",
            "基地小装甲",
            "基地大装甲",
            "未知",
        ),
        point_names=("LT", "LB", "RB", "RT"),
    ),
    PresetSpec(
        preset_id="bbox_two_color",
        name="方框 · 双色目标",
        shape_type=ShapeType.BBOX,
        color_names=("蓝", "红"),
        class_names=("目标",),
        point_names=("LT", "LB", "RB", "RT"),
    ),
    PresetSpec(
        preset_id="bbox_single",
        name="方框 · 单目标",
        shape_type=ShapeType.BBOX,
        color_names=("目标",),
        class_names=("目标",),
        point_names=("LT", "LB", "RB", "RT"),
    ),
)


class PresetRegistry:
    """Registry storing built-in and user-supplied JSON presets."""

    def __init__(self, presets: tuple[PresetSpec, ...] = BUILTIN_PRESETS):
        self._presets: dict[str, PresetSpec] = {p.preset_id: p for p in presets}

    def register(self, spec: PresetSpec) -> None:
        self._presets[spec.preset_id] = spec

    def load_directory(self, directory: Path) -> None:
        if not directory.is_dir():
            return
        for json_file in sorted(directory.glob("*.json")):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            self.register(PresetSpec.from_dict(data))

    def get(self, preset_id: str) -> PresetSpec:
        if preset_id not in self._presets:
            raise KeyError(f"Unknown preset_id: '{preset_id}'")
        return self._presets[preset_id]

    def all(self) -> tuple[PresetSpec, ...]:
        return tuple(self._presets.values())

    def __contains__(self, preset_id: str) -> bool:
        return preset_id in self._presets
