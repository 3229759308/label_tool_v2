"""Extensible ordered-point annotation presets and registry (arbitrary K >= 1 points)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """Declarative specification for an ordered-keypoint annotation preset."""

    preset_id: str
    name: str
    color_names: tuple[str, ...]
    class_names: tuple[str, ...]
    point_names: tuple[str, ...] = ("LT", "LB", "RB", "RT")
    closed: bool = True
    hidden: bool = False

    def __post_init__(self) -> None:
        if not self.preset_id.strip():
            raise ValueError("preset_id must be non-empty")
        if not self.color_names:
            raise ValueError(f"Preset '{self.preset_id}' must define at least 1 color")
        if not self.class_names:
            raise ValueError(f"Preset '{self.preset_id}' must define at least 1 class")
        if not self.point_names:
            raise ValueError(f"Preset '{self.preset_id}' must define at least 1 point name")

    @property
    def num_colors(self) -> int:
        return len(self.color_names)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_points(self) -> int:
        return len(self.point_names)

    @property
    def has_selectable_color(self) -> bool:
        return self.num_colors > 1

    @property
    def has_selectable_class(self) -> bool:
        return self.num_classes > 1

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "preset_id": self.preset_id,
            "name": self.name,
            "color_names": list(self.color_names),
            "class_names": list(self.class_names),
            "point_names": list(self.point_names),
            "closed": bool(self.closed),
        }
        if self.hidden:
            data["hidden"] = True
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PresetSpec:
        return cls(
            preset_id=str(data["preset_id"]),
            name=str(data["name"]),
            color_names=tuple(str(c) for c in data["color_names"]),
            class_names=tuple(str(c) for c in data["class_names"]),
            point_names=tuple(str(p) for p in data.get("point_names", ("LT", "LB", "RB", "RT"))),
            closed=bool(data.get("closed", True)),
            hidden=bool(data.get("hidden", False)),
        )


BUILTIN_PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec(
        preset_id="rm_armor",
        name="RM 装甲板 · 4点 (全量9类)",
        color_names=("蓝", "红", "暗", "紫"),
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
        ),
        point_names=("LT", "LB", "RB", "RT"),
        closed=True,
    ),
    # Legacy presets kept hidden for 100% lossless reading of historical corpus JSONs
    PresetSpec(
        preset_id="armor_v2",
        name="RM 装甲板 · 4点 (旧2类兼容)",
        color_names=("蓝", "红", "暗"),
        class_names=("3 号步兵", "前哨站"),
        point_names=("LT", "LB", "RB", "RT"),
        closed=True,
        hidden=True,
    ),
    PresetSpec(
        preset_id="armor_shenzhen_0526",
        name="RM 装甲板 · Shenzhen 0526 (旧10类兼容)",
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
        closed=True,
        hidden=True,
    ),
    PresetSpec(
        preset_id="armor_corners",
        name="RM 装甲板 · 旧9类兼容",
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
        closed=True,
        hidden=True,
    ),
    PresetSpec(
        preset_id="bbox_two_color",
        name="双色4角兼容",
        color_names=("蓝", "红"),
        class_names=("目标",),
        point_names=("LT", "LB", "RB", "RT"),
        closed=True,
        hidden=True,
    ),
    PresetSpec(
        preset_id="bbox_single",
        name="单目标4角兼容",
        color_names=("目标",),
        class_names=("目标",),
        point_names=("LT", "LB", "RB", "RT"),
        closed=True,
        hidden=True,
    ),
)


class PresetRegistry:
    """Registry storing built-in, plugin-provided, and user-supplied JSON presets."""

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

    def visible(self) -> tuple[PresetSpec, ...]:
        """Return presets meant for the primary UI selector (excludes hidden legacy aliases)."""
        vis = tuple(p for p in self._presets.values() if not p.hidden)
        return vis if vis else self.all()

    def __contains__(self, preset_id: str) -> bool:
        return preset_id in self._presets
