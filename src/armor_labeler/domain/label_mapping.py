"""Pure-Python canonical label name matching & cross-preset ID mapping."""

from __future__ import annotations

import json
from collections.abc import Sequence

from .presets import PresetSpec

_COLOR_SYNONYMS: dict[str, str] = {
    "蓝": "blue",
    "blue": "blue",
    "红": "red",
    "red": "red",
    "暗": "dark",
    "白": "dark",
    "灰": "dark",
    "灭": "dark",
    "dark": "dark",
    "gray": "dark",
    "grey": "dark",
    "none": "dark",
    "紫": "purple",
    "混色": "purple",
    "purple": "purple",
    "mixed": "purple",
}

_CLASS_SYNONYMS: dict[str, str] = {
    "哨兵": "sentry",
    "sentry": "sentry",
    "英雄": "hero",
    "hero": "hero",
    "工程": "engineer",
    "engineer": "engineer",
    "3号步兵": "infantry3",
    "3号": "infantry3",
    "infantry3": "infantry3",
    "4号步兵": "infantry4",
    "4号": "infantry4",
    "infantry4": "infantry4",
    "5号步兵": "infantry5",
    "5号": "infantry5",
    "infantry5": "infantry5",
    "前哨站": "outpost",
    "outpost": "outpost",
    "基地小装甲": "base_small",
    "基地(底部)": "base_small",
    "基地底": "base_small",
    "base_small": "base_small",
    "基地大装甲": "base_large",
    "基地(顶部)": "base_large",
    "基地顶": "base_large",
    "base_large": "base_large",
}


def _canon(name: str, synonyms: dict[str, str]) -> str:
    compact = "".join(name.strip().casefold().split())
    return synonyms.get(compact, compact)


def parse_metadata_id_map(raw_value: str | None) -> dict[int, str]:
    """Parse JSON metadata maps like `'{"0": "3 号步兵", "1": "前哨站"}'` into `{int: str}`."""
    if not raw_value:
        return {}
    try:
        parsed = json.loads(raw_value)
    except Exception:
        return {}
    if isinstance(parsed, dict):
        out: dict[int, str] = {}
        for k, v in parsed.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(parsed, list):
        return {i: str(v) for i, v in enumerate(parsed)}
    return {}


def map_label_id(
    raw_id: int,
    source_names: Sequence[str] | dict[int, str],
    target_names: Sequence[str],
    *,
    is_color: bool = False,
) -> int | None:
    """Map a color/class index from source vocabulary to target vocabulary by canonical name."""
    synonyms = _COLOR_SYNONYMS if is_color else _CLASS_SYNONYMS

    src_name: str | None = None
    if isinstance(source_names, dict):
        src_name = source_names.get(raw_id)
    elif 0 <= raw_id < len(source_names):
        src_name = source_names[raw_id]

    if src_name is not None:
        src_key = _canon(src_name, synonyms)
        for idx, tgt in enumerate(target_names):
            if _canon(tgt, synonyms) == src_key:
                return idx
        return None

    return raw_id if 0 <= raw_id < len(target_names) else None


def map_color_and_class(
    raw_color_id: int,
    raw_class_id: int,
    source_colors: Sequence[str] | dict[int, str],
    source_classes: Sequence[str] | dict[int, str],
    target_preset: PresetSpec,
) -> tuple[int, int] | None:
    """Map both color_id and class_id into target_preset; returns None if unmapped."""
    col = map_label_id(raw_color_id, source_colors, target_preset.color_names, is_color=True)
    cls = map_label_id(raw_class_id, source_classes, target_preset.class_names, is_color=False)
    if col is None or cls is None:
        return None
    return col, cls
