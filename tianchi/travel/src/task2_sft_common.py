from __future__ import annotations

"""Shared helpers for Task2 multimodal SFT (Qwen3.6-27B-VL).

Builds the system/user instruction (NO vocabulary injected -- the model learns
the label distribution from SFT) and resolves the cached image path. Used by
both the training-data builder and the test-predict builder so the prompt is
identical at train and inference time."""

from pathlib import Path
from typing import Any


TYPE_CN = {
    "architectural_spot": "建筑景点",
    "artifacts": "文物",
    "landscape": "自然景观",
}

# Per-type output field layout (json_key -> "single" or "multi").
TYPE_FIELDS: dict[str, list[tuple[str, str]]] = {
    "architectural_spot": [
        ("architectural_type", "single"),
        ("architectural_style", "single"),
        ("visual_features", "multi"),
    ],
    "artifacts": [
        ("artifacts_type", "single"),
        ("visual_features", "multi"),
    ],
    "landscape": [
        ("landscape_type", "single"),
        ("landscape_style", "multi"),
        ("visual_features", "multi"),
    ],
}

# Field -> (name_key, sub_key) so the instruction can describe the JSON shape.
FIELD_KEYS = {
    "architectural_type": ("type_name", "sub_type"),
    "architectural_style": ("style_name", "sub_style"),
    "artifacts_type": ("type_name", "sub_type"),
    "landscape_type": ("type_name", "sub_type"),
    "landscape_style": ("style_name", "sub_style"),
    "visual_features": ("visual_elements", "specific_feature"),
}

SYSTEM_PROMPT = (
    "你是文旅多模态知识图谱属性抽取模型。你会看到一张文旅实体的图片，"
    "需要严格根据图片可见的视觉信息抽取属性，只输出合法 JSON，"
    "不要输出解释、分析或 Markdown。"
)


def build_user_instruction(entity_type: str) -> str:
    """User-turn text (with a leading <image> placeholder).

    Describes the required JSON structure for this type but does NOT list the
    candidate vocabulary -- the model learns valid values from SFT."""
    if entity_type not in TYPE_FIELDS:
        raise ValueError(f"unknown task2 type: {entity_type}")
    cn = TYPE_CN[entity_type]

    lines = [f"<image>请观察图片中的「{cn}」，根据图片可见的视觉信息抽取属性。"]
    lines.append("要求：")
    lines.append("1. 单选字段只给一个最贴切的 {name, sub} 对象。")
    lines.append("2. 多选字段（列表）尽量充分列出图片中能看到的特征，每个特征写成一个 {name, sub} 对象。")
    lines.append("3. name 与 sub 必须语义匹配（sub 是该 name 下的细分）。")
    lines.append("4. 只依据图片可见信息判断，不臆造看不到的属性。")
    lines.append("")
    lines.append("输出字段（严格 JSON，键名固定）：")

    shape: dict[str, Any] = {}
    for json_key, kind in TYPE_FIELDS[entity_type]:
        name_key, sub_key = FIELD_KEYS[json_key]
        tag = "多选列表" if kind == "multi" else "单选"
        lines.append(f"- {json_key}（{tag}）：name 键={name_key}，sub 键={sub_key}")
        if kind == "single":
            shape[json_key] = {name_key: "...", sub_key: "..."}
        else:
            shape[json_key] = [{name_key: "...", sub_key: "..."}]

    import json as _json
    lines.append("")
    lines.append("输出格式：")
    lines.append(_json.dumps({"target_attrs": shape}, ensure_ascii=False))
    return "\n".join(lines)


def resolve_cached_image(media_paths: Any, media_cache_dir: str | Path) -> Path | None:
    """Return the local cached image path for a media URL/path, or None if absent.

    Cache filename == URL basename (see io_utils._cached_media_path)."""
    cache = Path(media_cache_dir)
    if isinstance(media_paths, list):
        candidates = [p for p in media_paths if isinstance(p, str)]
    elif isinstance(media_paths, str):
        candidates = [media_paths]
    else:
        return None
    for raw in candidates:
        base = raw.rstrip("/").split("/")[-1].split("?", 1)[0]
        stem = base.rsplit(".", 1)[0]
        # exact basename first
        exact = cache / base
        if exact.exists():
            return exact
        # any extension with the same stem
        for f in cache.glob(f"{stem}.*"):
            if f.is_file():
                return f
    return None
