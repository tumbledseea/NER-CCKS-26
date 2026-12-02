from __future__ import annotations

"""Task2 (cross-modal attribute extraction) prompt builders.

Each entity type has a fixed schema whose values come from a closed
controlled vocabulary (task2_label_vocab.json). We inject the candidate
options into the prompt so the VLM performs constrained selection rather
than free-form generation -- this is what makes the output match the gold
labels under exact-match Micro-F1.
"""

import json
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "你是文旅多模态知识图谱属性抽取模型。你会看到一张文旅实体的图片，"
    "需要严格根据图片可见的视觉信息，从给定候选项中选择最符合的属性。"
    "禁止输出任何思考、分析、推理过程或 Markdown，第一个字符必须是 '{'，"
    "直接只输出一个合法 JSON 对象。/no_think"
)

# Per-type attribute field layout: (json_key, vocab_key, cardinality)
# cardinality: "single_pair" -> one {name_key: , sub_key: } object
#              "multi_pair"  -> list of {name_key: , sub_key: } objects
TYPE_SCHEMAS: dict[str, dict[str, Any]] = {
    "architectural_spot": {
        "architectural_type": {
            "vocab": ("architectural_type.type_name", "architectural_type.sub_type"),
            "keys": ("type_name", "sub_type"),
            "kind": "single_pair",
        },
        "architectural_style": {
            "vocab": ("architectural_style.style_name", "architectural_style.sub_style"),
            "keys": ("style_name", "sub_style"),
            "kind": "single_pair",
        },
        "visual_features": {
            "vocab": ("visual_features.visual_elements", "visual_features.specific_feature"),
            "keys": ("visual_elements", "specific_feature"),
            "kind": "multi_pair",
        },
    },
    "artifacts": {
        "artifacts_type": {
            "vocab": ("artifacts_type.type_name", "artifacts_type.sub_type"),
            "keys": ("type_name", "sub_type"),
            "kind": "single_pair",
        },
        "visual_features": {
            "vocab": ("visual_features.visual_elements", "visual_features.specific_feature"),
            "keys": ("visual_elements", "specific_feature"),
            "kind": "multi_pair",
        },
    },
    "landscape": {
        "landscape_type": {
            "vocab": ("landscape_type.type_name", "landscape_type.sub_type"),
            "keys": ("type_name", "sub_type"),
            "kind": "single_pair",
        },
        "landscape_style": {
            "vocab": ("landscape_style.style_name", "landscape_style.sub_style"),
            "keys": ("style_name", "sub_style"),
            "kind": "multi_pair",
        },
        "visual_features": {
            "vocab": ("visual_features.visual_elements", "visual_features.specific_feature"),
            "keys": ("visual_elements", "specific_feature"),
            "kind": "multi_pair",
        },
    },
}


def load_vocab(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
