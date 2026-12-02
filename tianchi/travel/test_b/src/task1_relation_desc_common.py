from __future__ import annotations

import json
import re
from typing import Any

from task1_v3_utils import SYSTEM_PROMPT, clean_passage, find_evidence, iter_sentences, normalize_text


# Structure-only JSON Schema for vLLM guided decoding of the relation/description
# expert. Constrains keys/types only (never description content), so it is safe
# w.r.t. exact-match scoring while eliminating unparseable/empty relation outputs.
RELATION_DESC_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "has_relation": {"type": "boolean"},
        "description": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["has_relation", "description", "evidence"],
}


RELATION_DESC_INSTRUCTION = (
    "请判断给定 subject 与 object 在文本中是否存在应提交的文旅知识图谱关系。"
    "若存在，输出贴近训练集金标风格的简洁 description；若不存在，has_relation=false。"
    "只能依据文本和局部证据，不要扩写百科解释，不要合并多个 object。"
    "如果 subject/object 方向反了，应输出 has_relation=false。\n"
    '输出格式：{"has_relation":true,"description":"...","evidence":"..."}'
)


def build_relation_desc_input(
    passage: str,
    subject: str,
    obj: str,
    evidence: str | None = None,
    entities: list[str] | None = None,
) -> str:
    clean = clean_passage(passage)
    evidence = evidence or find_evidence(clean, subject, obj)
    parts = [
        f"文本：\n{clean}",
        f"subject：{subject}",
        f"object：{obj}",
        f"局部证据候选：{evidence}",
    ]
    if entities:
        parts.append("最终实体候选：" + json.dumps(entities, ensure_ascii=False))
    return "\n\n".join(parts)


def relation_desc_record(
    row_id: str,
    source_id: str,
    passage: str,
    subject: str,
    obj: str,
    output: dict[str, Any],
    evidence: str | None = None,
    entities: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "source_id": source_id,
        "task": "task1_v6_relation_desc",
        "system": SYSTEM_PROMPT,
        "instruction": RELATION_DESC_INSTRUCTION,
        "input": build_relation_desc_input(passage, subject, obj, evidence=evidence, entities=entities),
        "output": json.dumps(output, ensure_ascii=False, separators=(",", ":")),
    }


def parse_relation_desc_output(text: str) -> dict[str, Any]:
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        return {"has_relation": False, "description": "", "evidence": ""}
    has_relation = bool(obj.get("has_relation", False))
    desc = str(obj.get("description", "")).strip()
    evidence = str(obj.get("evidence", "")).strip()
    if not has_relation or not desc:
        return {"has_relation": False, "description": "", "evidence": evidence}
    return {"has_relation": True, "description": desc, "evidence": evidence}


def extract_json_object(text: str) -> Any:
    cleaned = str(text or "").replace("<|im_end|>", "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        return obj
    return {}


def same_sentence_pairs(passage: str, entities: list[str], max_pairs: int) -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sentence in iter_sentences(clean_passage(passage)):
        present = [entity for entity in entities if entity and entity in sentence]
        if len(present) < 2:
            continue
        present = sorted(present, key=lambda ent: sentence.find(ent))
        for i, subject in enumerate(present):
            for j, obj in enumerate(present):
                if i == j:
                    continue
                key = (normalize_text(subject), normalize_text(obj))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((subject, obj, sentence[:220]))
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def is_bad_description(description: str) -> bool:
    desc = str(description or "").strip()
    if not desc:
        return True
    if len(desc) > 42:
        return True
    if any(token in desc for token in ("，且", "并且", "以及", "包括", "等", "；")) and len(desc) > 16:
        return True
    return False
