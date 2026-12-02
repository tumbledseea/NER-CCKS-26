from __future__ import annotations

"""Task1 multi-view prompt/output helpers.

The same view definitions are used for SFT data construction, inference prompt
construction, and prediction parsing so the MvE path stays train/infer aligned.
"""

from collections import defaultdict
from typing import Any


DEFAULT_VIEWS = ("standard", "triples", "subject_groups", "object_groups")


def build_view_instruction(view: str, annotation_guide: str) -> str:
    if view == "standard":
        return (
            "请从给定文本中同时抽取细粒度有效实体和实体关系三元组。\n"
            f"{annotation_guide}\n"
            '输出格式：{"entities":[...],"relations":[{"subject":"...","description":"...","object":"..."}]}'
        )
    if view == "triples":
        return (
            "请从给定文本中抽取细粒度有效实体和三元组数组。"
            "三元组数组每项严格按 [subject, description, object] 顺序输出。\n"
            f"{annotation_guide}\n"
            '输出格式：{"entities":[...],"triples":[["subject","description","object"]]}'
        )
    if view == "subject_groups":
        return (
            "请从给定文本中抽取细粒度有效实体，并按 subject 对关系分组。"
            "每个 subject 下列出 description 与 object。\n"
            f"{annotation_guide}\n"
            '输出格式：{"entities":[...],"relation_groups":[{"subject":"...","items":[{"description":"...","object":"..."}]}]}'
        )
    if view == "object_groups":
        return (
            "请从给定文本中抽取细粒度有效实体，并按 object 反向组织关系。"
            "每个 object 下列出对应 subject 与 description，最终仍表示 subject-description-object 关系。\n"
            f"{annotation_guide}\n"
            '输出格式：{"entities":[...],"object_relations":[{"object":"...","items":[{"subject":"...","description":"..."}]}]}'
        )
    raise ValueError(f"unknown Task1 MvE view: {view}")


def view_json_schema(view: str) -> dict[str, Any]:
    """JSON Schema for a view's expected output, used for vLLM structural guided decoding.

    Only constrains structure (keys/types), never description text content, so it is
    safe w.r.t. the exact-match scoring of relation descriptions.
    """
    entities = {"type": "array", "items": {"type": "string"}}
    if view == "standard":
        rel = {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "object": {"type": "string"},
            },
            "required": ["subject", "description", "object"],
        }
        return {
            "type": "object",
            "properties": {"entities": entities, "relations": {"type": "array", "items": rel}},
            "required": ["entities", "relations"],
        }
    if view == "triples":
        return {
            "type": "object",
            "properties": {
                "entities": entities,
                "triples": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
            },
            "required": ["entities", "triples"],
        }
    if view == "subject_groups":
        item = {
            "type": "object",
            "properties": {"description": {"type": "string"}, "object": {"type": "string"}},
            "required": ["description", "object"],
        }
        group = {
            "type": "object",
            "properties": {"subject": {"type": "string"}, "items": {"type": "array", "items": item}},
            "required": ["subject", "items"],
        }
        return {
            "type": "object",
            "properties": {"entities": entities, "relation_groups": {"type": "array", "items": group}},
            "required": ["entities", "relation_groups"],
        }
    if view == "object_groups":
        item = {
            "type": "object",
            "properties": {"subject": {"type": "string"}, "description": {"type": "string"}},
            "required": ["subject", "description"],
        }
        group = {
            "type": "object",
            "properties": {"object": {"type": "string"}, "items": {"type": "array", "items": item}},
            "required": ["object", "items"],
        }
        return {
            "type": "object",
            "properties": {"entities": entities, "object_relations": {"type": "array", "items": group}},
            "required": ["entities", "object_relations"],
        }
    raise ValueError(f"unknown Task1 MvE view: {view}")


def standard_to_view_payload(view: str, entities: list[str], relations: list[dict[str, Any]]) -> dict[str, Any]:
    clean_relations = normalize_relations(relations)
    if view == "standard":
        return {"entities": entities, "relations": clean_relations}
    if view == "triples":
        return {
            "entities": entities,
            "triples": [
                [rel["subject"], rel["description"], rel["object"]]
                for rel in clean_relations
            ],
        }
    if view == "subject_groups":
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for rel in clean_relations:
            grouped[rel["subject"]].append({"description": rel["description"], "object": rel["object"]})
        return {
            "entities": entities,
            "relation_groups": [
                {"subject": subject, "items": items}
                for subject, items in grouped.items()
            ],
        }
    if view == "object_groups":
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for rel in clean_relations:
            grouped[rel["object"]].append({"subject": rel["subject"], "description": rel["description"]})
        return {
            "entities": entities,
            "object_relations": [
                {"object": obj, "items": items}
                for obj, items in grouped.items()
            ],
        }
    raise ValueError(f"unknown Task1 MvE view: {view}")


def parse_view_payload(view: str, obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {"entities": [], "relations": []}

    entities = clean_entities(obj.get("entities", []))
    relations: list[dict[str, str]] = []

    # Be liberal at parse time: models sometimes answer in a different valid
    # view than requested. Parse all known fields and deduplicate.
    relations.extend(normalize_relations(obj.get("relations", [])))

    for triple in obj.get("triples", []) or []:
        if isinstance(triple, (list, tuple)) and len(triple) >= 3:
            relations.append({
                "subject": str(triple[0]).strip(),
                "description": str(triple[1]).strip(),
                "object": str(triple[2]).strip(),
            })
        elif isinstance(triple, dict):
            relations.extend(normalize_relations([triple]))

    for group in obj.get("relation_groups", []) or []:
        if not isinstance(group, dict):
            continue
        subject = str(group.get("subject", "")).strip()
        for item in group.get("items", []) or []:
            if not isinstance(item, dict):
                continue
            relations.append({
                "subject": subject,
                "description": str(item.get("description", "")).strip(),
                "object": str(item.get("object", "")).strip(),
            })

    for group in obj.get("object_relations", []) or []:
        if not isinstance(group, dict):
            continue
        obj_name = str(group.get("object", "")).strip()
        for item in group.get("items", []) or []:
            if not isinstance(item, dict):
                continue
            relations.append({
                "subject": str(item.get("subject", "")).strip(),
                "description": str(item.get("description", "")).strip(),
                "object": obj_name,
            })

    return {"entities": entities, "relations": normalize_relations(relations)}


def clean_entities(values: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def normalize_relations(values: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for value in values or []:
        if not isinstance(value, dict):
            continue
        subject = str(value.get("subject", "")).strip()
        description = str(value.get("description", "")).strip()
        obj = str(value.get("object", "")).strip()
        if not subject or not description or not obj or subject == obj:
            continue
        key = (subject, description, obj)
        if key in seen:
            continue
        seen.add(key)
        out.append({"subject": subject, "description": description, "object": obj})
    return out
