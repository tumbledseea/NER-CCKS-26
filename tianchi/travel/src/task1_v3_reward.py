from __future__ import annotations

from typing import Any

from task1_v3_utils import extract_json_object, normalize_text, relation_key, set_f1

THINKING_MARKERS = ("<think", "</think", "思考过程", "分析过程")


def score_completion(completion: str, sample: dict[str, Any]) -> dict[str, float]:
    if has_thinking_trace(completion):
        return {
            "total": 0.0,
            "format": 0.0,
            "task": 0.0,
            "brevity": 0.0,
            "no_think": 0.0,
        }

    obj = extract_json_object(completion)
    format_score = 1.0 if isinstance(obj, dict) else 0.0
    task = sample.get("task", "")

    if task == "relation_pair":
        task_score = score_relation_pair(obj, sample) if isinstance(obj, dict) else 0.0
    elif task == "entity":
        task_score = score_entities(obj, sample) if isinstance(obj, dict) else 0.0
    elif task in {"joint", "relation_repair"}:
        task_score = score_joint(obj, sample) if isinstance(obj, dict) else 0.0
    else:
        task_score = 0.0

    brevity = brevity_score(completion)
    total = 0.15 * format_score + 0.80 * task_score + 0.05 * brevity
    return {
        "total": total,
        "format": format_score,
        "task": task_score,
        "brevity": brevity,
        "no_think": 1.0,
    }


def score_entities(obj: dict, sample: dict[str, Any]) -> float:
    pred_entities = [normalize_text(x) for x in obj.get("entities", []) if normalize_text(x)]
    gold_entities = [normalize_text(x) for x in sample.get("gold_entities", []) if normalize_text(x)]
    return set_f1(pred_entities, gold_entities)[2]


def score_joint(obj: dict, sample: dict[str, Any]) -> float:
    entity_f1 = score_entities(obj, sample)
    pred_relations = [relation_key(rel) for rel in obj.get("relations", []) if isinstance(rel, dict)]
    gold_relations = [relation_key(rel) for rel in sample.get("gold_relations", []) if isinstance(rel, dict)]
    relation_f1 = set_f1(pred_relations, gold_relations)[2]
    if sample.get("task") == "relation_repair":
        return relation_f1
    return 0.45 * entity_f1 + 0.55 * relation_f1


def score_relation_pair(obj: dict, sample: dict[str, Any]) -> float:
    gold_has_relation = bool(sample.get("gold_has_relation"))
    pred_has_relation = bool(obj.get("has_relation"))
    if pred_has_relation != gold_has_relation:
        return 0.0
    if not gold_has_relation:
        return 1.0

    pred_description = normalize_text(obj.get("description", ""))
    gold_description = normalize_text(sample.get("gold_description", ""))
    if pred_description == gold_description:
        return 1.0
    if pred_description and gold_description and (pred_description in gold_description or gold_description in pred_description):
        return 0.6
    return 0.25


def brevity_score(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return 0.0
    if has_thinking_trace(stripped):
        return 0.0
    if stripped.startswith("```") or "```" in stripped:
        return 0.0
    if len(stripped) > 5000:
        return 0.0
    return 1.0


def has_thinking_trace(text: str) -> bool:
    lowered = str(text).lower()
    return any(marker in lowered for marker in THINKING_MARKERS)


def batch_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    scores: list[float] = []
    for index, completion in enumerate(completions):
        text = completion_to_text(completion)
        sample = {key: values[index] for key, values in kwargs.items() if isinstance(values, list) and index < len(values)}
        scores.append(score_completion(text, sample)["total"])
    return scores


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", completion.get("text", "")))
    return str(completion)
