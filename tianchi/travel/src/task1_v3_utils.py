from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SYSTEM_PROMPT = "你是文旅知识图谱信息抽取模型。严格遵守标注准则，只输出合法 JSON。"

ANNOTATION_GUIDE = (
    "标注准则：\n"
    "1. 只抽细粒度有效实体，优先覆盖景区景点、地名机构、历史事件、历史人物、"
    "民族民俗、非遗技艺、传统音乐/戏曲/节庆、特色食品、建筑/文物/自然景观、"
    "作品名、时间节点和文旅领域专有概念。\n"
    "2. 过滤没有具体指向的泛化类别词，例如：文学作品、地方名人、历史人物、"
    "传统美食、景区大门、建筑景点、民俗活动、文化价值。\n"
    "3. 允许输出文本明确归纳出的规范化实体或概念化短语，即使它不是原文连续子串。\n"
    "4. 实体应短而稳定，不输出解释句、长描述或带主观评价的短语。\n"
    "5. 关系三元组必须有文本依据，subject 和 object 必须能对应到输出实体；"
    "description 必须为简洁谓词短语，优先使用如 位于、创办、发生时间、又称、作者为 这类精炼表述，"
    "禁止解释性长句、百科式描述或多 object 拼接。"
)

ENTITY_INSTRUCTION = (
    "请从给定文本中抽取细粒度有效实体。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"entities":["实体1","实体2"]}'
)

JOINT_INSTRUCTION = (
    "请从给定文本中同时抽取细粒度有效实体和实体关系三元组。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"entities":[...],"relations":[{"subject":"...","description":"...","object":"..."}]}'
)

ENTITY_JUDGE_INSTRUCTION = (
    "请逐一判断候选实体是否应作为文旅知识图谱的细粒度有效实体保留，并给出规范写法。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"judgements":[{"entity":"候选","keep":true,"canonical":"规范实体"}]}'
)

ENTITY_REPAIR_INSTRUCTION = (
    "请根据给定文本修正候选实体：删除泛化词、噪声词和无依据实体，补充遗漏关键实体，"
    "统一同义实体写法。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"entities":[...]}'
)

RELATION_PAIR_INSTRUCTION = (
    "请判断给定 subject 与 object 在文本中是否存在应提交的知识图谱关系。"
    "若存在，输出贴近训练集金标风格的 description 和最短文本证据；若不存在，has_relation=false。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"has_relation":true,"description":"...","evidence":"..."}'
)

RELATION_CANONICAL_INSTRUCTION = (
    "请把候选关系改写为更贴近训练集金标风格的三元组。"
    "不要扩写百科解释，不要把多个 object 合并到一个 description。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"subject":"...","description":"...","object":"..."}'
)

RELATION_REPAIR_INSTRUCTION = (
    "请根据文本、最终实体和候选关系，删除无依据、端点错误、重复或描述过泛的关系，"
    "保留可提交的关系三元组。\n"
    f"{ANNOTATION_GUIDE}\n"
    '输出格式：{"relations":[{"subject":"...","description":"...","object":"..."}]}'
)

GENERIC_NEGATIVES = [
    "文学作品",
    "地方名人",
    "景区大门",
    "历史人物",
    "传统美食",
    "建筑景点",
    "自然景观",
    "民俗活动",
    "文化价值",
    "艺术价值",
    "研究价值",
    "旅游资源",
    "文旅资源",
    "文化遗产",
    "非遗项目",
    "传统文化",
    "历史文化",
    "当地居民",
    "游客",
    "人们",
]

NOISY_ENTITIES = set(GENERIC_NEGATIVES)
TAG_RE = re.compile(r"TAG标签耗时：?\s*[0-9.]+\s*秒")
SPACE_RE = re.compile(r"[ \t]+")
SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
DATE_RE = re.compile(r"\d{3,4}年(?:\d{1,2}月(?:\d{1,2}日)?)?")
AMOUNT_RE = re.compile(r"^[0-9０-９]+\s*(?:金|元|岁|亩|米|厘米|公里|件|个|处|座|幅|首|年时间)$")
PURE_NUMBER_RE = re.compile(r"^[0-9０-９]+(?:\.[0-9０-９]+)?$")
ONE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]$")
PLACEHOLDER_RE = re.compile(r"^(?:entity|item|实体|关系)[0-9０-９]*$", re.IGNORECASE)


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_passage(text: Any) -> str:
    passage = str(text or "").replace("\u3000", " ")
    passage = TAG_RE.sub("", passage)
    passage = "\n".join(SPACE_RE.sub(" ", line).strip() for line in passage.splitlines())
    passage = re.sub(r"\n{3,}", "\n\n", passage)
    return passage.strip()


def normalize_text(text: Any) -> str:
    s = str(text or "").strip().translate({0x3000: 0x20})
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    return re.sub(r"\s+", "", s)


def clean_text(value: Any) -> str:
    return str(value).strip().replace("\u3000", " ") if value is not None else ""


def unique_strings(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = clean_text(value)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def normalize_relations(values: Iterable[Any]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    result: list[dict[str, str]] = []
    for value in values:
        if not isinstance(value, dict):
            continue
        subject = clean_text(value.get("subject", ""))
        description = clean_text(value.get("description", ""))
        obj = clean_text(value.get("object", ""))
        if not subject or not description or not obj or subject == obj:
            continue
        key = (subject, description, obj)
        if key in seen:
            continue
        seen.add(key)
        result.append({"subject": subject, "description": description, "object": obj})
    return result


def relation_key(relation: dict[str, Any]) -> tuple[str, str, str]:
    return (
        normalize_text(relation.get("subject", "")),
        normalize_text(relation.get("description", "")),
        normalize_text(relation.get("object", "")),
    )


def pair_key(subject: Any, obj: Any) -> tuple[str, str]:
    return normalize_text(subject), normalize_text(obj)


def iter_sentences(text: str) -> list[str]:
    return [m.group(0).strip() for m in SENTENCE_RE.finditer(text) if m.group(0).strip()]


def find_evidence(passage: str, subject: str, obj: str) -> str:
    sentences = iter_sentences(passage)
    for sentence in sentences:
        if subject in sentence and obj in sentence:
            return sentence[:220]
    for sentence in sentences:
        if subject in sentence or obj in sentence:
            return sentence[:220]
    return passage[:220]


def entities_in_text(entities: Iterable[str], text: str) -> list[str]:
    return [entity for entity in entities if entity and entity in text]


def is_valid_entity(entity: str, passage: str, train_entities: set[str] | None = None) -> bool:
    train_entities = train_entities or set()
    if entity in train_entities:
        return True
    if entity in NOISY_ENTITIES:
        return False
    if AMOUNT_RE.fullmatch(entity) or PURE_NUMBER_RE.fullmatch(entity):
        return False
    if ONE_CJK_RE.fullmatch(entity):
        return False
    if len(entity) > 40:
        return False
    if not CJK_RE.search(entity):
        return False
    if entity in passage:
        return True
    return 2 <= len(entity) <= 30


def extract_json_object(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    decoder = json.JSONDecoder()
    fallback: Any = None
    for index, char in enumerate(cleaned):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if _is_placeholder_payload(obj):
            fallback = fallback or obj
            continue
        return obj
    return fallback if fallback is not None else {}


def _is_placeholder_payload(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    values = obj.get("entities")
    if not isinstance(values, list) or not values:
        return False
    string_values = [v for v in values if isinstance(v, str)]
    return bool(string_values) and all(PLACEHOLDER_RE.fullmatch(v.strip()) for v in string_values)


def prf(tp: int, pred: int, gold: int) -> tuple[float, float, float]:
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def set_f1(pred: Iterable[Any], gold: Iterable[Any]) -> tuple[float, float, float]:
    pred_set = set(pred)
    gold_set = set(gold)
    return prf(len(pred_set & gold_set), len(pred_set), len(gold_set))


def description_bank(relations: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    counter = Counter(clean_text(rel.get("description", "")) for rel in relations)
    return [
        {"description": desc, "count": count}
        for desc, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if desc
    ]
