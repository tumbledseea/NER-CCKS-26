from __future__ import annotations

"""Build Stage-2 relation candidate pairs for the 32B relation/desc expert."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task1_v3_utils import clean_passage, find_evidence, normalize_text
from task1_relation_desc_common import (
    RELATION_DESC_INSTRUCTION,
    RELATION_DESC_JSON_SCHEMA,
    build_relation_desc_input,
    same_sentence_pairs,
)
from task1_v3_utils import SYSTEM_PROMPT


PATTERN_RE = re.compile(r"(位于|地处|坐落|隶属|属于|又称|别称|原名|古名|创办|作者|出生|逝世|建于|始建|发生|时间|地点|位于)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build relation candidate prompts for 32B expert.")
    parser.add_argument("--test_file", default="tianchi/travel/test_b.jsonl")
    parser.add_argument("--stage1_file", required=True)
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/data/test_b/task1_relation_candidates")
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--max_pairs_per_doc", type=int, default=100)
    parser.add_argument("--max_same_sentence_pairs", type=int, default=80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = args.split_name or Path(args.test_file).stem
    safe_split = safe_name(split)
    dataset_name = args.dataset_name or f"travel_task1_v6_{safe_split}_relation_candidates"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    passages = {
        str(row["id"]): clean_passage(row.get("passage", ""))
        for row in read_jsonl(args.test_file)
        if "passage" in row
    }
    stage1_rows = [row for row in read_jsonl(args.stage1_file) if str(row.get("id")) in passages]

    records: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    for row in stage1_rows:
        rid = str(row["id"])
        passage = passages[rid]
        entities = [str(entity).strip() for entity in row.get("entities", []) if str(entity).strip()]
        candidates = build_candidates(
            passage=passage,
            entities=entities,
            rough_relations=row.get("relations", []),
            max_pairs=args.max_pairs_per_doc,
            max_same_sentence_pairs=args.max_same_sentence_pairs,
        )
        for idx, item in enumerate(candidates):
            cid = f"{rid}__cand_{idx:04d}"
            subject, obj, evidence, source = item
            records.append({
                "id": cid,
                "source_id": rid,
                "task": "task1_v6_relation_desc_predict",
                "system": SYSTEM_PROMPT,
                "instruction": RELATION_DESC_INSTRUCTION,
                "input": build_relation_desc_input(passage, subject, obj, evidence=evidence, entities=entities),
                "output": "{}",
            })
            index_rows.append({
                "id": cid,
                "source_id": rid,
                "subject": subject,
                "object": obj,
                "evidence": evidence,
                "source": source,
            })

    predict_file = out_dir / f"task1_{safe_split}_relation_candidates.jsonl"
    index_file = out_dir / f"task1_{safe_split}_relation_candidates_index.jsonl"
    info_file = out_dir / "dataset_info.json"
    write_jsonl(predict_file, records)
    write_jsonl(index_file, index_rows)
    register_dataset(info_file, dataset_name, predict_file.name)
    schema_file = predict_file.with_name(predict_file.stem + ".schema.json")
    schema_file.write_text(
        json.dumps(RELATION_DESC_JSON_SCHEMA, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"wrote relation candidate prompts: {predict_file} rows={len(records)}")
    print(f"wrote candidate index: {index_file} rows={len(index_rows)}")
    print(f"registered dataset: {dataset_name} in {info_file}")
    print(f"wrote relation-desc schema for guided decoding: {schema_file}")


def build_candidates(
    passage: str,
    entities: list[str],
    rough_relations: list[dict[str, Any]],
    max_pairs: int,
    max_same_sentence_pairs: int,
) -> list[tuple[str, str, str, str]]:
    candidates: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    entity_norms = {normalize_text(entity): entity for entity in entities}

    def add(subject: str, obj: str, evidence: str, source: str) -> None:
        if not subject or not obj or subject == obj:
            return
        skey, okey = normalize_text(subject), normalize_text(obj)
        if skey not in entity_norms or okey not in entity_norms:
            return
        key = (skey, okey)
        if key in seen:
            return
        seen.add(key)
        candidates.append((entity_norms[skey], entity_norms[okey], evidence, source))

    for rel in rough_relations or []:
        if not isinstance(rel, dict):
            continue
        subject = str(rel.get("subject", "")).strip()
        obj = str(rel.get("object", "")).strip()
        evidence = find_evidence(passage, subject, obj)
        add(subject, obj, evidence, "rough_endpoint")
        add(obj, subject, evidence, "rough_endpoint_reverse")
        if len(candidates) >= max_pairs:
            return candidates[:max_pairs]

    for subject, obj, evidence in same_sentence_pairs(passage, entities, max_same_sentence_pairs):
        source = "pattern_same_sentence" if PATTERN_RE.search(evidence) else "same_sentence"
        add(subject, obj, evidence, source)
        if PATTERN_RE.search(evidence):
            add(obj, subject, evidence, "pattern_same_sentence_reverse")
        if len(candidates) >= max_pairs:
            break

    return candidates[:max_pairs]


def register_dataset(info_file: Path, dataset_name: str, file_name: str) -> None:
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    info[dataset_name] = {
        "file_name": file_name,
        "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
    }
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_") or "predict"


if __name__ == "__main__":
    main()
