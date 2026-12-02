from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from task1_v3_utils import (
    DATE_RE,
    ENTITY_INSTRUCTION,
    ENTITY_JUDGE_INSTRUCTION,
    ENTITY_REPAIR_INSTRUCTION,
    GENERIC_NEGATIVES,
    JOINT_INSTRUCTION,
    RELATION_CANONICAL_INSTRUCTION,
    RELATION_PAIR_INSTRUCTION,
    RELATION_REPAIR_INSTRUCTION,
    SYSTEM_PROMPT,
    clean_passage,
    description_bank,
    entities_in_text,
    find_evidence,
    iter_sentences,
    normalize_relations,
    pair_key,
    read_jsonl,
    relation_key,
    unique_strings,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Travel Task1 v3 SFT and GRPO datasets.")
    parser.add_argument("--train_file", default="train.jsonl")
    parser.add_argument("--test_file", default="test_a.jsonl")
    parser.add_argument("--output_dir", default="data")
    parser.add_argument("--dataset_info_file", default="data/dataset_info.json")
    parser.add_argument("--dataset_prefix", default="travel_task1_v3")
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--dev_ratio", type=float, default=0.2)
    parser.add_argument("--window_size", type=int, default=900)
    parser.add_argument("--stride", type=int, default=520)
    parser.add_argument("--max_windows_per_doc", type=int, default=3)
    parser.add_argument("--negatives_per_positive", type=int, default=2)
    parser.add_argument("--max_pair_prompts_per_doc", type=int, default=120)
    parser.add_argument("--entity_oversample", type=int, default=8,
                        help="Duplicate entity/joint extraction rows N times in train split "
                             "(entity F1 carries 0.6 of Task1 score, so oversample it)")
    parser.add_argument("--with-grpo", dest="with_grpo", action="store_true",
                        help="Also write the GRPO train/dev datasets (~51MB). Off by default "
                             "since GRPO is optional; pass this only when training GRPO.")
    return parser.parse_args()


# Tasks that directly train the entity-extraction skill measured at eval time.
ENTITY_FOCUS_TASKS = {
    "task1_v3_entity_extract",
    "task1_v3_joint_extract",
    "task1_v3_entity_repair",
    "task1_v3_entity_judge",
}


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)

    train_rows = [
        row
        for row in read_jsonl(args.train_file)
        if "passage" in row and "entities" in row and "relations" in row
    ]
    test_rows = [row for row in read_jsonl(args.test_file) if "passage" in row]
    train_ids, dev_ids = split_source_ids([str(row["id"]) for row in train_rows], args.dev_ratio, rng)

    prepared = [prepare_row(row) for row in train_rows]
    sft_rows, grpo_rows, desc_rows = build_training_rows(prepared, args, rng)
    sft_train = [row for row in sft_rows if row["source_id"] in train_ids]
    sft_dev = [row for row in sft_rows if row["source_id"] in dev_ids]

    # Oversample entity-focused tasks in the TRAIN split only (not dev/all).
    # Entity F1 carries 0.6 of the Task1 score but only ~1% of raw rows teach it.
    if args.entity_oversample > 1:
        sft_train = oversample_entity_tasks(sft_train, args.entity_oversample)
    grpo_train = [row for row in grpo_rows if row["source_id"] in train_ids]
    grpo_dev = [row for row in grpo_rows if row["source_id"] in dev_ids]
    test_clean = build_clean_test_rows(test_rows)

    files = {
        f"{args.dataset_prefix}_sft_train": output_dir / "task1_v3_sft_train.jsonl",
        f"{args.dataset_prefix}_sft_dev": output_dir / "task1_v3_sft_dev.jsonl",
        f"{args.dataset_prefix}_sft_all": output_dir / "task1_v3_sft_all.jsonl",
    }
    write_jsonl(files[f"{args.dataset_prefix}_sft_train"], sft_train)
    write_jsonl(files[f"{args.dataset_prefix}_sft_dev"], sft_dev)
    write_jsonl(files[f"{args.dataset_prefix}_sft_all"], sft_rows)
    # GRPO datasets are large (~51MB) and only needed for the optional GRPO
    # stage -- skip them unless explicitly requested.
    if args.with_grpo:
        write_jsonl(output_dir / "task1_v3_grpo_train.jsonl", grpo_train)
        write_jsonl(output_dir / "task1_v3_grpo_dev.jsonl", grpo_dev)
    # NOTE: description_bank and test_clean are intentionally NOT written --
    # nothing downstream consumes them. Their stats are still printed below.

    update_dataset_info(args.dataset_info_file, files)
    print_report(prepared, sft_rows, sft_train, sft_dev, grpo_train, grpo_dev, test_clean, desc_rows)


def oversample_entity_tasks(rows: list[dict], factor: int) -> list[dict]:
    """Duplicate entity-focused task rows `factor` times; keep others once."""
    result: list[dict] = []
    for row in rows:
        if row.get("task") in ENTITY_FOCUS_TASKS:
            for k in range(factor):
                if k == 0:
                    result.append(row)
                else:
                    dup = dict(row)
                    dup["id"] = f"{row['id']}__os{k}"
                    result.append(dup)
        else:
            result.append(row)
    return result


def split_source_ids(source_ids: list[str], dev_ratio: float, rng: random.Random) -> tuple[set[str], set[str]]:
    ids = sorted(set(source_ids))
    rng.shuffle(ids)
    dev_count = max(1, int(round(len(ids) * dev_ratio))) if len(ids) > 1 else 0
    return set(ids[dev_count:]), set(ids[:dev_count])


def prepare_row(row: dict) -> dict:
    passage = clean_passage(row.get("passage", ""))
    entities = unique_strings(row.get("entities", []))
    relations = normalize_relations(row.get("relations", []))
    return {
        "id": str(row["id"]),
        "passage": passage,
        "entities": entities,
        "relations": relations,
    }


def build_training_rows(rows: list[dict], args: argparse.Namespace, rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    sft_rows: list[dict] = []
    grpo_rows: list[dict] = []
    all_relations: list[dict[str, str]] = []

    for row in rows:
        variants = make_text_variants(row, args)
        for variant_name, passage, entities, relations in variants:
            base_id = f"{row['id']}__{variant_name}"
            relation_pairs = make_relation_pair_examples(
                passage,
                entities,
                relations,
                rng,
                negatives_per_positive=args.negatives_per_positive,
            )
            sft_rows.extend(make_sft_records(base_id, row["id"], passage, entities, relations, relation_pairs, rng))
            grpo_rows.extend(make_grpo_records(base_id, row["id"], passage, entities, relations, relation_pairs))
            all_relations.extend(relations)

    desc_rows = description_bank(all_relations)
    return sft_rows, grpo_rows, desc_rows


def make_text_variants(row: dict, args: argparse.Namespace) -> list[tuple[str, str, list[str], list[dict[str, str]]]]:
    variants = [("full", row["passage"], row["entities"], row["relations"])]
    for index, window in enumerate(
        iter_windows(row["passage"], args.window_size, args.stride, args.max_windows_per_doc),
        start=1,
    ):
        entities = entities_in_text(row["entities"], window)
        if len(entities) < 3:
            continue
        entity_set = set(entities)
        relations = [
            rel
            for rel in row["relations"]
            if rel["subject"] in entity_set and rel["object"] in entity_set
        ]
        if relations:
            variants.append((f"window{index}", window, entities, relations))
    return variants


def iter_windows(text: str, window_size: int, stride: int, max_windows: int) -> list[str]:
    if window_size <= 0 or len(text) <= window_size:
        return []
    windows: list[str] = []
    start = 0
    while start < len(text) and len(windows) < max_windows:
        end = min(len(text), start + window_size)
        if end < len(text):
            boundary = max(text.rfind(mark, start, end) for mark in "。！？；\n")
            if boundary >= start + int(window_size * 0.65):
                end = boundary + 1
        window = text[start:end].strip()
        if window:
            windows.append(window)
        start += max(1, stride)
    return windows


def make_relation_pair_examples(
    passage: str,
    entities: list[str],
    relations: list[dict[str, str]],
    rng: random.Random,
    *,
    negatives_per_positive: int,
) -> list[dict[str, Any]]:
    positives = [
        {
            "subject": rel["subject"],
            "object": rel["object"],
            "has_relation": True,
            "description": rel["description"],
            "evidence": find_evidence(passage, rel["subject"], rel["object"]),
            "negative_type": "",
        }
        for rel in relations
    ]
    gold_pairs = {pair_key(rel["subject"], rel["object"]) for rel in relations}

    negative_candidates: list[dict[str, Any]] = []
    for rel in relations:
        if pair_key(rel["object"], rel["subject"]) not in gold_pairs and rel["object"] != rel["subject"]:
            negative_candidates.append(
                {
                    "subject": rel["object"],
                    "object": rel["subject"],
                    "has_relation": False,
                    "description": "",
                    "evidence": find_evidence(passage, rel["object"], rel["subject"]),
                    "negative_type": "reverse",
                }
            )

    sentence_pairs = sentence_entity_pairs(passage, entities)
    for subject, obj in sentence_pairs:
        if pair_key(subject, obj) in gold_pairs or subject == obj:
            continue
        negative_candidates.append(
            {
                "subject": subject,
                "object": obj,
                "has_relation": False,
                "description": "",
                "evidence": find_evidence(passage, subject, obj),
                "negative_type": "same_sentence",
            }
        )

    for subject, obj in random_entity_pairs(entities, rng, max_pairs=max(20, len(relations) * 4)):
        if pair_key(subject, obj) in gold_pairs or subject == obj:
            continue
        negative_candidates.append(
            {
                "subject": subject,
                "object": obj,
                "has_relation": False,
                "description": "",
                "evidence": find_evidence(passage, subject, obj),
                "negative_type": "random",
            }
        )

    negatives = dedupe_pairs(negative_candidates)
    rng.shuffle(negatives)
    keep_negative_count = min(len(negatives), max(1, len(positives) * negatives_per_positive))
    return positives + negatives[:keep_negative_count]


def sentence_entity_pairs(passage: str, entities: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sentence in iter_sentences(passage):
        present = [entity for entity in entities if entity in sentence]
        if len(present) > 12:
            present = present[:12]
        for i, subject in enumerate(present):
            for j, obj in enumerate(present):
                if i == j:
                    continue
                key = (subject, obj)
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
    return pairs


def random_entity_pairs(entities: list[str], rng: random.Random, max_pairs: int) -> list[tuple[str, str]]:
    if len(entities) < 2:
        return []
    pairs: list[tuple[str, str]] = []
    attempts = 0
    while len(pairs) < max_pairs and attempts < max_pairs * 5:
        subject, obj = rng.sample(entities, 2)
        pair = (subject, obj)
        if pair not in pairs:
            pairs.append(pair)
        attempts += 1
    return pairs


def dedupe_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, Any]] = []
    for row in rows:
        key = pair_key(row["subject"], row["object"])
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def make_sft_records(
    base_id: str,
    source_id: str,
    passage: str,
    entities: list[str],
    relations: list[dict[str, str]],
    relation_pairs: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict]:
    judge_candidates = make_judge_candidates(entities, passage, rng)
    records = [
        sft_record(
            f"{base_id}__entity",
            source_id,
            "task1_v3_entity_extract",
            ENTITY_INSTRUCTION,
            f"文本：\n{passage}",
            {"entities": entities},
        ),
        sft_record(
            f"{base_id}__joint",
            source_id,
            "task1_v3_joint_extract",
            JOINT_INSTRUCTION,
            f"文本：\n{passage}",
            {"entities": entities, "relations": relations},
        ),
        sft_record(
            f"{base_id}__entity_judge",
            source_id,
            "task1_v3_entity_judge",
            ENTITY_JUDGE_INSTRUCTION,
            f"文本：\n{passage}\n\n候选实体：\n{json.dumps(judge_candidates, ensure_ascii=False)}",
            make_judge_output(entities, judge_candidates),
        ),
        sft_record(
            f"{base_id}__entity_repair",
            source_id,
            "task1_v3_entity_repair",
            ENTITY_REPAIR_INSTRUCTION,
            f"文本：\n{passage}\n\n候选实体：\n{json.dumps(make_noisy_entities(entities, passage, rng), ensure_ascii=False)}",
            {"entities": entities},
        ),
        sft_record(
            f"{base_id}__relation_repair",
            source_id,
            "task1_v3_relation_repair",
            RELATION_REPAIR_INSTRUCTION,
            make_relation_repair_input(passage, entities, relations, relation_pairs, rng),
            {"relations": relations},
        ),
    ]

    for index, pair in enumerate(relation_pairs):
        records.append(
            sft_record(
                f"{base_id}__relation_pair_{index:04d}",
                source_id,
                "task1_v3_relation_pair",
                RELATION_PAIR_INSTRUCTION,
                make_relation_pair_input(passage, pair),
                {
                    "has_relation": pair["has_relation"],
                    "description": pair["description"],
                    "evidence": pair["evidence"] if pair["has_relation"] else "",
                },
            )
        )
        if pair["has_relation"]:
            records.append(
                sft_record(
                    f"{base_id}__relation_canonical_{index:04d}",
                    source_id,
                    "task1_v3_relation_canonical",
                    RELATION_CANONICAL_INSTRUCTION,
                    make_relation_canonical_input(passage, pair),
                    {
                        "subject": pair["subject"],
                        "description": pair["description"],
                        "object": pair["object"],
                    },
                )
            )
    return records


def sft_record(
    row_id: str,
    source_id: str,
    task: str,
    instruction: str,
    input_text: str,
    output_obj: dict,
) -> dict:
    return {
        "id": row_id,
        "source_id": source_id,
        "task": task,
        "system": SYSTEM_PROMPT,
        "instruction": instruction,
        "input": input_text,
        "output": json.dumps(output_obj, ensure_ascii=False, separators=(",", ":")),
    }


def make_judge_candidates(entities: list[str], passage: str, rng: random.Random) -> list[str]:
    positives = entities if len(entities) <= 36 else rng.sample(entities, 36)
    negatives = [term for term in GENERIC_NEGATIVES if term not in entities]
    negatives.extend([m.group(0) for m in DATE_RE.finditer(passage) if m.group(0) not in entities])
    negatives = unique_strings(negatives)
    if len(negatives) > 16:
        negatives = rng.sample(negatives, 16)
    candidates = unique_strings(list(positives) + negatives)
    rng.shuffle(candidates)
    return candidates


def make_judge_output(entities: list[str], candidates: list[str]) -> dict:
    gold = set(entities)
    return {
        "judgements": [
            {"entity": item, "keep": item in gold, "canonical": item if item in gold else ""}
            for item in candidates
        ]
    }


def make_noisy_entities(entities: list[str], passage: str, rng: random.Random) -> list[str]:
    draft = list(entities)
    if len(draft) > 5:
        drop_count = max(1, int(round(len(draft) * rng.uniform(0.08, 0.18))))
        dropped = set(rng.sample(draft, min(drop_count, len(draft))))
        draft = [entity for entity in draft if entity not in dropped]
    noise = [term for term in GENERIC_NEGATIVES if term not in entities]
    noise.extend([m.group(0) for m in DATE_RE.finditer(passage) if m.group(0) not in entities])
    if noise:
        draft.extend(rng.sample(unique_strings(noise), min(4, len(unique_strings(noise)))))
    rng.shuffle(draft)
    return unique_strings(draft)


def make_relation_pair_input(passage: str, pair: dict[str, Any]) -> str:
    return (
        f"文本：\n{passage}\n\n"
        f"subject：{pair['subject']}\n"
        f"object：{pair['object']}\n"
        f"局部证据候选：{pair['evidence']}"
    )


def make_relation_canonical_input(passage: str, pair: dict[str, Any]) -> str:
    noisy = make_noisy_description(pair["description"])
    return (
        f"文本：\n{passage}\n\n"
        f"候选关系：\n"
        f"{json.dumps({'subject': pair['subject'], 'description': noisy, 'object': pair['object']}, ensure_ascii=False)}"
    )


def make_noisy_description(description: str) -> str:
    if len(description) <= 10:
        return description
    if description.startswith("是"):
        return description
    return f"{description}。请规范为金标风格"


def make_relation_repair_input(
    passage: str,
    entities: list[str],
    relations: list[dict[str, str]],
    relation_pairs: list[dict[str, Any]],
    rng: random.Random,
) -> str:
    draft = list(relations)
    false_pairs = [pair for pair in relation_pairs if not pair["has_relation"]]
    rng.shuffle(false_pairs)
    for pair in false_pairs[: min(6, max(1, len(relations) // 3))]:
        draft.append(
            {
                "subject": pair["subject"],
                "description": f"{pair['subject']}与{pair['object']}存在相关关系",
                "object": pair["object"],
            }
        )
    rng.shuffle(draft)
    return (
        f"文本：\n{passage}\n\n"
        f"最终实体：\n{json.dumps(entities, ensure_ascii=False)}\n\n"
        f"候选关系：\n{json.dumps(draft, ensure_ascii=False)}"
    )


def make_grpo_records(
    base_id: str,
    source_id: str,
    passage: str,
    entities: list[str],
    relations: list[dict[str, str]],
    relation_pairs: list[dict[str, Any]],
) -> list[dict]:
    rows = [
        grpo_record(
            f"{base_id}__grpo_entity",
            source_id,
            "entity",
            ENTITY_INSTRUCTION,
            f"文本：\n{passage}",
            {"entities": entities},
        ),
        grpo_record(
            f"{base_id}__grpo_joint",
            source_id,
            "joint",
            JOINT_INSTRUCTION,
            f"文本：\n{passage}",
            {"entities": entities, "relations": relations},
        ),
        grpo_record(
            f"{base_id}__grpo_relation_repair",
            source_id,
            "relation_repair",
            RELATION_REPAIR_INSTRUCTION,
            make_relation_repair_grpo_input(passage, entities, relations, relation_pairs),
            {"relations": relations},
        ),
    ]
    for index, pair in enumerate(relation_pairs):
        rows.append(
            grpo_record(
                f"{base_id}__grpo_relation_pair_{index:04d}",
                source_id,
                "relation_pair",
                RELATION_PAIR_INSTRUCTION,
                make_relation_pair_input(passage, pair),
                {
                    "has_relation": pair["has_relation"],
                    "description": pair["description"],
                    "evidence": pair["evidence"] if pair["has_relation"] else "",
                },
            )
        )
    return rows


def make_relation_repair_grpo_input(
    passage: str,
    entities: list[str],
    relations: list[dict[str, str]],
    relation_pairs: list[dict[str, Any]],
) -> str:
    draft = list(relations)
    for pair in [item for item in relation_pairs if not item["has_relation"]][: max(1, min(6, len(relations) // 3))]:
        draft.append(
            {
                "subject": pair["subject"],
                "description": f"{pair['subject']}与{pair['object']}存在相关关系",
                "object": pair["object"],
            }
        )
    return (
        f"文本：\n{passage}\n\n"
        f"最终实体：\n{json.dumps(entities, ensure_ascii=False)}\n\n"
        f"候选关系：\n{json.dumps(draft, ensure_ascii=False)}"
    )


def grpo_record(
    row_id: str,
    source_id: str,
    task: str,
    instruction: str,
    input_text: str,
    gold: dict,
) -> dict:
    prompt = f"{SYSTEM_PROMPT}\n\n{instruction}\n\n{input_text}"
    return {
        "id": row_id,
        "source_id": source_id,
        "task": task,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "instruction": instruction,
        "input": input_text,
        "gold": gold,
        "gold_entities": gold.get("entities", []),
        "gold_relations": gold.get("relations", []),
        "gold_has_relation": gold.get("has_relation"),
        "gold_description": gold.get("description", ""),
    }


def build_clean_test_rows(test_rows: list[dict]) -> list[dict]:
    return [
        {
            "id": str(row["id"]),
            "passage": str(row.get("passage", "")),
            "clean_passage": clean_passage(row.get("passage", "")),
        }
        for row in test_rows
    ]


def update_dataset_info(path: str | Path, datasets: dict[str, Path]) -> None:
    output_path = Path(path)
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}
    for dataset_name, file_path in datasets.items():
        dataset_info[dataset_name] = {
            "file_name": file_path.name,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
        f.write("\n")


def print_report(
    prepared: list[dict],
    sft_rows: list[dict],
    sft_train: list[dict],
    sft_dev: list[dict],
    grpo_train: list[dict],
    grpo_dev: list[dict],
    test_clean: list[dict],
    desc_rows: list[dict],
) -> None:
    print(f"task1_train_docs={len(prepared)}")
    print(f"sft_rows={len(sft_rows)} train={len(sft_train)} dev={len(sft_dev)}")
    print(f"grpo_rows train={len(grpo_train)} dev={len(grpo_dev)}")
    print(f"test_clean_rows={len(test_clean)}")
    print(f"description_bank_rows={len(desc_rows)}")
    for name, count in sorted(Counter(row["task"] for row in sft_rows).items()):
        print(f"sft_{name}={count}")
    for name, count in sorted(Counter(row["task"] for row in grpo_train + grpo_dev).items()):
        print(f"grpo_{name}={count}")


if __name__ == "__main__":
    main()
