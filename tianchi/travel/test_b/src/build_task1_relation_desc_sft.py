from __future__ import annotations

"""Build full-data SFT data for the 32B Task1 relation/description expert."""

import argparse
import json
import random
import sys
from pathlib import Path

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task1_v3_utils import clean_passage, find_evidence, normalize_text
from task1_relation_desc_common import relation_desc_record, same_sentence_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build v6 relation/description expert SFT data.")
    parser.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/data/task1_relation_desc")
    parser.add_argument("--dataset_info_file", default=None)
    parser.add_argument("--neg_per_positive", type=int, default=3)
    parser.add_argument("--max_same_sentence_pairs", type=int, default=80)
    parser.add_argument("--hard_neg_ratio", type=float, default=0.7,
                        help="Fraction of negatives drawn from hard (endpoint-sharing / "
                             "reversed-gold / same-sentence) pairs vs random pairs.")
    parser.add_argument("--seed", type=int, default=20260706)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    rows = [row for row in read_jsonl(args.train_file) if "passage" in row]
    records: list[dict] = []
    pos_count = neg_count = 0

    for row in rows:
        source_id = str(row["id"])
        passage = clean_passage(row.get("passage", ""))
        entities = [str(entity).strip() for entity in row.get("entities", []) if str(entity).strip()]
        relations = [
            rel for rel in row.get("relations", [])
            if isinstance(rel, dict)
            and str(rel.get("subject", "")).strip()
            and str(rel.get("object", "")).strip()
            and str(rel.get("description", "")).strip()
        ]
        gold_pairs = {
            (normalize_text(rel["subject"]), normalize_text(rel["object"]))
            for rel in relations
        }

        for idx, rel in enumerate(relations):
            subject = str(rel["subject"]).strip()
            obj = str(rel["object"]).strip()
            description = str(rel["description"]).strip()
            evidence = find_evidence(passage, subject, obj)
            records.append(relation_desc_record(
                f"{source_id}__pos_{idx:04d}",
                source_id,
                passage,
                subject,
                obj,
                {"has_relation": True, "description": description, "evidence": evidence},
                evidence=evidence,
                entities=entities,
            ))
            pos_count += 1

        negatives = build_negative_pairs(
            passage=passage,
            entities=entities,
            relations=relations,
            gold_pairs=gold_pairs,
            rng=rng,
            max_same_sentence_pairs=args.max_same_sentence_pairs,
            hard_neg_ratio=args.hard_neg_ratio,
        )
        max_neg = max(args.neg_per_positive * max(1, len(relations)), args.neg_per_positive)
        for idx, (subject, obj, evidence) in enumerate(negatives[:max_neg]):
            records.append(relation_desc_record(
                f"{source_id}__neg_{idx:04d}",
                source_id,
                passage,
                subject,
                obj,
                {"has_relation": False, "description": "", "evidence": evidence},
                evidence=evidence,
                entities=entities,
            ))
            neg_count += 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "task1_v6_relation_desc_train.jsonl"
    write_jsonl(train_path, records)
    info_path = Path(args.dataset_info_file) if args.dataset_info_file else out_dir / "dataset_info.json"
    register_dataset(info_path, train_path.name)

    print(f"Task1 relation-desc rows: total={len(records)} pos={pos_count} neg={neg_count}")
    print(f"wrote {train_path}")
    print(f"registered dataset info: {info_path}")


def build_negative_pairs(
    passage: str,
    entities: list[str],
    relations: list[dict],
    gold_pairs: set[tuple[str, str]],
    rng: random.Random,
    max_same_sentence_pairs: int,
    hard_neg_ratio: float = 0.7,
) -> list[tuple[str, str, str]]:
    """Build negatives split into hard (semantically-close) and easy (random) pools.

    Hard negatives are the confusable ones that align with OneKE-style hard schema
    negatives: reversed gold direction, pairs sharing exactly one endpoint with a
    gold relation, and same-sentence co-occurring pairs. They are prioritized over
    fully-random cross pairs (which the previous version diluted via a final shuffle).
    """
    seen: set[tuple[str, str]] = set()
    hard: list[tuple[str, str, str]] = []
    easy: list[tuple[str, str, str]] = []

    def add(subject: str, obj: str, evidence: str, bucket: list[tuple[str, str, str]]) -> None:
        if not subject or not obj or subject == obj:
            return
        key = (normalize_text(subject), normalize_text(obj))
        if key in seen or key in gold_pairs:
            return
        seen.add(key)
        bucket.append((subject, obj, evidence))

    # Hard #1: reversed gold direction.
    for rel in relations:
        subject = str(rel["subject"]).strip()
        obj = str(rel["object"]).strip()
        add(obj, subject, find_evidence(passage, obj, subject), hard)

    # Hard #2: endpoint-sharing distractors (right subject/wrong object and vice versa).
    if entities:
        for rel in relations:
            subject = str(rel["subject"]).strip()
            obj = str(rel["object"]).strip()
            others = [e for e in entities if e and e != subject and e != obj]
            rng.shuffle(others)
            for other in others[:4]:
                add(subject, other, find_evidence(passage, subject, other), hard)
            for other in others[4:8]:
                add(other, obj, find_evidence(passage, other, obj), hard)

    # Hard #3: same-sentence co-occurrence pairs.
    for subject, obj, evidence in same_sentence_pairs(passage, entities, max_same_sentence_pairs):
        add(subject, obj, evidence, hard)

    # Easy: random cross pairs.
    if len(entities) >= 2:
        shuffled = list(entities)
        rng.shuffle(shuffled)
        for subject in shuffled[:30]:
            candidates = [obj for obj in shuffled if obj != subject]
            rng.shuffle(candidates)
            for obj in candidates[:4]:
                add(subject, obj, find_evidence(passage, subject, obj), easy)

    rng.shuffle(hard)
    rng.shuffle(easy)
    return interleave_by_ratio(hard, easy, hard_neg_ratio)


def interleave_by_ratio(
    hard: list[tuple[str, str, str]],
    easy: list[tuple[str, str, str]],
    hard_ratio: float,
) -> list[tuple[str, str, str]]:
    """Interleave so any prefix keeps the hard fraction close to ``hard_ratio``.

    The caller slices ``[:max_neg]``, so ordering (not just membership) controls the
    realized hard/easy mix.
    """
    hard_ratio = min(1.0, max(0.0, hard_ratio))
    out: list[tuple[str, str, str]] = []
    hi = ei = 0
    while hi < len(hard) or ei < len(easy):
        take_hard = hi < len(hard) and (ei >= len(easy) or hi < round(hard_ratio * (len(out) + 1)))
        if take_hard:
            out.append(hard[hi])
            hi += 1
        else:
            out.append(easy[ei])
            ei += 1
    return out


def register_dataset(info_path: Path, file_name: str) -> None:
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info["travel_task1_v6_relation_desc_train"] = {
        "file_name": file_name,
        "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
    }
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
