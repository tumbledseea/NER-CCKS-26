from __future__ import annotations

"""Build v6 full-data SFT data for Task1.

Key improvements over v3:
  1. Hard negative mining from passage text (random n-gram spans,
     generic short tokens, descriptive phrases).
  2. Realistic entity-repair noise (simulates actual model errors:
     long descriptive phrase FP, short generic-term FP, entity FN).
  3. Stricter annotation guide with concrete counterexamples.
  4. Higher entity-task oversample ratio.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# shared src
_src = Path(__file__).resolve().parents[2] / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from io_utils import read_jsonl, write_jsonl
from task1_v3_utils import (
    clean_passage,
    is_valid_entity,
    normalize_text,
    SYSTEM_PROMPT,
    ENTITY_INSTRUCTION,
    ENTITY_JUDGE_INSTRUCTION,
    ENTITY_REPAIR_INSTRUCTION,
    JOINT_INSTRUCTION,
    GENERIC_NEGATIVES,
    DATE_RE,
)
from task1_mve_common import DEFAULT_VIEWS, build_view_instruction, standard_to_view_payload

# ═══════════════════════════════════════════════════════════════════
# Enhanced annotation guide — more concrete, with counterexamples
# ═══════════════════════════════════════════════════════════════════

ANNOTATION_GUIDE_V6 = (
    "标注准则：\n"
    "1. 只抽细粒度有效实体，优先覆盖：景区景点、地名机构、历史事件、历史人物、"
    "民族民俗、非遗技艺、传统音乐/戏曲/节庆、特色食品、建筑/文物/自然景观、"
    "作品名、时间节点和文旅领域专有概念。\n"
    "2. 必须过滤以下类型（即使原文中出现也不输出）：\n"
    "   - 泛化类别词：文学作品、地方名人、传统美食、民俗活动、文化价值\n"
    "   - 描述性短语（超过 20 字的解释句或修饰句）\n"
    "   - 主观评价词或抽象概念（如\"深远影响\"\"重要意义\"\"文化底蕴\"）\n"
    "   - 纯粹的数字、单字、标点符号\n"
    "3. 每条实体不超过 25 个中文字符，优先输出原文存在的短实体。\n"
    "4. 关系三元组必须有文本依据，subject 和 object 必须能对应到输出实体；"
    "description 必须为简洁谓词短语。"
)

ENTITY_INSTRUCTION_V6 = (
    "请从给定文本中抽取细粒度有效实体。\n"
    f"{ANNOTATION_GUIDE_V6}\n"
    '输出格式：{"entities":["实体1","实体2"]}'
)

ENTITY_JUDGE_INSTRUCTION_V6 = (
    "请逐一判断候选实体是否应作为文旅知识图谱的细粒度有效实体保留。\n"
    f"{ANNOTATION_GUIDE_V6}\n"
    '输出格式：{"judgements":[{"entity":"候选","keep":true,"canonical":"规范实体"}]}'
)

ENTITY_REPAIR_INSTRUCTION_V6 = (
    "请根据给定文本修正候选实体：删除泛化词、噪声词、过长描述句和无依据实体，"
    "补充遗漏关键实体，统一同义实体写法。\n"
    f"{ANNOTATION_GUIDE_V6}\n"
    '输出格式：{"entities":[...]}'
)

JOINT_INSTRUCTION_V6 = build_view_instruction("standard", ANNOTATION_GUIDE_V6)
TASK1_MVE_VIEW_INSTRUCTIONS = {
    view: build_view_instruction(view, ANNOTATION_GUIDE_V6)
    for view in DEFAULT_VIEWS
}


# ═══════════════════════════════════════════════════════════════════
# Hard negative mining from passage
# ═══════════════════════════════════════════════════════════════════

def mine_hard_negatives(passage: str, gold_entities: set[str], rng: random.Random, n: int = 20) -> list[str]:
    """Mine hard negative entities from the passage text.

    Strategies:
      a) Random n-gram spans (mimics model hallucinating long phrases)
      b) Short CJK tokens not in gold (mimics generic-term FP)
      c) Generic negative terms that appear in the passage
    """
    clean = clean_passage(passage)
    normed = normalize_text(clean)
    gold_normed = {normalize_text(e) for e in gold_entities}
    negatives: list[str] = []

    # (a) Random n-gram spans from passage (2-15 chars)
    span_samples = min(n * 2, 30)
    for _ in range(span_samples):
        length = rng.randint(3, 18)
        if len(normed) <= length:
            continue
        start = rng.randint(0, len(normed) - length)
        span = normed[start:start + length]
        # Only keep if span contains CJK and is not a gold entity
        if re.search(r"[一-鿿]", span) and normalize_text(span) not in gold_normed:
            negatives.append(span)

    # (b) Short tokens (2-4 chars) from passage that look like entities but aren't
    token_samples = min(n, 15)
    for _ in range(token_samples):
        length = rng.randint(2, 4)
        if len(normed) <= length:
            continue
        start = rng.randint(0, len(normed) - length)
        token = normed[start:start + length]
        # Must be pure CJK, not in gold, not a single char
        if (re.fullmatch(r"[一-鿿]+", token)
                and normalize_text(token) not in gold_normed
                and len(token) >= 2):
            negatives.append(token)

    # (c) Generic negatives that might appear in the passage
    for term in GENERIC_NEGATIVES:
        if normalize_text(term) in normed:
            negatives.append(term)

    # Dedupe and sample
    negatives = list(dict.fromkeys(negatives))
    if len(negatives) > n:
        negatives = rng.sample(negatives, n)
    return negatives


# ═══════════════════════════════════════════════════════════════════
# Realistic entity repair noise
# ═══════════════════════════════════════════════════════════════════

def _split_sentences(text: str) -> list[str]:
    sents = re.split(r"[。！？；\n]", str(text))
    return [s.strip() for s in sents if s.strip() and len(s.strip()) > 2]


def split_passage_segments(
    passage: str, entities: list[str], relations: list[dict],
    rng: random.Random, max_segments: int = 4,
) -> list[tuple[str, list[str], list[dict]]]:
    """Augment by cropping passage into overlapping segments.

    Each segment is a contiguous window of 3-5 sentences.  Entities and
    relations are filtered to only those whose subject+object appear in
    the segment.  This is pure cropping/splitting — preserves semantics,
    no external content.
    """
    sents = _split_sentences(passage)
    if len(sents) <= 5:
        return []  # passage too short, no need to split

    window = min(5, max(3, len(sents) // 2))
    step = max(1, window // 2)  # overlap
    segments: list[tuple[str, list[str], list[dict]]] = []

    starts = list(range(0, len(sents) - window + 1, step))
    if len(starts) > max_segments:
        starts = rng.sample(starts, max_segments)
        starts.sort()

    for start in starts:
        end = start + window
        seg_sents = sents[start:end]
        seg_text = "。".join(seg_sents) + "。"
        seg_norm = normalize_text(seg_text)

        # Filter entities to those appearing in segment
        seg_entities = [e for e in entities if normalize_text(e) in seg_norm]
        if len(seg_entities) < 3:
            continue

        # Filter relations to those where both endpoints are in segment
        seg_entity_set = {normalize_text(e) for e in seg_entities}
        seg_relations = [
            r for r in relations
            if normalize_text(r.get("subject", "")) in seg_entity_set
            and normalize_text(r.get("object", "")) in seg_entity_set
        ]

        segments.append((seg_text, seg_entities, seg_relations))

    return segments


def make_realistic_noise(
    entities: list[str], passage: str, rng: random.Random
) -> list[str]:
    """Create realistic noisy entity list simulating model errors.

    Adds:
      - 1-2 long descriptive phrases (FP pattern: model outputs explanations)
      - 2-4 medium-length passage spans (FP pattern: random noise)
      - 1-2 generic short tokens (FP pattern: "文学", "平仄", etc.)
    Drops:
      - 10-20% of gold entities (FN pattern: model misses entities)
    """
    draft = list(entities)
    gold_set = {normalize_text(e) for e in entities}
    hard_negs = mine_hard_negatives(passage, set(entities), rng, n=15)

    # Drop some entities
    if len(draft) > 4:
        drop_n = max(1, int(len(draft) * rng.uniform(0.10, 0.22)))
        drop_n = min(drop_n, len(draft) - 3)
        for _ in range(drop_n):
            idx = rng.randrange(len(draft))
            draft.pop(idx)

    # Add hard negatives
    add_n = rng.randint(3, 7)
    added = 0
    for neg in hard_negs:
        if added >= add_n:
            break
        if normalize_text(neg) not in {normalize_text(e) for e in draft}:
            draft.append(neg)
            added += 1

    rng.shuffle(draft)
    return draft


# ═══════════════════════════════════════════════════════════════════
# SFT record builders
# ═══════════════════════════════════════════════════════════════════

def sft_record(row_id: str, source_id: str, task: str,
               instruction: str, input_text: str, output_obj: dict) -> dict:
    return {
        "id": row_id,
        "source_id": source_id,
        "task": task,
        "system": SYSTEM_PROMPT,
        "instruction": instruction,
        "input": input_text,
        "output": json.dumps(output_obj, ensure_ascii=False, separators=(",", ":")),
    }


def make_entity_records(
    base_id: str, source_id: str, passage: str,
    entities: list[str], relations: list[dict],
    rng: random.Random,
    mve_views: tuple[str, ...] = DEFAULT_VIEWS,
) -> list[dict]:
    """Generate entity-focused SFT records with hard negatives + augmentation."""
    records: list[dict] = []
    gold_set = set(entities)

    # 1. Entity extract on FULL passage
    records.append(sft_record(
        f"{base_id}__entity", source_id,
        "task1_v6_entity_extract", ENTITY_INSTRUCTION_V6,
        f"文本：\n{passage}",
        {"entities": entities},
    ))

    # 2. Joint extract on FULL passage, with multiple output views.
    for view in mve_views:
        records.append(sft_record(
            f"{base_id}__joint_{view}", source_id,
            f"task1_v6_joint_{view}", TASK1_MVE_VIEW_INSTRUCTIONS[view],
            f"文本：\n{passage}",
            standard_to_view_payload(view, entities, relations),
        ))

    # 3. Entity judge (x2)
    for i in range(2):
        judge_candidates = list(entities)
        hard_negs = mine_hard_negatives(passage, set(entities), rng, n=12)
        judge_candidates.extend(hard_negs)
        rng.shuffle(judge_candidates)
        records.append(sft_record(
            f"{base_id}__entity_judge_{i}", source_id,
            "task1_v6_entity_judge", ENTITY_JUDGE_INSTRUCTION_V6,
            f"文本：\n{passage}\n\n候选实体：\n{json.dumps(judge_candidates, ensure_ascii=False)}",
            {"judgements": [
                {"entity": e, "keep": e in gold_set, "canonical": e if e in gold_set else ""}
                for e in judge_candidates
            ]},
        ))

    # 4. Entity repair (x3)
    for i in range(3):
        noisy = make_realistic_noise(entities, passage, rng)
        records.append(sft_record(
            f"{base_id}__entity_repair_{i}", source_id,
            "task1_v6_entity_repair", ENTITY_REPAIR_INSTRUCTION_V6,
            f"文本：\n{passage}\n\n候选实体：\n{json.dumps(noisy, ensure_ascii=False)}",
            {"entities": entities},
        ))

    # 5. Augmentation: passage segments (train only, not dev)
    segments = split_passage_segments(passage, entities, relations, rng)
    segment_records = []
    for seg_idx, (seg_text, seg_entities, seg_relations) in enumerate(segments):
        if len(seg_entities) >= 3:
            segment_records.append(sft_record(
                f"{base_id}__seg_{seg_idx}", source_id,
                "task1_v6_entity_extract", ENTITY_INSTRUCTION_V6,
                f"文本：\n{seg_text}",
                {"entities": seg_entities},
            ))
            if seg_relations:
                for view in mve_views:
                    segment_records.append(sft_record(
                        f"{base_id}__seg_{seg_idx}_joint_{view}", source_id,
                        f"task1_v6_joint_{view}", TASK1_MVE_VIEW_INSTRUCTIONS[view],
                        f"文本：\n{seg_text}",
                        standard_to_view_payload(view, seg_entities, seg_relations),
                    ))

    return records, segment_records


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build v6 Task1 entity-quality SFT data.")
    p.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    p.add_argument("--output_dir", default="tianchi/travel/test_b/data/task1")
    p.add_argument("--dev_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--merge_evidence_sft", action="store_true",
                   help="Also include evidence→desc SFT data for joint entity+desc training.")
    p.add_argument("--evidence_sft_dir", default="tianchi/travel/test_b/data/task1")
    p.add_argument("--train_on_all", action="store_true",
                   help="Compatibility no-op. v6 trains on all Task1 gold rows unless --holdout_dev is set.")
    p.add_argument("--holdout_dev", action="store_true",
                   help="Legacy diagnostic mode: hold out dev rows and write a dev dataset.")
    p.add_argument("--mve_views", default=",".join(DEFAULT_VIEWS),
                   help="Comma-separated Task1 joint output views to include in SFT data.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    mve_views = tuple(view.strip() for view in args.mve_views.split(",") if view.strip())
    unknown_views = [view for view in mve_views if view not in TASK1_MVE_VIEW_INSTRUCTIONS]
    if unknown_views:
        raise SystemExit(f"unknown mve views: {unknown_views}; allowed={list(TASK1_MVE_VIEW_INSTRUCTIONS)}")

    train_rows = [r for r in read_jsonl(args.train_file) if "passage" in r]
    print(f"Loaded {len(train_rows)} Task1 rows")

    source_ids = sorted(set(str(r["id"]) for r in train_rows))
    if args.holdout_dev:
        rng.shuffle(source_ids)
        dev_n = max(1, int(round(len(source_ids) * args.dev_ratio)))
        dev_ids = set(source_ids[:dev_n])
        train_ids = set(source_ids[dev_n:])
        print(f"HOLDOUT_DEV enabled: Train source_ids={len(train_ids)} Dev={len(dev_ids)}")
    else:
        dev_ids = set()
        train_ids = set(source_ids)
        print(f"FULL_TRAIN mode: Train source_ids={len(train_ids)} Dev=0")

    train_recs: list[dict] = []
    dev_recs: list[dict] = []

    for row in train_rows:
        sid = str(row["id"])
        is_dev = sid in dev_ids
        passage = clean_passage(row.get("passage", ""))
        entities = [str(e).strip() for e in row.get("entities", []) if str(e).strip()]
        relations = row.get("relations", [])

        base_recs, seg_recs = make_entity_records(
            f"{sid}__full", sid, passage,
            entities, relations, rng, mve_views,
        )

        if not args.holdout_dev:
            train_recs.extend(base_recs)
            train_recs.extend(seg_recs)
        elif is_dev:
            dev_recs.extend(base_recs)       # only base records (no segments)
            train_recs.extend(seg_recs)       # segments go to train
        else:
            train_recs.extend(base_recs)
            train_recs.extend(seg_recs)

    # Optionally merge evidence→desc data
    if args.merge_evidence_sft:
        ev_train_path = Path(args.evidence_sft_dir) / "task1_v6_evidence_sft_train.jsonl"
        ev_dev_path = Path(args.evidence_sft_dir) / "task1_v6_evidence_sft_dev.jsonl"
        if ev_train_path.exists():
            ev_train = read_jsonl(ev_train_path)
            train_recs.extend(ev_train)
            msg = f"Merged evidence sft: +{len(ev_train)} train"
            if args.holdout_dev and ev_dev_path.exists():
                ev_dev = read_jsonl(ev_dev_path)
                dev_recs.extend(ev_dev)
                msg += f" +{len(ev_dev)} dev"
            print(msg)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_path = out / "task1_v6_entity_sft_train.jsonl"
    dev_path = out / "task1_v6_entity_sft_dev.jsonl"
    write_jsonl(train_path, train_recs)

    info = {
        "travel_task1_v6_entity_sft_train": {
            "file_name": train_path.name,
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
        },
    }
    if args.holdout_dev:
        write_jsonl(dev_path, dev_recs)
        info["travel_task1_v6_entity_sft_dev"] = {
            "file_name": dev_path.name,
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
        }
    elif dev_path.exists():
        dev_path.unlink()
    info_path = out / "dataset_info.json"
    existing = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    if not args.holdout_dev:
        existing.pop("travel_task1_v6_entity_sft_dev", None)
    existing.update(info)
    info_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {train_path} ({len(train_recs)} rows)")
    if args.holdout_dev:
        print(f"Wrote {dev_path} ({len(dev_recs)} rows)")
    else:
        print("No dev split written.")
    print(f"Updated {info_path}")


if __name__ == "__main__":
    main()
