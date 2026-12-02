from __future__ import annotations

"""Build full per-entity-type Task2 SFT datasets.

Default behavior is now final-submission training: every gold Task2 row goes
into its type-specific train file.  The old 80/20 dev split can still be
requested explicitly with --holdout_dev for diagnostics, but normal multi-LoRA
training no longer creates or consumes held-out dev files.

The prompt is shared with test inference through task2_sft_common, so train and
predict stay aligned.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task2_sft_common import SYSTEM_PROMPT, TYPE_FIELDS, build_user_instruction, resolve_cached_image


ENTITY_TYPES = tuple(TYPE_FIELDS.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Task2 per-type SFT data.")
    parser.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/data/task2")
    parser.add_argument("--dataset_dir", default="tianchi/travel/test_b/data/task2")
    parser.add_argument("--dataset_info_file", default=None)
    parser.add_argument("--dev_index_file", default="tianchi/travel/data/task2_sft_dev_index.jsonl",
                        help="Optional dev index used only with --holdout_dev.")
    parser.add_argument("--dev_ratio", type=float, default=0.2,
                        help="Fallback only when --dev_index_file does not exist.")
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--holdout_dev", action="store_true",
                        help="Legacy diagnostic mode: reuse/build a dev split and exclude it from train.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_info_file = Path(args.dataset_info_file) if args.dataset_info_file else out_dir / "dataset_info.json"

    rows = [
        row for row in read_jsonl(args.train_file)
        if row.get("media_paths") and row.get("type") in TYPE_FIELDS and row.get("target_attrs")
    ]
    print(f"Task2 gold rows: {len(rows)}")

    if args.holdout_dev:
        dev_ids = load_dev_ids(Path(args.dev_index_file))
        train_rows, dev_rows = split_rows(rows, dev_ids, args.dev_ratio, args.seed)
        print("HOLDOUT_DEV enabled: dev rows are excluded from train.")
    else:
        train_rows = list(rows)
        dev_rows: list[dict[str, Any]] = []
        print("FULL_TRAIN mode: train files include all gold Task2 rows.")

    cache_dir = Path(args.media_cache_dir)
    dataset_dir = Path(args.dataset_dir).resolve()

    train_by_type: dict[str, list[dict[str, Any]]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    dev_by_type: dict[str, list[dict[str, Any]]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    skipped: list[str] = []

    for row in train_rows:
        sample = build_sample(row, cache_dir, dataset_dir, include_gold=True)
        if sample is None:
            skipped.append(str(row.get("id")))
            continue
        train_by_type[str(row["type"])].append(sample)

    for row in dev_rows:
        sample = build_sample(row, cache_dir, dataset_dir, include_gold=True)
        if sample is None:
            skipped.append(str(row.get("id")))
            continue
        dev_by_type[str(row["type"])].append(sample)

    registrations: dict[str, str] = {}
    combined_dev_index: list[dict[str, Any]] = []
    for entity_type in ENTITY_TYPES:
        train_name = f"task2_{entity_type}_sft_train.json"
        dev_name = f"task2_{entity_type}_sft_dev.json"
        train_dataset = f"travel_task2_type_{entity_type}_train"
        dev_dataset = f"travel_task2_type_{entity_type}_dev"

        write_sharegpt(out_dir / train_name, train_by_type[entity_type])
        registrations[train_dataset] = train_name

        if args.holdout_dev:
            write_sharegpt(out_dir / dev_name, dev_by_type[entity_type])
            registrations[dev_dataset] = dev_name
            type_dev_index = [
                {"id": sample["_id"], "type": entity_type, "image_ok": True}
                for sample in dev_by_type[entity_type]
            ]
            write_jsonl(out_dir / f"task2_{entity_type}_dev_index.jsonl", type_dev_index)
            combined_dev_index.extend(type_dev_index)
        else:
            remove_stale(out_dir / dev_name)
            remove_stale(out_dir / f"task2_{entity_type}_dev_index.jsonl")

    if args.holdout_dev:
        dev_order = {str(row["id"]): i for i, row in enumerate(dev_rows)}
        combined_dev_index.sort(key=lambda row: dev_order.get(str(row["id"]), 10**9))
        write_jsonl(out_dir / "task2_type_dev_index.jsonl", combined_dev_index)
    else:
        remove_stale(out_dir / "task2_type_dev_index.jsonl")
    register_datasets(dataset_info_file, registrations)

    print_counts(train_by_type, dev_by_type)
    if args.holdout_dev:
        print(f"combined dev index: {out_dir / 'task2_type_dev_index.jsonl'} rows={len(combined_dev_index)}")
    if skipped:
        print(f"WARNING: skipped {len(skipped)} rows with no cached image, first ids={skipped[:20]}")


def load_dev_ids(path: Path) -> set[str] | None:
    if not path.exists():
        print(f"Dev index not found: {path}; falling back to stratified split.")
        return None
    ids = {str(row["id"]) for row in read_jsonl(path)}
    print(f"Reusing dev split from {path}: {len(ids)} ids")
    return ids


def split_rows(
    rows: list[dict[str, Any]],
    dev_ids: set[str] | None,
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if dev_ids is not None:
        train = [row for row in rows if str(row.get("id")) not in dev_ids]
        dev = [row for row in rows if str(row.get("id")) in dev_ids]
        return train, dev

    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row["type"])].append(row)
    for group in by_type.values():
        rng.shuffle(group)
        n_dev = max(1, int(round(len(group) * dev_ratio))) if len(group) > 1 else 0
        dev.extend(group[:n_dev])
        train.extend(group[n_dev:])
    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev


def build_sample(
    row: dict[str, Any],
    cache_dir: Path,
    dataset_dir: Path,
    *,
    include_gold: bool,
) -> dict[str, Any] | None:
    entity_type = str(row["type"])
    image = resolve_cached_image(row["media_paths"], cache_dir)
    if image is None:
        return None
    try:
        image_path = image.resolve().relative_to(dataset_dir).as_posix()
    except ValueError:
        image_path = image.resolve().as_posix()

    assistant = ""
    if include_gold:
        assistant = json.dumps(
            {"target_attrs": row["target_attrs"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_instruction(entity_type)},
            {"role": "assistant", "content": assistant},
        ],
        "images": [image_path],
        "_id": str(row["id"]),
        "_type": entity_type,
    }


def write_sharegpt(path: Path, samples: list[dict[str, Any]]) -> None:
    clean = [{"messages": sample["messages"], "images": sample["images"]} for sample in samples]
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path} ({len(clean)} samples)")


def register_datasets(info_file: Path, datasets: dict[str, str]) -> None:
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    for name in list(info):
        if name.startswith("travel_task2_type_") and name.endswith("_dev"):
            info.pop(name, None)
    for name, file_name in datasets.items():
        info[name] = {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        }
    info_file.parent.mkdir(parents=True, exist_ok=True)
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"registered {len(datasets)} datasets in {info_file}")


def remove_stale(path: Path) -> None:
    if path.exists():
        path.unlink()
        print(f"removed stale {path}")


def print_counts(
    train_by_type: dict[str, list[dict[str, Any]]],
    dev_by_type: dict[str, list[dict[str, Any]]],
) -> None:
    print("Per-type counts:")
    for entity_type in ENTITY_TYPES:
        print(
            f"  {entity_type}: "
            f"train={len(train_by_type[entity_type])} dev={len(dev_by_type[entity_type])}"
        )


if __name__ == "__main__":
    main()
