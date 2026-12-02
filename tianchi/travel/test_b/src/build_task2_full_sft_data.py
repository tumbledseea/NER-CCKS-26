from __future__ import annotations

"""Build v6 full-data Task2 SFT data.

All gold Task2 rows are written to one ShareGPT train file. No held-out dev set
is created here; this is the final-submission training path.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from io_utils import read_jsonl
from task2_sft_common import SYSTEM_PROMPT, TYPE_FIELDS, build_user_instruction, resolve_cached_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build v6 full-data Task2 SFT data.")
    parser.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/data/task2_base")
    parser.add_argument("--dataset_dir", default="tianchi/travel/test_b/data/task2_base",
                        help="LlamaFactory dataset_dir; image paths are written relative to it.")
    parser.add_argument("--dataset_info_file", default="tianchi/travel/test_b/data/task2_base/dataset_info.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        row for row in read_jsonl(args.train_file)
        if row.get("media_paths") and row.get("type") in TYPE_FIELDS and row.get("target_attrs")
    ]
    print(f"Task2 gold rows: {len(rows)}")

    cache_dir = Path(args.media_cache_dir)
    dataset_dir = Path(args.dataset_dir).resolve()
    samples: list[dict] = []
    skipped = 0
    counts: Counter[str] = Counter()

    for row in rows:
        img = resolve_cached_image(row["media_paths"], cache_dir)
        if img is None:
            skipped += 1
            continue
        try:
            rel = img.resolve().relative_to(dataset_dir).as_posix()
        except ValueError:
            rel = img.resolve().as_posix()
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_instruction(row["type"])},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"target_attrs": row["target_attrs"]},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ],
            "images": [rel],
        })
        counts[str(row["type"])] += 1

    if skipped:
        print(
            f"WARNING: skipped {skipped} rows with no cached image "
            f"(run download_media_cache.py --input_file {args.train_file} first)"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "task2_v6_full_sft_train.json"
    train_path.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {train_path} ({len(samples)} samples)")
    for entity_type in TYPE_FIELDS:
        print(f"  {entity_type}: train={counts[entity_type]}")

    register_dataset(args.dataset_info_file, "travel_task2_v6_full_sft_train", train_path.name)


def register_dataset(info_file: str, dataset_name: str, file_name: str) -> None:
    info_path = Path(info_file)
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info[dataset_name] = {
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
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"registered {dataset_name} in {info_file}")


if __name__ == "__main__":
    main()
