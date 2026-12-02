from __future__ import annotations

"""Build Task2 multimodal SFT data (ShareGPT format) for Qwen3.6-27B-VL.

Reads the 100 Task2 rows from train.jsonl (id/name/type/media_paths/target_attrs),
stratified-splits by type into train/dev, and emits one ShareGPT example per row:

  {"messages":[{role:system,...},{role:user,"<image>..."},{role:assistant,<gold JSON>}],
   "images":["media_cache/<basename>"]}

Image paths are written relative to dataset_dir (LlamaFactory media_dir default),
i.e. "media_cache/<basename>". Rows whose image is not cached locally are skipped
with a warning (download train images first via download_media_cache.py)."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from io_utils import read_jsonl
from task2_sft_common import SYSTEM_PROMPT, TYPE_FIELDS, build_user_instruction, resolve_cached_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Task2 multimodal SFT data (ShareGPT).")
    p.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    p.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    p.add_argument("--output_dir", default="tianchi/travel/data")
    p.add_argument("--dataset_dir", default="tianchi/travel/data",
                   help="LlamaFactory dataset_dir; image paths are written relative to it")
    p.add_argument("--dataset_info_file", default="tianchi/travel/data/dataset_info.json")
    p.add_argument("--dev_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20260616)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    rows = [r for r in read_jsonl(args.train_file)
            if r.get("media_paths") and r.get("type") in TYPE_FIELDS and r.get("target_attrs")]
    print(f"Task2 train rows with gold: {len(rows)}")

    cache_dir = Path(args.media_cache_dir)
    dataset_dir = Path(args.dataset_dir).resolve()

    samples = []
    skipped = 0
    by_type: dict[str, list] = defaultdict(list)
    for row in rows:
        img = resolve_cached_image(row["media_paths"], cache_dir)
        if img is None:
            skipped += 1
            continue
        try:
            rel = img.resolve().relative_to(dataset_dir).as_posix()
        except ValueError:
            rel = img.resolve().as_posix()  # outside dataset_dir -> absolute
        sample = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_instruction(row["type"])},
                {"role": "assistant",
                 "content": json.dumps({"target_attrs": row["target_attrs"]},
                                       ensure_ascii=False, separators=(",", ":"))},
            ],
            "images": [rel],
            "_id": str(row["id"]),
            "_type": row["type"],
        }
        samples.append(sample)
        by_type[row["type"]].append(sample)

    if skipped:
        print(f"WARNING: skipped {skipped} rows with no cached image "
              f"(run download_media_cache.py --input_file {args.train_file} first)")

    # stratified train/dev split
    train, dev = [], []
    for t, group in by_type.items():
        rng.shuffle(group)
        n_dev = max(1, int(round(len(group) * args.dev_ratio))) if len(group) > 1 else 0
        dev.extend(group[:n_dev])
        train.extend(group[n_dev:])
    rng.shuffle(train)
    rng.shuffle(dev)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_sharegpt(out_dir / "task2_sft_train.json", train)
    _write_sharegpt(out_dir / "task2_sft_dev.json", dev)
    # dev id/type order index (for dev evaluation: map predictions back to ids)
    from io_utils import write_jsonl
    write_jsonl(out_dir / "task2_sft_dev_index.jsonl",
                [{"id": s["_id"], "type": s["_type"], "image_ok": True} for s in dev])
    print(f"train={len(train)} dev={len(dev)}")
    for t in TYPE_FIELDS:
        ntr = sum(1 for s in train if s["_type"] == t)
        nde = sum(1 for s in dev if s["_type"] == t)
        print(f"  {t}: train={ntr} dev={nde}")

    _register(args.dataset_info_file, {
        "travel_task2_sft_train": "task2_sft_train.json",
        "travel_task2_sft_dev": "task2_sft_dev.json",
    })


def _write_sharegpt(path: Path, samples: list[dict]) -> None:
    # strip helper keys before writing
    clean = [{"messages": s["messages"], "images": s["images"]} for s in samples]
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path} ({len(clean)} samples)")


def _register(info_file: str, datasets: dict[str, str]) -> None:
    info_path = Path(info_file)
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    for name, fname in datasets.items():
        info[name] = {
            "file_name": fname,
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
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"registered {list(datasets)} in {info_file}")


if __name__ == "__main__":
    main()
