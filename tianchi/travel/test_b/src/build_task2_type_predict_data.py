from __future__ import annotations

"""Build per-entity-type Task2 predict datasets for dev/test inference."""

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
from task2_sft_common import SYSTEM_PROMPT, TYPE_FIELDS, build_user_instruction, resolve_cached_image


ENTITY_TYPES = tuple(TYPE_FIELDS.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Task2 per-type predict data.")
    parser.add_argument("--test_file", default="tianchi/travel/test_b.jsonl")
    parser.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/data/test_b/task2")
    parser.add_argument("--dataset_dir", default="tianchi/travel/test_b/data/test_b/task2")
    parser.add_argument("--dataset_info_file", default=None)
    parser.add_argument("--split_name", default=None,
                        help="Used in file/dataset names. Defaults to the test file stem.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_name = args.split_name or Path(args.test_file).stem
    safe_split = safe_name(split_name)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_info_file = Path(args.dataset_info_file) if args.dataset_info_file else out_dir / "dataset_info.json"

    rows = [
        row for row in read_jsonl(args.test_file)
        if row.get("media_paths") and row.get("type") in TYPE_FIELDS
    ]
    print(f"Task2 predict rows: {len(rows)}")

    cache_dir = Path(args.media_cache_dir)
    dataset_dir = Path(args.dataset_dir).resolve()
    samples_by_type: dict[str, list[dict[str, Any]]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    index_by_type: dict[str, list[dict[str, Any]]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    combined_index: list[dict[str, Any]] = []

    for row in rows:
        entity_type = str(row["type"])
        entry = {"id": str(row["id"]), "type": entity_type, "image_ok": False}
        sample = build_predict_sample(row, cache_dir, dataset_dir)
        if sample is not None:
            entry["image_ok"] = True
            samples_by_type[entity_type].append(sample)
        index_by_type[entity_type].append(entry)
        combined_index.append(entry)

    registrations: dict[str, str] = {}
    for entity_type in ENTITY_TYPES:
        file_name = f"task2_{safe_split}_{entity_type}_predict.json"
        dataset_name = f"travel_task2_type_{safe_split}_{entity_type}_predict"
        output_file = out_dir / file_name
        output_file.write_text(
            json.dumps(samples_by_type[entity_type], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        write_jsonl(out_dir / f"task2_{safe_split}_{entity_type}_predict_index.jsonl",
                    index_by_type[entity_type])
        registrations[dataset_name] = file_name
        n_ok = sum(1 for row in index_by_type[entity_type] if row.get("image_ok"))
        print(f"wrote {output_file} ({n_ok}/{len(index_by_type[entity_type])} image_ok)")

    write_jsonl(out_dir / f"task2_{safe_split}_type_predict_index.jsonl", combined_index)
    register_datasets(dataset_info_file, registrations)
    missing = [row["id"] for row in combined_index if not row.get("image_ok")]
    if missing:
        print(f"WARNING: missing cached images for {len(missing)} rows, first ids={missing[:20]}")


def build_predict_sample(
    row: dict[str, Any],
    cache_dir: Path,
    dataset_dir: Path,
) -> dict[str, Any] | None:
    image = resolve_cached_image(row["media_paths"], cache_dir)
    if image is None:
        return None
    try:
        image_path = image.resolve().relative_to(dataset_dir).as_posix()
    except ValueError:
        image_path = image.resolve().as_posix()
    entity_type = str(row["type"])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_instruction(entity_type)},
            {"role": "assistant", "content": ""},
        ],
        "images": [image_path],
    }


def register_datasets(info_file: Path, datasets: dict[str, str]) -> None:
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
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


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_") or "predict"


if __name__ == "__main__":
    main()
