from __future__ import annotations

"""Build Task2 multimodal PREDICT data (ShareGPT format) for the test set.

Emits one ShareGPT example per Task2 test row with an empty assistant turn
(placeholder, required by LlamaFactory predict). Also writes an id-order index
so the prediction output can be mapped back to test ids in Stage 3."""

import argparse
import json
from pathlib import Path

from io_utils import read_jsonl, write_jsonl
from task2_sft_common import SYSTEM_PROMPT, TYPE_FIELDS, build_user_instruction, resolve_cached_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Task2 multimodal predict data (ShareGPT).")
    p.add_argument("--test_file", default="tianchi/travel/test_a.jsonl")
    p.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    p.add_argument("--output_file", default="tianchi/travel/data/task2_predict.json")
    p.add_argument("--index_file", default="tianchi/travel/data/task2_predict_index.jsonl",
                   help="id/type order index, same length as predict output")
    p.add_argument("--dataset_dir", default="tianchi/travel/data")
    p.add_argument("--dataset_name", default="travel_task2_predict")
    p.add_argument("--dataset_info_file", default="tianchi/travel/data/dataset_info.json")
    p.add_argument("--only_ids", default=None,
                   help="Comma-separated test ids to keep (subset rebuild for retry).")
    p.add_argument("--only_ids_file", default=None,
                   help="File with one test id per line; combined with --only_ids.")
    return p.parse_args()


def _load_only_ids(args: argparse.Namespace) -> set[str] | None:
    ids: set[str] = set()
    if args.only_ids:
        ids.update(x.strip() for x in args.only_ids.split(",") if x.strip())
    if args.only_ids_file:
        for line in Path(args.only_ids_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(line.strip())
    return ids or None


def main() -> None:
    args = parse_args()
    only_ids = _load_only_ids(args)
    rows = [r for r in read_jsonl(args.test_file)
            if r.get("media_paths") and r.get("type") in TYPE_FIELDS
            and (only_ids is None or str(r["id"]) in only_ids)]
    if only_ids is not None:
        print(f"Subset rebuild: {len(rows)}/{len(only_ids)} requested ids matched")
    print(f"Task2 test rows: {len(rows)}")

    cache_dir = Path(args.media_cache_dir)
    dataset_dir = Path(args.dataset_dir).resolve()

    samples = []
    index = []
    skipped = 0
    for row in rows:
        img = resolve_cached_image(row["media_paths"], cache_dir)
        if img is None:
            skipped += 1
            # still emit an index entry so downstream knows it was empty
            index.append({"id": str(row["id"]), "type": row["type"], "image_ok": False})
            continue
        try:
            rel = img.resolve().relative_to(dataset_dir).as_posix()
        except ValueError:
            rel = img.resolve().as_posix()
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_instruction(row["type"])},
                {"role": "assistant", "content": ""},
            ],
            "images": [rel],
        })
        index.append({"id": str(row["id"]), "type": row["type"], "image_ok": True})

    if skipped:
        print(f"WARNING: {skipped} test rows had no cached image (will get empty target_attrs)")

    out = Path(args.output_file)
    out.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(args.index_file, index)
    print(f"wrote {out} ({len(samples)} samples), index {args.index_file} ({len(index)} rows)")

    info_path = Path(args.dataset_info_file)
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info[args.dataset_name] = {
        "file_name": out.name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {
            "role_tag": "role", "content_tag": "content",
            "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system",
        },
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"registered {args.dataset_name}")


if __name__ == "__main__":
    main()
