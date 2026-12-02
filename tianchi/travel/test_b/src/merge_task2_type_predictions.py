from __future__ import annotations

"""Merge per-type generated_predictions.jsonl files into one Task2 run.

The existing voting/grid scripts expect one generated_predictions.jsonl aligned
with one combined index. Type-LoRA inference produces three files, each aligned
with its own type index. This script stitches those three files back into the
combined image_ok order so the downstream voting code can be reused as-is.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task2_sft_common import TYPE_FIELDS


ENTITY_TYPES = tuple(TYPE_FIELDS.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Task2 type-LoRA prediction runs.")
    parser.add_argument("--combined_index", required=True)
    parser.add_argument("--output_file", required=True)
    for entity_type in ENTITY_TYPES:
        parser.add_argument(f"--{entity_type}_index", required=True)
        parser.add_argument(f"--{entity_type}_predict", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    combined_index = read_jsonl(args.combined_index)
    prediction_by_id: dict[str, dict[str, Any]] = {}

    for entity_type in ENTITY_TYPES:
        index_file = getattr(args, f"{entity_type}_index")
        predict_file = getattr(args, f"{entity_type}_predict")
        type_index = read_jsonl(index_file)
        type_preds = read_jsonl(predict_file)
        ok_entries = [row for row in type_index if row.get("image_ok")]
        if len(ok_entries) != len(type_preds):
            raise SystemExit(
                f"{entity_type}: predictions={len(type_preds)} image_ok_rows={len(ok_entries)} "
                f"({predict_file} vs {index_file})"
            )
        for entry, pred in zip(ok_entries, type_preds, strict=True):
            prediction_by_id[str(entry["id"])] = pred

    merged: list[dict[str, Any]] = []
    missing: list[str] = []
    for entry in combined_index:
        if not entry.get("image_ok"):
            continue
        row_id = str(entry["id"])
        pred = prediction_by_id.get(row_id)
        if pred is None:
            missing.append(row_id)
            continue
        merged.append(pred)

    if missing:
        raise SystemExit(f"missing predictions for {len(missing)} image_ok ids, first ids={missing[:20]}")

    write_jsonl(args.output_file, merged)
    print(f"wrote {args.output_file} rows={len(merged)}")


if __name__ == "__main__":
    main()
