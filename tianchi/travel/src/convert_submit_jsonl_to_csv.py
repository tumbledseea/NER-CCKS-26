from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from io_utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Travel JSONL submission to CSV.")
    parser.add_argument("--input_file", default="tianchi/travel/outputs/submit_vllm_qwen3_5_9b.jsonl")
    parser.add_argument("--output_file", default="tianchi/travel/outputs/submit_vllm_qwen3_5_9b.csv")
    parser.add_argument("--test_file", default="tianchi/travel/test_a.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input_file)
    order = {row["id"]: index for index, row in enumerate(read_jsonl(args.test_file))}
    rows.sort(key=lambda row: order.get(row["id"], 10**9))

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "entities", "relations", "target_attrs"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "entities": _json_column(row.get("entities", "")),
                    "relations": _json_column(row.get("relations", "")),
                    "target_attrs": _json_column(row.get("target_attrs", "")),
                }
            )

    print(f"wrote {output_path} rows={len(rows)}")


def _json_column(value: object) -> str:
    if value == "":
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
