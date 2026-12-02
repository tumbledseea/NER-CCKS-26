from __future__ import annotations

import argparse
import json
from pathlib import Path

from io_utils import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract joint_extract rows from SFT dataset for evaluation.")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--dataset_info_file", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [row for row in read_jsonl(args.input_file) if row.get("task") == "task1_v3_joint_extract"]
    write_jsonl(args.output_file, rows)
    print(f"Filtered {len(rows)} joint_extract rows to {args.output_file}")

    # Register in dataset_info.json
    info_path = Path(args.dataset_info_file)
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
    else:
        info = {}
    info[args.dataset_name] = {
        "file_name": Path(args.output_file).name,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
            "system": "system",
        },
    }
    info_path.parent.mkdir(parents=True, exist_ok=True)
    with info_path.open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Registered {args.dataset_name} in {args.dataset_info_file}")


if __name__ == "__main__":
    main()
