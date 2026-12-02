from __future__ import annotations

import argparse

from task1_v3_utils import JOINT_INSTRUCTION, SYSTEM_PROMPT, clean_passage
from io_utils import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build joint_extract prompts for the test set so LLaMAFactory predict can run."
    )
    parser.add_argument("--test_file", default="tianchi/travel/test_a.jsonl")
    parser.add_argument("--output_file", default="tianchi/travel/data/task1_v3_test_predict.jsonl")
    parser.add_argument("--dataset_name", default="travel_task1_v3_test_predict")
    parser.add_argument("--dataset_info_file", default="tianchi/travel/data/dataset_info.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_rows = [row for row in read_jsonl(args.test_file) if "passage" in row]

    records = []
    for row in test_rows:
        passage = clean_passage(row.get("passage", ""))
        records.append(
            {
                "id": str(row["id"]),
                "task": "task1_v3_joint_extract",
                "system": SYSTEM_PROMPT,
                "instruction": JOINT_INSTRUCTION,
                "input": f"文本：\n{passage}",
                # placeholder output; predict ignores it but the column must exist
                "output": "{}",
            }
        )

    write_jsonl(args.output_file, records)
    print(f"Wrote {len(records)} test predict prompts to {args.output_file}")

    # register dataset
    import json
    from pathlib import Path

    info_path = Path(args.dataset_info_file)
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info[args.dataset_name] = {
        "file_name": Path(args.output_file).name,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
            "system": "system",
        },
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Registered {args.dataset_name} in {args.dataset_info_file}")


if __name__ == "__main__":
    main()
