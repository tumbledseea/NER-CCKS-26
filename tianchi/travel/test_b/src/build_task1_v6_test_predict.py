from __future__ import annotations

"""Build Task1 v6 joint-extract predict prompts for test/dev inference.

The v6 Task1 adapter is trained with the stricter joint instruction from
build_task1_v6_entity_sft.py.  This builder keeps test inference aligned with
the v6 full-data Task1 training path.
"""

import argparse
import json
import sys
from pathlib import Path

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task1_v3_utils import SYSTEM_PROMPT, clean_passage
from build_task1_v6_entity_sft import ANNOTATION_GUIDE_V6
from task1_mve_common import DEFAULT_VIEWS, build_view_instruction, view_json_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Task1 v6 joint predict prompts.")
    parser.add_argument("--test_file", default="tianchi/travel/test_b.jsonl")
    parser.add_argument("--output_file", default="tianchi/travel/test_b/data/test_b/task1_test_b_v6_predict.jsonl")
    parser.add_argument("--dataset_name", default="travel_task1_v6_test_b_predict")
    parser.add_argument("--dataset_info_file", default="tianchi/travel/test_b/data/test_b/dataset_info.json")
    parser.add_argument("--view", default="standard", choices=DEFAULT_VIEWS)
    parser.add_argument("--only_ids_file", default=None,
                        help="Optional file with one id per line for subset retry.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    only_ids = load_only_ids(args.only_ids_file)
    rows = [
        row for row in read_jsonl(args.test_file)
        if "passage" in row and (only_ids is None or str(row["id"]) in only_ids)
    ]
    if only_ids is not None:
        print(f"Subset: {len(rows)}/{len(only_ids)} requested ids matched")

    records = []
    for row in rows:
        records.append({
            "id": str(row["id"]),
            "task": f"task1_v6_joint_{args.view}",
            "system": SYSTEM_PROMPT,
            "instruction": build_view_instruction(args.view, ANNOTATION_GUIDE_V6),
            "input": f"文本：\n{clean_passage(row.get('passage', ''))}",
            "output": "{}",
        })

    write_jsonl(args.output_file, records)
    register_dataset(args.dataset_info_file, args.dataset_name, Path(args.output_file).name)
    schema_path = write_view_schema(args.output_file, args.view)
    print(f"Wrote {len(records)} Task1 v6 predict prompts to {args.output_file}")
    print(f"Registered {args.dataset_name} in {args.dataset_info_file}")
    print(f"Wrote view schema for guided decoding: {schema_path}")


def write_view_schema(output_file: str, view: str) -> Path:
    output_path = Path(output_file)
    schema_path = output_path.with_name(output_path.stem + ".schema.json")
    schema_path.write_text(
        json.dumps(view_json_schema(view), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return schema_path


def load_only_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    ids = {line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}
    return ids or None


def register_dataset(info_file: str, dataset_name: str, file_name: str) -> None:
    info_path = Path(info_file)
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    info[dataset_name] = {
        "file_name": file_name,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
            "system": "system",
        },
    }
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
