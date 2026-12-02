from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the final test_b submit JSONL from cached Task1/Task2 submissions."
    )
    parser.add_argument("--travel_dir", default="tianchi/travel")
    parser.add_argument("--split", default="test_b")
    parser.add_argument("--test_file", default=None)
    parser.add_argument("--task1_file", default=None)
    parser.add_argument("--task2_file", default=None)
    parser.add_argument("--output_file", default=None)
    parser.add_argument("--copy_to_submit", action="store_true")
    parser.add_argument("--compare_to", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    travel_dir = Path(args.travel_dir)
    split = args.split
    safe_split = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in split)
    out_dir = travel_dir / "test_b" / "outputs" / safe_split

    test_file = Path(args.test_file) if args.test_file else travel_dir / f"{split}.jsonl"
    task1_file = Path(args.task1_file) if args.task1_file else out_dir / "variants" / f"submit_task1_{safe_split}_v7.jsonl"
    task2_file = Path(args.task2_file) if args.task2_file else out_dir / f"submit_task2_{safe_split}_grid_opt.jsonl"
    output_file = Path(args.output_file) if args.output_file else out_dir / f"submit_full_{safe_split}_v7_grid_opt.jsonl"

    test_rows = read_jsonl(test_file)
    task1 = {str(row["id"]): row for row in read_jsonl(task1_file)}
    task2 = {str(row["id"]): row for row in read_jsonl(task2_file)}

    merged: list[dict[str, Any]] = []
    missing_t1 = 0
    missing_t2 = 0
    for row in test_rows:
        row_id = str(row["id"])
        if "passage" in row:
            pred = task1.get(row_id)
            if pred is None:
                missing_t1 += 1
                merged.append({"id": row_id, "entities": [], "relations": []})
            else:
                merged.append(
                    {
                        "id": row_id,
                        "entities": pred.get("entities", []),
                        "relations": pred.get("relations", []),
                    }
                )
        else:
            pred = task2.get(row_id)
            if pred is None:
                missing_t2 += 1
                merged.append({"id": row_id, "target_attrs": {}})
            else:
                merged.append({"id": row_id, "target_attrs": pred.get("target_attrs", {})})

    write_jsonl(output_file, merged)
    print(f"wrote {output_file} rows={len(merged)}")
    print(f"task1={sum(1 for row in merged if 'entities' in row)} task2={sum(1 for row in merged if 'target_attrs' in row)}")
    if missing_t1 or missing_t2:
        print(f"WARNING missing task rows: task1={missing_t1} task2={missing_t2}")

    if args.copy_to_submit:
        submit_file = travel_dir / "submit.jsonl"
        write_jsonl(submit_file, merged)
        print(f"copied final submit to {submit_file}")

    if args.compare_to:
        expected = read_jsonl(args.compare_to)
        if expected != merged:
            raise SystemExit(f"generated output differs from {args.compare_to}")
        print(f"OK generated output matches {args.compare_to}")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
