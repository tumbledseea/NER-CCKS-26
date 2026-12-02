from __future__ import annotations

import argparse

from io_utils import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Task1 and Task2 submissions into one file, ordered by test_a.jsonl."
    )
    parser.add_argument("--task1_file", default="tianchi/travel/outputs/submit_task1_v3.jsonl")
    parser.add_argument("--task2_file", default="tianchi/travel/outputs/submit_task2_vlm.jsonl")
    parser.add_argument("--test_file", default="tianchi/travel/test_a.jsonl")
    parser.add_argument("--output_file", default="tianchi/travel/outputs/submit_v3_full.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task1 = {str(r["id"]): r for r in read_jsonl(args.task1_file)}
    task2 = {str(r["id"]): r for r in read_jsonl(args.task2_file)}

    merged = []
    missing_t1 = missing_t2 = 0
    for row in read_jsonl(args.test_file):
        rid = str(row["id"])
        if "passage" in row:  # Task1 row
            if rid in task1:
                r = task1[rid]
                merged.append({
                    "id": rid,
                    "entities": r.get("entities", []),
                    "relations": r.get("relations", []),
                })
            else:
                missing_t1 += 1
                merged.append({"id": rid, "entities": [], "relations": []})
        else:  # Task2 row
            if rid in task2:
                r = task2[rid]
                merged.append({"id": rid, "target_attrs": r.get("target_attrs", {})})
            else:
                missing_t2 += 1
                merged.append({"id": rid, "target_attrs": {}})

    write_jsonl(args.output_file, merged)
    print(f"Wrote {len(merged)} rows to {args.output_file}")
    print(f"  Task1 rows: {sum(1 for r in merged if 'entities' in r)}")
    print(f"  Task2 rows: {sum(1 for r in merged if 'target_attrs' in r)}")
    if missing_t1 or missing_t2:
        print(f"  WARNING: missing Task1={missing_t1}, Task2={missing_t2} (filled empty)")


if __name__ == "__main__":
    main()
