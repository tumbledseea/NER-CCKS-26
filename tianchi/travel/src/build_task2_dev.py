from __future__ import annotations

"""Split the 100 labelled Task2 train rows into a dev eval set and a few-shot pool.

To keep the dev Micro-F1 honest, the rows used as in-prompt few-shot examples are
held OUT of the dev set (no leakage). For each type we reserve the densest gold
row as the shot; everything else becomes dev.

Outputs:
  data/task2_dev.jsonl    -- eval set (gold target_attrs kept), shot rows excluded
  data/task2_shots.json   -- {"<type>": {"id":..., "target_attrs":...}} for few-shot
"""

import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from io_utils import read_jsonl, write_jsonl
from task2_schema import TYPE_SCHEMAS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Task2 dev set and few-shot pool.")
    p.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    p.add_argument("--dev_file", default="tianchi/travel/data/task2_dev.jsonl")
    p.add_argument("--shots_file", default="tianchi/travel/data/task2_shots.json")
    return p.parse_args()


def _density(row: dict) -> int:
    """Number of multi_pair items in gold -- proxy for a rich, representative example."""
    type_ = row["type"]
    attrs = row.get("target_attrs", {})
    n = 0
    for json_key, field in TYPE_SCHEMAS[type_].items():
        if field["kind"] != "multi_pair":
            continue
        val = attrs.get(json_key)
        if isinstance(val, list):
            n += len(val)
    return n


def main() -> None:
    args = parse_args()
    rows = [r for r in read_jsonl(args.train_file) if r.get("target_attrs") and r.get("type") in TYPE_SCHEMAS]

    # pick one densest shot per type (deterministic: density then id)
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)

    shots: dict[str, dict] = {}
    shot_ids: set[str] = set()
    for type_, group in by_type.items():
        best = max(group, key=lambda r: (_density(r), str(r["id"])))
        shots[type_] = {"id": str(best["id"]), "target_attrs": best["target_attrs"]}
        shot_ids.add(str(best["id"]))

    dev = [r for r in rows if str(r["id"]) not in shot_ids]

    write_jsonl(args.dev_file, dev)
    Path(args.shots_file).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.shots_file).open("w", encoding="utf-8") as f:
        json.dump(shots, f, ensure_ascii=False, indent=2)

    print(f"wrote {args.dev_file} dev_rows={len(dev)} (held-out shots={len(shot_ids)})")
    from collections import Counter
    print("  dev type dist:", dict(Counter(r["type"] for r in dev)))
    print(f"wrote {args.shots_file} shot_ids={sorted(shot_ids)}")


if __name__ == "__main__":
    main()
