from __future__ import annotations

"""Mine gold (element -> feature) and (name -> sub) co-occurrence from train.jsonl.

The controlled vocabulary (task2_label_vocab.json) stores specific_feature and
sub_type/sub_style as flat lists, disconnected from their parent element/name.
But gold target_attrs only ever pair them in a constrained way. We mine those
constraints so the prompt can present grouped candidates and the post-processor
can drop combos that never appear in gold.

Output: data/task2_feature_groups.json
{
  "types": {
    "<type>": {
      "visual_features": { "<element>": ["<feature>", ...], ... },
      "<single_field>":  { "<name>":    ["<sub>", ...], ... },
      ...
    }
  },
  "examples": { "<type>": <one gold target_attrs dict> }
}
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from io_utils import read_jsonl
from task2_schema import TYPE_SCHEMAS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build gold co-occurrence groups for Task2.")
    p.add_argument("--train_file", default="tianchi/travel/train.jsonl")
    p.add_argument("--output_file", default="tianchi/travel/data/task2_feature_groups.json")
    return p.parse_args()


def _add(groups: dict, type_: str, field: str, name: str, sub: str) -> None:
    if not name or not sub:
        return
    bucket = groups[type_].setdefault(field, defaultdict(list))
    if sub not in bucket[name]:
        bucket[name].append(sub)


def main() -> None:
    args = parse_args()
    rows = [r for r in read_jsonl(args.train_file) if r.get("target_attrs") and r.get("type") in TYPE_SCHEMAS]

    groups: dict[str, dict] = defaultdict(dict)
    examples: dict[str, dict] = {}
    # pick the example with the densest visual_features so the model sees a rich target
    best_density: dict[str, int] = defaultdict(int)

    for row in rows:
        type_ = row["type"]
        attrs = row["target_attrs"]
        schema = TYPE_SCHEMAS[type_]

        density = 0
        for json_key, field in schema.items():
            name_key, sub_key = field["keys"]
            val = attrs.get(json_key)
            pairs = [val] if field["kind"] == "single_pair" else (val if isinstance(val, list) else [])
            for pair in pairs:
                if not isinstance(pair, dict):
                    continue
                name = str(pair.get(name_key, "")).strip()
                sub_raw = pair.get(sub_key, "")
                subs = sub_raw if isinstance(sub_raw, list) else [sub_raw]
                for sub in subs:
                    _add(groups, type_, json_key, name, str(sub).strip())
                    if field["kind"] == "multi_pair":
                        density += 1

        if density >= best_density[type_]:
            best_density[type_] = density
            examples[type_] = attrs

    out = {
        "types": {t: {f: dict(b) for f, b in fields.items()} for t, fields in groups.items()},
        "examples": examples,
    }
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"wrote {out_path}")
    for t, fields in out["types"].items():
        for field, bucket in fields.items():
            n_combos = sum(len(v) for v in bucket.values())
            print(f"  [{t}] {field}: {len(bucket)} names -> {n_combos} combos")


if __name__ == "__main__":
    main()
