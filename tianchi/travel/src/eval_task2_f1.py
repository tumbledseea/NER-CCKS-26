from __future__ import annotations

"""Task2 attribute Micro-F1 against gold target_attrs.

Each attribute is flattened into comparable atomic tuples:
  single_pair field -> ("field", name, sub)
  multi_pair  field -> ("field", name, sub) for each list item
Micro-F1 over the multiset union of all rows.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from io_utils import read_jsonl
from task2_schema import TYPE_SCHEMAS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute Task2 attribute micro-F1.")
    p.add_argument("--pred_file", required=True)
    p.add_argument("--gold_file", required=True, help="JSONL with gold target_attrs (e.g. train.jsonl)")
    return p.parse_args()


def _norm(text: Any) -> str:
    s = str(text).strip().translate({0x3000: 0x20})
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    return re.sub(r"\s+", "", s)


def flatten(entity_type: str, attrs: dict) -> set[tuple]:
    if entity_type not in TYPE_SCHEMAS or not isinstance(attrs, dict):
        return set()
    out: set[tuple] = set()
    for json_key, field in TYPE_SCHEMAS[entity_type].items():
        name_key, sub_key = field["keys"]
        val = attrs.get(json_key)
        pairs = [val] if field["kind"] == "single_pair" else (val if isinstance(val, list) else [])
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            name = _norm(pair.get(name_key, ""))
            sub_raw = pair.get(sub_key, "")
            # gold sometimes stores multiple sub-values as a list within one pair
            subs = sub_raw if isinstance(sub_raw, list) else [sub_raw]
            for sub in subs:
                out.add((json_key, name, _norm(sub)))
    return out


def main() -> None:
    args = parse_args()
    gold = {str(r["id"]): r for r in read_jsonl(args.gold_file) if "target_attrs" in r}
    pred = {str(r["id"]): r for r in read_jsonl(args.pred_file)}
    ids = set(gold) & set(pred)
    if not ids:
        raise SystemExit("no overlapping ids between pred and gold")

    tp = n_pred = n_gold = 0
    per_type: dict[str, list[int]] = {}
    for rid in ids:
        etype = gold[rid].get("type", pred[rid].get("type", ""))
        g = flatten(etype, gold[rid].get("target_attrs", {}))
        p = flatten(etype, pred[rid].get("target_attrs", {}))
        tp += len(g & p)
        n_pred += len(p)
        n_gold += len(g)
        bucket = per_type.setdefault(etype, [0, 0, 0])
        bucket[0] += len(g & p)
        bucket[1] += len(p)
        bucket[2] += len(g)

    def prf(t, pr, gd):
        p = t / pr if pr else 0.0
        r = t / gd if gd else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f

    print(f"evaluated ids: {len(ids)}")
    for etype, (t, pr, gd) in sorted(per_type.items()):
        p, r, f = prf(t, pr, gd)
        print(f"  [{etype:18s}] P={p:.4f} R={r:.4f} F1={f:.4f} (tp={t} pred={pr} gold={gd})")
    p, r, f = prf(tp, n_pred, n_gold)
    print(f"task2 micro: P={p:.4f} R={r:.4f} F1={f:.4f} (tp={tp} pred={n_pred} gold={n_gold})")


if __name__ == "__main__":
    main()
