from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from io_utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Task1 entity/relation micro-F1 against gold.")
    parser.add_argument("--pred_file", required=True, help="Prediction JSONL: {id, entities, relations}")
    parser.add_argument("--gold_file", required=True, help="Gold JSONL with entities/relations (e.g. train.jsonl)")
    parser.add_argument("--limit_ids", default="", help="Optional comma-separated id whitelist")
    return parser.parse_args()


def normalize(text: Any) -> str:
    """Mirror the competition's string normalization: strip, full->half width, drop spaces."""
    s = str(text).strip()
    s = s.translate({0x3000: 0x20})
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    s = re.sub(r"\s+", "", s)
    return s


def entity_key(entity: Any) -> str:
    return normalize(entity)


def relation_key(rel: dict) -> tuple[str, str, str]:
    return (
        normalize(rel.get("subject", "")),
        normalize(rel.get("description", "")),
        normalize(rel.get("object", "")),
    )


def prf(tp: int, pred: int, gold: int) -> tuple[float, float, float]:
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def main() -> None:
    args = parse_args()
    gold_rows = {str(r["id"]): r for r in read_jsonl(args.gold_file) if "entities" in r}
    pred_rows = {str(r["id"]): r for r in read_jsonl(args.pred_file)}

    ids = set(pred_rows) & set(gold_rows)
    if args.limit_ids:
        whitelist = {x.strip() for x in args.limit_ids.split(",") if x.strip()}
        ids &= whitelist
    if not ids:
        raise SystemExit("no overlapping ids between pred and gold")

    ent_tp = ent_pred = ent_gold = 0
    rel_tp = rel_pred = rel_gold = 0
    for rid in ids:
        g, p = gold_rows[rid], pred_rows[rid]
        ge = {entity_key(e) for e in g.get("entities", [])}
        pe = {entity_key(e) for e in p.get("entities", [])}
        ent_tp += len(ge & pe)
        ent_pred += len(pe)
        ent_gold += len(ge)

        gr = {relation_key(r) for r in g.get("relations", [])}
        pr = {relation_key(r) for r in p.get("relations", [])}
        rel_tp += len(gr & pr)
        rel_pred += len(pr)
        rel_gold += len(gr)

    ep, er, ef = prf(ent_tp, ent_pred, ent_gold)
    rp, rr, rf = prf(rel_tp, rel_pred, rel_gold)
    task1 = ef * 0.6 + rf * 0.4

    print(f"evaluated ids: {len(ids)}")
    print(f"entity   P={ep:.4f} R={er:.4f} F1={ef:.4f}  (tp={ent_tp} pred={ent_pred} gold={ent_gold})")
    print(f"relation P={rp:.4f} R={rr:.4f} F1={rf:.4f}  (tp={rel_tp} pred={rel_pred} gold={rel_gold})")
    print(f"task1 score = entity_F1*0.6 + relation_F1*0.4 = {task1:.4f}")


if __name__ == "__main__":
    main()
