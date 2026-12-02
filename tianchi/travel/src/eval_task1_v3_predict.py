from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval_task1_f1 import entity_key, relation_key, prf
from io_utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse LLaMAFactory predict output and compute Task1 v3 dev F1.")
    parser.add_argument("--predict_file", required=True, help="generated_predictions.jsonl from LLaMAFactory predict")
    parser.add_argument("--dev_file", required=True, help="task1_v3_sft_dev.jsonl (for IDs + gold output)")
    parser.add_argument("--gold_file", required=True, help="train.jsonl (gold entities/relations keyed by source id)")
    parser.add_argument("--task_filters", default="joint_extract",
                        help="Comma-separated task types to count toward F1 (default: joint_extract)")
    parser.add_argument("--top_n", type=int, default=3,
                        help="Print N random wrong predictions for inspection (default: 3)")
    return parser.parse_args()


def try_parse_json(text: str) -> dict | None:
    """Extract first JSON object from text, handling markdown fences and trailing noise."""
    text = text.strip()
    # Remove markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to find first { ... } with balanced braces
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass  # reset and continue looking
                start = -1
    return None


def compute_entity_f1(gold_entities: list[str], pred_entities: list[str]) -> dict[str, float]:
    ge = {entity_key(e) for e in gold_entities}
    pe = {entity_key(e) for e in pred_entities}
    tp = len(ge & pe)
    p, r, f = prf(tp, len(pe), len(ge))
    return {"tp": tp, "pred": len(pe), "gold": len(ge), "P": p, "R": r, "F1": f}


def compute_relation_f1(gold_relations: list[dict], pred_relations: list[dict]) -> dict[str, float]:
    gr = {relation_key(r) for r in gold_relations}
    pr = {relation_key(r) for r in pred_relations}
    tp = len(gr & pr)
    p, r, f = prf(tp, len(pr), len(gr))
    return {"tp": tp, "pred": len(pr), "gold": len(gr), "P": p, "R": r, "F1": f}


def load_gold_by_source_id(gold_file: str) -> dict[str, dict]:
    """Load original train.jsonl into {source_id: {entities, relations}}."""
    gold: dict[str, dict] = {}
    for row in read_jsonl(gold_file):
        sid = str(row["id"])
        gold[sid] = {
            "entities": [str(e) for e in row.get("entities", [])],
            "relations": row.get("relations", []),
        }
    return gold


def main() -> None:
    args = parse_args()
    task_filters = {t.strip() for t in args.task_filters.split(",")}

    # Load dev data (with IDs and gold outputs)
    dev_rows = list(read_jsonl(args.dev_file))
    # Load predict output
    predict_lines = [json.loads(line) for line in Path(args.predict_file).read_text(encoding="utf-8").strip().splitlines()
                     if line.strip()]

    if len(predict_lines) != len(dev_rows):
        raise SystemExit(
            f"Mismatch: predict has {len(predict_lines)} rows but dev has {len(dev_rows)} rows"
        )

    gold_source = load_gold_by_source_id(args.gold_file)

    # Per-task statistics
    per_task: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "parse_ok": 0, "json_parse_errs": 0})

    # F1 accumulation (across joint_extract only)
    f1_by_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"ent_tp": 0, "ent_pred": 0, "ent_gold": 0, "rel_tp": 0, "rel_pred": 0, "rel_gold": 0, "count": 0}
    )

    wrong_cases: list[dict] = []
    seen_wrong = 0

    for dev_row, pred_line in zip(dev_rows, predict_lines):
        task = dev_row.get("task", "")
        source_id = dev_row.get("source_id", "")
        row_id = dev_row.get("id", "")
        gold_output_str = dev_row.get("output", "{}")

        # Parse gold output
        gold_obj = try_parse_json(gold_output_str) or {}

        # Parse prediction
        pred_text = pred_line.get("predict", "")
        pred_obj = try_parse_json(pred_text)
        parse_ok = pred_obj is not None

        per_task[task]["total"] += 1
        if parse_ok:
            per_task[task]["parse_ok"] += 1

        # Only compute F1 for tasks matching filter
        if task in task_filters and parse_ok:
            gold_entities = gold_obj.get("entities", [])
            gold_relations = gold_obj.get("relations", [])
            pred_entities = pred_obj.get("entities", [])
            pred_relations = pred_obj.get("relations", [])

            acc = f1_by_task[task]
            ge = {entity_key(e) for e in gold_entities}
            pe = {entity_key(e) for e in pred_entities}
            acc["ent_tp"] += len(ge & pe)
            acc["ent_pred"] += len(pe)
            acc["ent_gold"] += len(ge)

            gr = {relation_key(r) for r in gold_relations}
            pr = {relation_key(r) for r in pred_relations}
            acc["rel_tp"] += len(gr & pr)
            acc["rel_pred"] += len(pr)
            acc["rel_gold"] += len(gr)
            acc["count"] += 1

            # Collect wrong cases for inspection
            # (entity or relation mismatch)
            if (ge != pe or gr != pr) and seen_wrong < args.top_n * 2:
                wrong_cases.append({
                    "id": row_id,
                    "source_id": source_id,
                    "task": task,
                    "gold_entities": list(ge),
                    "pred_entities": list(pe),
                    "gold_relations": list(gr),
                    "pred_relations": list(pr),
                    "raw_pred": pred_text[:300],
                })
                seen_wrong += 1

    # --- Print report ---
    print("=" * 60)
    print("Task1 v3 Dev Evaluation")
    print("=" * 60)

    # Per-task parse stats
    print(f"\n{'Task':<35s} {'Total':>6s} {'ParseOK':>8s} {'Rate':>7s}")
    print("-" * 60)
    for task_name in sorted(per_task):
        s = per_task[task_name]
        rate = s["parse_ok"] / s["total"] * 100 if s["total"] else 0
        print(f"{task_name:<35s} {s['total']:>6d} {s['parse_ok']:>8d} {rate:>6.1f}%")
    overall_ok = sum(s["parse_ok"] for s in per_task.values())
    overall_total = sum(s["total"] for s in per_task.values())
    print(f"{'ALL':<35s} {overall_total:>6d} {overall_ok:>8d} {overall_ok / overall_total * 100:>6.1f}%")

    # F1 per task
    print(f"\n{'Task':<35s} {'Count':>6s} {'EntP':>8s} {'EntR':>8s} {'EntF1':>8s} {'RelP':>8s} {'RelR':>8s} {'RelF1':>8s} {'Task1':>8s}")
    print("-" * 100)
    weighted_f1_total = 0.0
    for task_name in sorted(f1_by_task):
        acc = f1_by_task[task_name]
        if acc["count"] == 0:
            continue
        ep, er, ef = prf(acc["ent_tp"], acc["ent_pred"], acc["ent_gold"])
        rp, rr, rf = prf(acc["rel_tp"], acc["rel_pred"], acc["rel_gold"])
        task1 = ef * 0.6 + rf * 0.4
        weighted_f1_total += task1 * acc["count"]
        print(
            f"{task_name:<35s} {acc['count']:>6d} "
            f"{ep:>7.3f} {er:>7.3f} {ef:>7.3f} "
            f"{rp:>7.3f} {rr:>7.3f} {rf:>7.3f} {task1:>7.3f}"
        )

    total_count = sum(a["count"] for a in f1_by_task.values())
    if total_count:
        # Also compute micro-averaged F1 across all filter tasks
        all_ent_tp = sum(a["ent_tp"] for a in f1_by_task.values())
        all_ent_pred = sum(a["ent_pred"] for a in f1_by_task.values())
        all_ent_gold = sum(a["ent_gold"] for a in f1_by_task.values())
        all_rel_tp = sum(a["rel_tp"] for a in f1_by_task.values())
        all_rel_pred = sum(a["rel_pred"] for a in f1_by_task.values())
        all_rel_gold = sum(a["rel_gold"] for a in f1_by_task.values())

        aep, aer, aef = prf(all_ent_tp, all_ent_pred, all_ent_gold)
        arp, arr, arf = prf(all_rel_tp, all_rel_pred, all_rel_gold)
        micro_task1 = aef * 0.6 + arf * 0.4
        print(f"\n{'MICRO AVG':<35s} {total_count:>6d} "
              f"{aep:>7.3f} {aer:>7.3f} {aef:>7.3f} "
              f"{arp:>7.3f} {arr:>7.3f} {arf:>7.3f} {micro_task1:>7.3f}")

        avg_task1 = weighted_f1_total / total_count
        print(f"{'MACRO AVG (unweighted)':<35s} {total_count:>6d} "
              f"{'':>8s} {'':>8s} {'':>8s} {'':>8s} {'':>8s} {'':>8s} {avg_task1:>7.3f}")

    # Wrong case examples
    if wrong_cases:
        print(f"\n{'─' * 60}")
        print(f"Sample wrong predictions (showing up to {args.top_n}):")
        print(f"{'─' * 60}")
        for wc in wrong_cases[:args.top_n]:
            print(f"\n  id={wc['id']}  task={wc['task']}")
            print(f"  Gold entities  ({len(wc['gold_entities'])}): {sorted(wc['gold_entities'])[:8]}...")
            print(f"  Pred entities  ({len(wc['pred_entities'])}): {sorted(wc['pred_entities'])[:8]}...")
            print(f"  Gold relations ({len(wc['gold_relations'])}): {sorted(wc['gold_relations'])[:4]}...")
            print(f"  Pred relations ({len(wc['pred_relations'])}): {sorted(wc['pred_relations'])[:4]}...")


if __name__ == "__main__":
    main()
