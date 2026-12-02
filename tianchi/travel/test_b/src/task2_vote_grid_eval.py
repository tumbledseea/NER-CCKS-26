from __future__ import annotations

"""Grid-search Task2 inference voting thresholds on dev predictions.

This script does not run or train the model.  It reuses existing sampled
generated_predictions.jsonl files, snaps every sample to the controlled vocab,
then searches voting thresholds for better dev F1.
"""

import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

_shared_src = Path(__file__).resolve().parents[2] / "src"
if str(_shared_src) not in sys.path:
    sys.path.insert(0, str(_shared_src))

from eval_task2_f1 import flatten
from io_utils import read_jsonl, write_jsonl
from task2_postprocess import snap_to_vocab
from task2_predict_to_submission import try_parse_json
from task2_schema import TYPE_SCHEMAS


ENTITY_TYPES = ("architectural_spot", "artifacts", "landscape")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search Task2 vote thresholds on dev samples.")
    parser.add_argument("--predict_files", nargs="+", required=True)
    parser.add_argument("--index_file", default="tianchi/travel/data/task2_sft_dev_index.jsonl")
    parser.add_argument("--gold_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--vocab_file", default="tianchi/travel/data/task2_label_vocab.json")
    parser.add_argument("--feature_groups_file", default="tianchi/travel/data/task2_feature_groups.json")
    parser.add_argument("--output_dir", default="tianchi/travel/test_b/outputs/task2_dev_grid")
    parser.add_argument("--max_threshold", type=int, default=5,
                        help="Search thresholds from 1..max_threshold. 5 is enough for 10-sample vote.")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--write_best_submission", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = read_jsonl(args.index_file)
    ok_entries = [row for row in index if row.get("image_ok")]
    runs = [read_jsonl(path) for path in args.predict_files]
    for path, run in zip(args.predict_files, runs, strict=True):
        if len(run) != len(ok_entries):
            raise SystemExit(f"{path}: predictions={len(run)} image_ok_rows={len(ok_entries)}")

    vocab = json.loads(Path(args.vocab_file).read_text(encoding="utf-8"))
    groups = {}
    if args.feature_groups_file and Path(args.feature_groups_file).exists():
        groups = json.loads(Path(args.feature_groups_file).read_text(encoding="utf-8"))
    gold_by_id = {
        str(row["id"]): row
        for row in read_jsonl(args.gold_file)
        if "target_attrs" in row
    }

    snapped_by_id = build_snapped_by_id(ok_entries, runs, vocab, groups)
    threshold_values = list(range(1, min(args.max_threshold, len(runs)) + 1))

    print(f"samples={len(runs)} dev_rows={len(index)} image_ok={len(ok_entries)}")
    print(f"search thresholds={threshold_values}")

    global_results = search_global(index, snapped_by_id, gold_by_id, threshold_values)
    write_jsonl(out_dir / "global_grid.jsonl", global_results)
    print_top("Global threshold grid", global_results, args.top_k)

    best_global = global_results[0]
    type_multi_results = search_type_multi(
        index,
        snapped_by_id,
        gold_by_id,
        threshold_values,
        single_threshold=int(best_global["single_threshold"]),
    )
    write_jsonl(out_dir / "type_multi_grid.jsonl", type_multi_results)
    print_top("Type-specific multi threshold grid", type_multi_results, args.top_k)

    best_type_multi = type_multi_results[0]
    type_full_results = search_type_single_and_multi(
        index,
        snapped_by_id,
        gold_by_id,
        threshold_values,
        fixed_multi_thresholds=best_type_multi["multi_thresholds"],
    )
    write_jsonl(out_dir / "type_single_grid.jsonl", type_full_results)
    print_top("Type-specific single threshold grid", type_full_results, args.top_k)

    best = max([global_results[0], type_multi_results[0], type_full_results[0]], key=lambda row: row["micro"]["f1"])
    best_path = out_dir / "best_config.json"
    best_path.write_text(json.dumps(best, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nBest config:")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"wrote {best_path}")

    if args.write_best_submission:
        rows = vote_submission(
            index,
            snapped_by_id,
            best["single_thresholds"],
            best["multi_thresholds"],
        )
        output_file = out_dir / "task2_dev_voted_best.jsonl"
        write_jsonl(output_file, rows)
        print(f"wrote best dev submission: {output_file}")


def build_snapped_by_id(
    ok_entries: list[dict[str, Any]],
    runs: list[list[dict[str, Any]]],
    vocab: dict[str, Any],
    groups: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    snapped_by_id: dict[str, list[dict[str, Any]]] = {}
    for col, entry in enumerate(ok_entries):
        items: list[dict[str, Any]] = []
        for run in runs:
            raw = try_parse_json(run[col].get("predict", "")) or {}
            items.append(snap_to_vocab(raw, entry["type"], vocab, groups))
        snapped_by_id[str(entry["id"])] = items
    return snapped_by_id


def search_global(
    index: list[dict[str, Any]],
    snapped_by_id: dict[str, list[dict[str, Any]]],
    gold_by_id: dict[str, dict[str, Any]],
    threshold_values: list[int],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for single_threshold, multi_threshold in product(threshold_values, repeat=2):
        single = {entity_type: single_threshold for entity_type in ENTITY_TYPES}
        multi = {entity_type: multi_threshold for entity_type in ENTITY_TYPES}
        metrics = evaluate(index, snapped_by_id, gold_by_id, single, multi)
        results.append({
            "mode": "global",
            "single_threshold": single_threshold,
            "multi_threshold": multi_threshold,
            "single_thresholds": single,
            "multi_thresholds": multi,
            **metrics,
        })
    return sorted_results(results)


def search_type_multi(
    index: list[dict[str, Any]],
    snapped_by_id: dict[str, list[dict[str, Any]]],
    gold_by_id: dict[str, dict[str, Any]],
    threshold_values: list[int],
    single_threshold: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    single = {entity_type: single_threshold for entity_type in ENTITY_TYPES}
    for values in product(threshold_values, repeat=len(ENTITY_TYPES)):
        multi = dict(zip(ENTITY_TYPES, values, strict=True))
        metrics = evaluate(index, snapped_by_id, gold_by_id, single, multi)
        results.append({
            "mode": "type_multi",
            "single_threshold": single_threshold,
            "single_thresholds": single,
            "multi_thresholds": multi,
            **metrics,
        })
    return sorted_results(results)


def search_type_single_and_multi(
    index: list[dict[str, Any]],
    snapped_by_id: dict[str, list[dict[str, Any]]],
    gold_by_id: dict[str, dict[str, Any]],
    threshold_values: list[int],
    fixed_multi_thresholds: dict[str, int],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for values in product(threshold_values, repeat=len(ENTITY_TYPES)):
        single = dict(zip(ENTITY_TYPES, values, strict=True))
        metrics = evaluate(index, snapped_by_id, gold_by_id, single, fixed_multi_thresholds)
        results.append({
            "mode": "type_single",
            "single_thresholds": single,
            "multi_thresholds": fixed_multi_thresholds,
            **metrics,
        })
    return sorted_results(results)


def sorted_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["micro"]["f1"], row["micro"]["precision"], row["micro"]["recall"]), reverse=True)


def evaluate(
    index: list[dict[str, Any]],
    snapped_by_id: dict[str, list[dict[str, Any]]],
    gold_by_id: dict[str, dict[str, Any]],
    single_thresholds: dict[str, int],
    multi_thresholds: dict[str, int],
) -> dict[str, Any]:
    rows = vote_submission(index, snapped_by_id, single_thresholds, multi_thresholds)
    pred_by_id = {str(row["id"]): row for row in rows}

    total = [0, 0, 0]
    per_type: dict[str, list[int]] = {}
    for rid, gold in gold_by_id.items():
        pred = pred_by_id.get(rid)
        if not pred:
            continue
        entity_type = str(gold.get("type", pred.get("type", "")))
        gold_flat = flatten(entity_type, gold.get("target_attrs", {}))
        pred_flat = flatten(entity_type, pred.get("target_attrs", {}))
        counts = [len(gold_flat & pred_flat), len(pred_flat), len(gold_flat)]
        total = [a + b for a, b in zip(total, counts, strict=True)]
        bucket = per_type.setdefault(entity_type, [0, 0, 0])
        for i, value in enumerate(counts):
            bucket[i] += value

    return {
        "micro": counts_to_metrics(*total),
        "per_type": {
            entity_type: counts_to_metrics(*counts)
            for entity_type, counts in sorted(per_type.items())
        },
    }


def vote_submission(
    index: list[dict[str, Any]],
    snapped_by_id: dict[str, list[dict[str, Any]]],
    single_thresholds: dict[str, int],
    multi_thresholds: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in index:
        row_id = str(entry["id"])
        entity_type = str(entry.get("type", ""))
        snapped_list = snapped_by_id.get(row_id, [])
        target_attrs = vote_entity(
            snapped_list,
            entity_type,
            single_threshold=single_thresholds.get(entity_type, 1),
            multi_threshold=multi_thresholds.get(entity_type, 1),
        )
        rows.append({"id": row_id, "target_attrs": target_attrs})
    return rows


def vote_entity(
    snapped_list: list[dict[str, Any]],
    entity_type: str,
    *,
    single_threshold: int,
    multi_threshold: int,
) -> dict[str, Any]:
    schema = TYPE_SCHEMAS.get(entity_type, {})
    result: dict[str, Any] = {}
    for json_key, field in schema.items():
        if field["kind"] == "single_pair":
            votes: Counter[tuple] = Counter()
            rep: dict[tuple, dict[str, Any]] = {}
            for snapped in snapped_list:
                value = snapped.get(json_key)
                if isinstance(value, dict) and value:
                    key = tuple(sorted(value.items()))
                    votes[key] += 1
                    rep.setdefault(key, value)
            if votes:
                key, count = votes.most_common(1)[0]
                if count >= single_threshold:
                    result[json_key] = rep[key]
        else:
            votes = Counter()
            rep = {}
            for snapped in snapped_list:
                seen_here: set[tuple] = set()
                for item in snapped.get(json_key) or []:
                    if isinstance(item, dict) and item:
                        key = tuple(sorted(item.items()))
                        if key not in seen_here:
                            votes[key] += 1
                            seen_here.add(key)
                            rep.setdefault(key, item)
            result[json_key] = [rep[key] for key, count in votes.items() if count >= multi_threshold]
    return result


def counts_to_metrics(tp: int, pred: int, gold: int) -> dict[str, Any]:
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "pred": pred,
        "gold": gold,
    }


def print_top(title: str, rows: list[dict[str, Any]], top_k: int) -> None:
    print(f"\n{title}")
    print("=" * len(title))
    for rank, row in enumerate(rows[:top_k], start=1):
        micro = row["micro"]
        print(
            f"{rank:>2}. mode={row['mode']:<11} "
            f"F1={micro['f1']:.4f} P={micro['precision']:.4f} R={micro['recall']:.4f} "
            f"single={row['single_thresholds']} multi={row['multi_thresholds']}"
        )


if __name__ == "__main__":
    main()
