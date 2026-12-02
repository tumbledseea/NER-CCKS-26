from __future__ import annotations

"""Apply tuned Task2 voting thresholds to sampled predictions."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_shared_src = Path(__file__).resolve().parents[2] / "src"
if str(_shared_src) not in sys.path:
    sys.path.insert(0, str(_shared_src))

from io_utils import read_jsonl, write_jsonl
from task2_postprocess import snap_to_vocab
from task2_predict_to_submission import try_parse_json

from task2_vote_grid_eval import ENTITY_TYPES, vote_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vote Task2 predictions with tuned thresholds.")
    parser.add_argument("--predict_files", nargs="+", required=True)
    parser.add_argument("--index_file", required=True)
    parser.add_argument("--vocab_file", default="tianchi/travel/data/task2_label_vocab.json")
    parser.add_argument("--feature_groups_file", default="tianchi/travel/data/task2_feature_groups.json")
    parser.add_argument("--config_file", required=True,
                        help="best_config.json produced by task2_vote_grid_eval.py")
    parser.add_argument("--output_file", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
    single_thresholds = normalize_thresholds(config.get("single_thresholds", {}), default=1)
    multi_thresholds = normalize_thresholds(config.get("multi_thresholds", {}), default=2)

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

    snapped_by_id = build_snapped_by_id(ok_entries, runs, vocab, groups)
    rows = vote_submission(index, snapped_by_id, single_thresholds, multi_thresholds)
    write_jsonl(args.output_file, rows)
    print(f"wrote {args.output_file} rows={len(rows)}")
    print(f"single_thresholds={single_thresholds}")
    print(f"multi_thresholds={multi_thresholds}")


def normalize_thresholds(raw: dict[str, Any], default: int) -> dict[str, int]:
    return {entity_type: int(raw.get(entity_type, default)) for entity_type in ENTITY_TYPES}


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


if __name__ == "__main__":
    main()
