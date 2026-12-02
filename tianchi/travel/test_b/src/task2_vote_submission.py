from __future__ import annotations

"""Vote a Task2 submission across multiple sampled predict runs.

Each run is a generated_predictions.jsonl (same row order as the index). For
every entity we parse + snap each sample, then aggregate:
  - single_pair fields  -> majority vote on the (name, sub) tuple
  - multi_pair fields   -> keep each (name, sub) pair seen in >= threshold runs
Sampling + voting denoises the degenerate/truncated single-shot outputs and
lifts exact-match Micro-F1. Rows still empty after voting are reported so the
caller can re-sample just those."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path

from io_utils import read_jsonl, write_jsonl
from task2_postprocess import snap_to_vocab
from task2_predict_to_submission import try_parse_json
from task2_schema import TYPE_SCHEMAS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vote Task2 submission over sampled runs.")
    p.add_argument("--predict_files", nargs="+", required=True,
                   help="generated_predictions.jsonl from each sampling run (>=1).")
    p.add_argument("--index_file", required=True)
    p.add_argument("--vocab_file", required=True)
    p.add_argument("--feature_groups_file", default=None)
    p.add_argument("--output_file", required=True)
    p.add_argument("--vote_threshold", type=int, default=0,
                   help="Min runs a multi_pair must appear in. 0 = auto ceil(N/2).")
    p.add_argument("--patch_into", default=None,
                   help="Existing submission to patch (only voted ids overwritten).")
    return p.parse_args()


def vote_entity(snapped_list: list[dict], entity_type: str, threshold: int) -> dict:
    """Aggregate one entity's snapped samples into a single voted target_attrs."""
    schema = TYPE_SCHEMAS.get(entity_type, {})
    result: dict = {}
    n = len(snapped_list)
    for json_key, field in schema.items():
        if field["kind"] == "single_pair":
            # majority vote on the full (name, sub) object (as sorted tuple)
            votes = Counter()
            rep: dict = {}
            for snp in snapped_list:
                val = snp.get(json_key)
                if isinstance(val, dict) and val:
                    key = tuple(sorted(val.items()))
                    votes[key] += 1
                    rep.setdefault(key, val)
            if votes:
                best = votes.most_common(1)[0][0]
                result[json_key] = rep[best]
        else:  # multi_pair: keep pairs appearing in >= threshold runs
            votes = Counter()
            rep = {}
            for snp in snapped_list:
                seen_here = set()
                for item in (snp.get(json_key) or []):
                    if isinstance(item, dict) and item:
                        key = tuple(sorted(item.items()))
                        if key not in seen_here:      # count once per run
                            votes[key] += 1
                            seen_here.add(key)
                            rep.setdefault(key, item)
            kept = [rep[k] for k, c in votes.items() if c >= threshold]
            result[json_key] = kept
    return result


def main() -> None:
    args = parse_args()
    index = read_jsonl(args.index_file)
    vocab = json.loads(Path(args.vocab_file).read_text(encoding="utf-8"))
    groups = {}
    if args.feature_groups_file and Path(args.feature_groups_file).exists():
        groups = json.loads(Path(args.feature_groups_file).read_text(encoding="utf-8"))

    runs = [read_jsonl(f) for f in args.predict_files]
    ok_entries = [e for e in index if e.get("image_ok")]
    for i, r in enumerate(runs):
        if len(r) != len(ok_entries):
            raise SystemExit(
                f"Run {args.predict_files[i]} has {len(r)} preds vs {len(ok_entries)} image_ok rows")

    n = len(runs)
    threshold = args.vote_threshold or ceil(n / 2)
    print(f"voting over {n} runs, multi_pair threshold={threshold}")

    voted_by_id: dict[str, dict] = {}
    for col, entry in enumerate(ok_entries):
        snapped_list = []
        for run in runs:
            raw = try_parse_json(run[col].get("predict", "")) or {}
            snapped_list.append(snap_to_vocab(raw, entry["type"], vocab, groups))
        voted_by_id[entry["id"]] = vote_entity(snapped_list, entry["type"], threshold)

    rows = [{"id": e["id"], "target_attrs": voted_by_id.get(e["id"], {})} for e in index]

    def is_empty(ta: dict) -> bool:
        return (not ta) or all(v in ({}, [], None, "") for v in ta.values())

    if args.patch_into:
        patched = {r["id"]: r["target_attrs"] for r in rows}
        base = read_jsonl(args.patch_into)
        n_patch = 0
        for r in base:
            if str(r["id"]) in patched:
                r["target_attrs"] = patched[str(r["id"])]
                n_patch += 1
        write_jsonl(args.output_file, base)
        print(f"patched {n_patch}/{len(patched)} voted ids into {args.output_file}")
    else:
        write_jsonl(args.output_file, rows)
        print(f"wrote {args.output_file} rows={len(rows)}")

    empties = [r["id"] for r in rows if is_empty(r["target_attrs"])]
    print(f"empty after vote: {len(empties)}")
    if empties:
        print("EMPTY_IDS=" + ",".join(empties))


if __name__ == "__main__":
    main()
