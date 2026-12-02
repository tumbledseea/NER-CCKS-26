from __future__ import annotations

"""Merge Stage-1 Task1 MvE extractor outputs into rough entities/relations."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from typing import Any

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from predict_to_submission import try_parse_json
from task1_v3_utils import normalize_text
from task1_mve_common import parse_view_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Task1 MvE view predictions.")
    parser.add_argument("--prompt_file", required=True, help="Prompt file used for ID order.")
    parser.add_argument("--view_files", nargs="+", required=True,
                        help="Items formatted as view=/path/generated_predictions.jsonl")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--entity_threshold", type=int, default=0,
                        help="0 = ceil(num_views/2). Use 1 for maximum recall.")
    parser.add_argument("--rel_threshold", type=int, default=1,
                        help="Exact relation threshold. Stage 1 is recall-oriented, default 1.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = read_jsonl(args.prompt_file)
    view_runs = load_view_runs(args.view_files, len(prompts))
    n_views = len(view_runs)
    entity_threshold = args.entity_threshold or ceil(n_views / 2)

    rows = []
    for index, prompt in enumerate(prompts):
        rid = str(prompt["id"])
        ent_votes: Counter[str] = Counter()
        ent_rep: dict[str, str] = {}
        rel_votes: Counter[tuple[str, str, str]] = Counter()
        rel_rep: dict[tuple[str, str, str], dict[str, str]] = {}
        pair_desc_votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

        for view, run in view_runs:
            obj = try_parse_json(run[index].get("predict", "")) or {}
            parsed = parse_view_payload(view, obj)
            for entity in parsed["entities"]:
                key = normalize_text(entity)
                if not key:
                    continue
                ent_votes[key] += 1
                ent_rep.setdefault(key, entity)
            for rel in parsed["relations"]:
                key = (
                    normalize_text(rel["subject"]),
                    normalize_text(rel["description"]),
                    normalize_text(rel["object"]),
                )
                if not all(key):
                    continue
                rel_votes[key] += 1
                rel_rep.setdefault(key, rel)
                pair_desc_votes[(key[0], key[2])][rel["description"]] += 1

        entities = [
            ent_rep[key]
            for key, count in ent_votes.items()
            if count >= entity_threshold
        ]
        entity_norms = {normalize_text(entity) for entity in entities}
        relations = [
            rel_rep[key]
            for key, count in rel_votes.items()
            if count >= args.rel_threshold
            and key[0] in entity_norms
            and key[2] in entity_norms
        ]

        rows.append({
            "id": rid,
            "entities": entities,
            "relations": dedupe_relations(relations),
            "entity_vote_threshold": entity_threshold,
            "num_views": n_views,
        })

    write_jsonl(args.output_file, rows)
    print(f"wrote Stage1 rough Task1 rows={len(rows)} to {args.output_file}")
    print(f"views={','.join(view for view, _ in view_runs)} entity_threshold={entity_threshold} rel_threshold={args.rel_threshold}")


def load_view_runs(view_files: list[str], expected_len: int) -> list[tuple[str, list[dict[str, Any]]]]:
    runs: list[tuple[str, list[dict[str, Any]]]] = []
    for item in view_files:
        if "=" not in item:
            raise SystemExit(f"invalid --view_files item (expected view=path): {item}")
        view, path = item.split("=", 1)
        run = read_jsonl(path)
        if len(run) != expected_len:
            raise SystemExit(f"{path}: predictions={len(run)} prompts={expected_len}")
        runs.append((view, run))
    return runs


def dedupe_relations(relations: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for rel in relations:
        key = (rel["subject"], rel["description"], rel["object"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rel)
    return out


if __name__ == "__main__":
    main()
