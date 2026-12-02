from __future__ import annotations

"""Final Stage-4 vote/constraints for Task1 MvE + relation expert."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_SHARED_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from io_utils import read_jsonl, write_jsonl
from task1_v3_utils import normalize_text
from task1_relation_desc_common import is_bad_description, parse_relation_desc_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final Task1 submission from Stage1 + 32B relation expert.")
    parser.add_argument("--stage1_file", required=True)
    parser.add_argument("--candidate_index", required=True)
    parser.add_argument("--candidate_predict_files", nargs="+", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--relation_vote_threshold", type=int, default=1)
    parser.add_argument("--include_stage1_relations", action="store_true",
                        help="Also include Stage1 exact relations that pass endpoint constraints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage1_rows = {str(row["id"]): row for row in read_jsonl(args.stage1_file)}
    index_rows = read_jsonl(args.candidate_index)
    predict_runs = [read_jsonl(path) for path in args.candidate_predict_files]
    for path, run in zip(args.candidate_predict_files, predict_runs, strict=True):
        if len(run) != len(index_rows):
            raise SystemExit(f"{path}: predictions={len(run)} candidate_index={len(index_rows)}")

    rel_votes: dict[str, dict[tuple[str, str], Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for idx, cand in enumerate(index_rows):
        source_id = str(cand["source_id"])
        subject = str(cand["subject"]).strip()
        obj = str(cand["object"]).strip()
        pair = (normalize_text(subject), normalize_text(obj))
        if not all(pair) or pair[0] == pair[1]:
            continue
        for run in predict_runs:
            parsed = parse_relation_desc_output(run[idx].get("predict", ""))
            if not parsed.get("has_relation"):
                continue
            desc = str(parsed.get("description", "")).strip()
            if is_bad_description(desc):
                continue
            rel_votes[source_id][pair][desc] += 1

    output_rows: list[dict[str, Any]] = []
    stats = Counter()
    for rid, row in stage1_rows.items():
        entities = [str(entity).strip() for entity in row.get("entities", []) if str(entity).strip()]
        entity_by_norm = {normalize_text(entity): entity for entity in entities}
        relations: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()

        for pair, desc_counter in rel_votes.get(rid, {}).items():
            if pair[0] not in entity_by_norm or pair[1] not in entity_by_norm:
                stats["drop_endpoint_not_in_entities"] += 1
                continue
            best_desc, count = sorted(desc_counter.items(), key=lambda item: (-item[1], len(item[0]), item[0]))[0]
            if count < args.relation_vote_threshold:
                stats["drop_below_threshold"] += 1
                continue
            rel = {
                "subject": entity_by_norm[pair[0]],
                "description": best_desc,
                "object": entity_by_norm[pair[1]],
            }
            key = (normalize_text(rel["subject"]), normalize_text(rel["description"]), normalize_text(rel["object"]))
            if key not in seen:
                seen.add(key)
                relations.append(rel)

        if args.include_stage1_relations:
            for rel in row.get("relations", []) or []:
                if not isinstance(rel, dict):
                    continue
                subject = normalize_text(rel.get("subject", ""))
                obj = normalize_text(rel.get("object", ""))
                desc = str(rel.get("description", "")).strip()
                if subject not in entity_by_norm or obj not in entity_by_norm or is_bad_description(desc):
                    continue
                out = {"subject": entity_by_norm[subject], "description": desc, "object": entity_by_norm[obj]}
                key = (normalize_text(out["subject"]), normalize_text(out["description"]), normalize_text(out["object"]))
                if key not in seen:
                    seen.add(key)
                    relations.append(out)

        output_rows.append({"id": rid, "entities": entities, "relations": relations})
        stats["rows"] += 1
        stats["relations"] += len(relations)

    write_jsonl(args.output_file, output_rows)
    print(f"wrote final Task1 rows={len(output_rows)} to {args.output_file}")
    print("stats=" + " ".join(f"{key}:{value}" for key, value in sorted(stats.items())))


if __name__ == "__main__":
    main()
