from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from io_utils import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LLaMAFactory predict output on the test set into a Task1 submission JSONL."
    )
    parser.add_argument("--predict_file", required=True,
                        help="generated_predictions.jsonl from predict on the test set")
    parser.add_argument("--test_prompt_file", required=True,
                        help="task1_v3_test_predict.jsonl (gives id order, same length as predict)")
    parser.add_argument("--output_file", default="tianchi/travel/outputs/submit_task1_v3.jsonl")
    return parser.parse_args()


def try_parse_json(text: str) -> dict | None:
    text = text.replace("<|im_end|>", "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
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
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    start = -1
    return None


def clean_entities(entities) -> list[str]:
    out = []
    seen = set()
    for e in entities or []:
        s = str(e).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def clean_relations(relations) -> list[dict]:
    out = []
    seen = set()
    for r in relations or []:
        if not isinstance(r, dict):
            continue
        subj = str(r.get("subject", "")).strip()
        desc = str(r.get("description", "")).strip()
        obj = str(r.get("object", "")).strip()
        if not (subj and desc and obj) or subj == obj:
            continue
        key = (subj, desc, obj)
        if key in seen:
            continue
        seen.add(key)
        out.append({"subject": subj, "description": desc, "object": obj})
    return out


def main() -> None:
    args = parse_args()
    prompts = read_jsonl(args.test_prompt_file)
    predict_lines = [
        json.loads(line)
        for line in Path(args.predict_file).read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]

    if len(predict_lines) != len(prompts):
        raise SystemExit(
            f"Mismatch: predict has {len(predict_lines)} rows but test prompts has {len(prompts)}"
        )

    rows = []
    bad = 0
    for prompt_row, pred_line in zip(prompts, predict_lines):
        obj = try_parse_json(pred_line.get("predict", ""))
        if obj is None:
            bad += 1
            obj = {}
        rows.append(
            {
                "id": prompt_row["id"],
                "entities": clean_entities(obj.get("entities", [])),
                "relations": clean_relations(obj.get("relations", [])),
            }
        )

    write_jsonl(args.output_file, rows)
    print(f"Wrote {len(rows)} submission rows to {args.output_file}")
    if bad:
        print(f"WARNING: {bad} predictions failed to parse, emitted empty entities/relations")


if __name__ == "__main__":
    main()
