from __future__ import annotations

"""Stage 3: convert Task2 predict output into the submission.

LlamaFactory predict produces generated_predictions.jsonl with one line per
INPUT sample (only image_ok rows were emitted). We zip those against the
image_ok entries of the index in order, parse target_attrs, snap to vocab, and
emit one submission row per test id (image-missing rows get empty target_attrs).
"""

import argparse
import json
import re
from pathlib import Path

from io_utils import read_jsonl, write_jsonl
from task2_postprocess import snap_to_vocab


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Task2 predict output to submission.")
    p.add_argument("--predict_file", required=True,
                   help="generated_predictions.jsonl from Task2 predict")
    p.add_argument("--index_file", default="tianchi/travel/data/task2_predict_index.jsonl")
    p.add_argument("--vocab_file", default="tianchi/travel/data/task2_label_vocab.json")
    p.add_argument("--feature_groups_file", default="tianchi/travel/data/task2_feature_groups.json")
    p.add_argument("--output_file", default="tianchi/travel/outputs/submit_task2_vlm.jsonl")
    p.add_argument("--patch_into", default=None,
                   help="Existing submission to patch: only ids present in this "
                        "predict run are overwritten; all other rows are kept as-is. "
                        "When set, output preserves the patched file's row order.")
    return p.parse_args()


def _salvage_target_attrs(text: str) -> dict | None:
    """Recover target_attrs from truncated/degenerate output.

    The model sometimes loops a list field (visual_features) until it hits the
    token cap, leaving the outer JSON unterminated. The leading fields and the
    early list items are still well-formed, so we extract every COMPLETE
    ``"key": {...}`` object and ``"key": [ {...}, {...} ]`` item individually
    (via raw_decode) and reassemble them, discarding the unfinished tail."""
    decoder = json.JSONDecoder()
    out: dict = {}
    # single-object fields: "..._type"/"..._style": { ... }
    for m in re.finditer(r'"([a-z_]+(?:_type|_style))"\s*:\s*(?=\{)', text):
        try:
            obj, _ = decoder.raw_decode(text[m.end():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj:
            out.setdefault(m.group(1), obj)
    # list fields: "..._features"/"..._style": [ {...}, {...}, ... ]
    for m in re.finditer(r'"([a-z_]+(?:_features|_style))"\s*:\s*\[', text):
        items, pos = [], m.end()
        while True:
            br = text.find("{", pos)
            if br == -1:
                break
            try:
                item, off = decoder.raw_decode(text[br:])
            except json.JSONDecodeError:
                break
            if isinstance(item, dict) and item:
                items.append(item)
            pos = br + off
            nxt = text[pos:pos + 8].lstrip()
            if not nxt.startswith(","):
                break
        if items:
            out[m.group(1)] = items
    return out or None


def try_parse_json(text: str) -> dict | None:
    text = text.replace("<|im_end|>", "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    decoder = json.JSONDecoder()
    fallback = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "target_attrs" in obj and isinstance(obj["target_attrs"], dict):
            return obj["target_attrs"]
        if fallback is None and any(k.endswith(("_type", "_features", "_style")) for k in obj):
            fallback = obj
    # Nothing parsed cleanly (usually a truncated/looping list) -> salvage the
    # complete leading fields from the raw text.
    salvaged = _salvage_target_attrs(text)
    if salvaged:
        return salvaged
    return fallback



def main() -> None:
    args = parse_args()
    index = read_jsonl(args.index_file)
    preds = [
        json.loads(line)
        for line in Path(args.predict_file).read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]
    vocab = json.loads(Path(args.vocab_file).read_text(encoding="utf-8"))
    groups = {}
    fg = Path(args.feature_groups_file)
    if fg.exists():
        groups = json.loads(fg.read_text(encoding="utf-8"))

    ok_entries = [e for e in index if e.get("image_ok")]
    if len(ok_entries) != len(preds):
        raise SystemExit(
            f"Mismatch: {len(ok_entries)} image_ok index rows vs {len(preds)} predictions"
        )

    # map id -> snapped target_attrs for predicted rows
    snapped_by_id: dict[str, dict] = {}
    n_empty = 0
    for entry, pred in zip(ok_entries, preds):
        raw = try_parse_json(pred.get("predict", "")) or {}
        if not raw:
            n_empty += 1
        snapped = snap_to_vocab(raw, entry["type"], vocab, groups)
        snapped_by_id[entry["id"]] = snapped

    # emit in full index order; image-missing rows get empty
    rows = []
    for entry in index:
        rows.append({
            "id": entry["id"],
            "target_attrs": snapped_by_id.get(entry["id"], {}),
        })

    if args.patch_into:
        # Only overwrite the ids produced by this (subset) predict run; keep
        # every other row of the existing submission untouched and in order.
        patched_by_id = {r["id"]: r["target_attrs"] for r in rows}
        base = read_jsonl(args.patch_into)
        n_patched = 0
        for r in base:
            rid = str(r["id"])
            if rid in patched_by_id:
                r["target_attrs"] = patched_by_id[rid]
                n_patched += 1
        write_jsonl(args.output_file, base)
        print(f"patched {n_patched}/{len(patched_by_id)} ids into {args.output_file} "
              f"(total rows={len(base)})")
        if n_empty:
            print(f"  WARNING: {n_empty} predictions parsed empty target_attrs")
        return

    write_jsonl(args.output_file, rows)
    print(f"wrote {args.output_file} rows={len(rows)}")
    if n_empty:
        print(f"  WARNING: {n_empty} predictions parsed empty target_attrs")


if __name__ == "__main__":
    main()
