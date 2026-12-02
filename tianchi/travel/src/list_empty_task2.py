from __future__ import annotations

"""List Task2 ids whose target_attrs are empty in a submission file.

Used by the retry pipeline to rebuild a predict subset for only the rows that
came out empty (failed image / unparseable model output)."""

import argparse
import sys

from io_utils import read_jsonl


def is_empty_attrs(ta: object) -> bool:
    if not isinstance(ta, dict) or not ta:
        return True
    return all(
        v in ({}, [], None, "") for v in ta.values()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="List ids with empty target_attrs.")
    p.add_argument("--submission", required=True,
                   help="Task2 submission jsonl (id + target_attrs).")
    p.add_argument("--output_file", default=None,
                   help="Write ids here (one per line). Default: stdout.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ids = [str(r["id"]) for r in read_jsonl(args.submission) if is_empty_attrs(r.get("target_attrs"))]
    text = "\n".join(ids)
    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            f.write(text + ("\n" if ids else ""))
        print(f"{len(ids)} empty ids -> {args.output_file}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
