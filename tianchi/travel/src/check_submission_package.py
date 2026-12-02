from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the Travel submission package layout and submit.jsonl.")
    parser.add_argument("--repo-root", default=".", help="Repository root that contains pyproject.toml and src/.")
    parser.add_argument("--travel-dir", default="tianchi/travel", help="Travel solution directory.")
    parser.add_argument(
        "--generated",
        default=None,
        help="Optional regenerated JSONL to compare against travel-dir/submit.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    travel_dir = Path(args.travel_dir)

    require_files(
        [
            repo_root / "README.md",
            repo_root / "pyproject.toml",
            repo_root / "src/llamafactory/cli.py",
            repo_root / "scripts/vllm_infer.py",
            travel_dir / "README.md",
            travel_dir / "submit.jsonl",
            travel_dir / "train.jsonl",
            travel_dir / "test_b.jsonl",
            travel_dir / "requirements_train.txt",
            travel_dir / "requirements_infer.txt",
            travel_dir / "test_b/run_train_all_full_lora.sh",
            travel_dir / "test_b/run_submit_test_b.sh",
            travel_dir / "test_b/run_rebuild_submit_from_cache.sh",
            travel_dir / "test_b/configs/qwen3.6-27b_task1_full_sft_template.yaml",
            travel_dir / "test_b/configs/qwen3-32b_relation_desc_sft_template.yaml",
            travel_dir / "test_b/configs/qwen3.6-27b_task2_base_full_sft_template.yaml",
            travel_dir / "test_b/configs/qwen3.6-27b_task2_type_sft_template.yaml",
            travel_dir / "test_b/configs/qwen3.6-27b_task2_type_predict_template.yaml",
            travel_dir / "test_b/src/build_final_submit_from_cache.py",
            travel_dir / "test_b/src/build_v7_task1.py",
            travel_dir / "test_b/outputs/test_b/variants/submit_task1_test_b_v7.jsonl",
            travel_dir / "test_b/outputs/test_b/submit_task2_test_b_grid_opt.jsonl",
            travel_dir / "test_b/outputs/test_b/submit_full_test_b_v7_grid_opt.jsonl",
            travel_dir / "data/task2_label_vocab.json",
            travel_dir / "data/task2_feature_groups.json",
        ]
    )

    train_rows = read_jsonl(travel_dir / "train.jsonl")
    test_rows = read_jsonl(travel_dir / "test_b.jsonl")
    submit_rows = read_jsonl(travel_dir / "submit.jsonl")

    check_unique_ids("train.jsonl", train_rows)
    check_unique_ids("test_b.jsonl", test_rows)
    check_unique_ids("submit.jsonl", submit_rows)
    check_submit_alignment(test_rows, submit_rows)
    check_submit_schema(submit_rows)
    check_cached_intermediates(travel_dir)

    if args.generated:
        generated_rows = read_jsonl(Path(args.generated))
        check_generated_match(submit_rows, generated_rows, Path(args.generated))

    media_cache = travel_dir / "data/media_cache"
    if media_cache.exists():
        image_count = sum(1 for path in media_cache.iterdir() if path.is_file())
        print(f"OK media cache present: {media_cache} files={image_count}")
    else:
        print(f"WARN media cache not present: {media_cache}; run Task2 with DOWNLOAD_MEDIA=1 on first reproduce.")

    print("OK package check passed")
    print(f"  train rows : {len(train_rows)}")
    print(f"  test rows  : {len(test_rows)}")
    print(f"  submit rows: {len(submit_rows)}")


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        fail("missing required files:\n" + "\n".join(f"  - {path}" for path in missing))


def check_cached_intermediates(travel_dir: Path) -> None:
    base = travel_dir / "test_b/outputs/test_b"
    checks = [
        (
            base / "task1_mve_stage1/v6_mve_beam",
            "*_sample_*.jsonl",
            28,
            "Task1 v6/v7 stage1 samples",
        ),
        (
            base / "task1_relation_desc/v6_mve_beam",
            "relation_desc_predictions_sample_*.jsonl",
            5,
            "Task1 relation expert samples",
        ),
        (
            base / "task2_merged_samples/v6_task2_type_lora_grid_opt",
            "task2_test_b_type_lora_sample_*.jsonl",
            10,
            "Task2 legacy per-type merged samples",
        ),
        (
            base / "task2_type_samples/v6_task2_type_lora_grid_opt",
            "*_sample_*.jsonl",
            30,
            "Task2 legacy per-type raw samples",
        ),
    ]
    for directory, pattern, expected, label in checks:
        if not directory.is_dir():
            fail(f"missing cached intermediate directory: {directory}")
        count = sum(1 for _ in directory.glob(pattern))
        if count != expected:
            fail(f"{label}: expected {expected} files matching {pattern}, got {count} in {directory}")
        print(f"OK {label}: {count} files")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"{path}:{line_no}: invalid JSON: {exc}")
            if not isinstance(row, dict):
                fail(f"{path}:{line_no}: expected object, got {type(row).__name__}")
            rows.append(row)
    if not rows:
        fail(f"{path}: empty JSONL")
    return rows


def check_unique_ids(label: str, rows: list[dict[str, Any]]) -> None:
    ids = [str(row.get("id", "")) for row in rows]
    if any(not value for value in ids):
        fail(f"{label}: found empty/missing id")
    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        dupes: list[str] = []
        for value in ids:
            if value in seen and value not in dupes:
                dupes.append(value)
            seen.add(value)
        fail(f"{label}: duplicate ids: {dupes[:20]}")


def check_submit_alignment(test_rows: list[dict[str, Any]], submit_rows: list[dict[str, Any]]) -> None:
    test_ids = [str(row["id"]) for row in test_rows]
    submit_ids = [str(row["id"]) for row in submit_rows]
    if test_ids != submit_ids:
        missing = sorted(set(test_ids) - set(submit_ids))[:20]
        extra = sorted(set(submit_ids) - set(test_ids))[:20]
        fail(f"submit.jsonl ids do not match test_b.jsonl order. missing={missing} extra={extra}")


def check_submit_schema(rows: list[dict[str, Any]]) -> None:
    task1 = 0
    task2 = 0
    empty_relations = 0
    for index, row in enumerate(rows, start=1):
        if "entities" in row or "relations" in row:
            task1 += 1
            if not isinstance(row.get("entities"), list):
                fail(f"submit.jsonl:{index}: Task1 entities must be a list")
            if not isinstance(row.get("relations"), list):
                fail(f"submit.jsonl:{index}: Task1 relations must be a list")
            if not row["relations"]:
                empty_relations += 1
            for rel in row["relations"]:
                if not isinstance(rel, dict):
                    fail(f"submit.jsonl:{index}: relation must be an object")
                for key in ("subject", "description", "object"):
                    if not isinstance(rel.get(key), str):
                        fail(f"submit.jsonl:{index}: relation.{key} must be a string")
        elif "target_attrs" in row:
            task2 += 1
            if not isinstance(row["target_attrs"], dict):
                fail(f"submit.jsonl:{index}: Task2 target_attrs must be an object")
        else:
            fail(f"submit.jsonl:{index}: row is neither Task1 nor Task2 format")

    if task1 != 200 or task2 != 202:
        fail(f"unexpected task counts: task1={task1}, task2={task2}; expected task1=200, task2=202")
    if empty_relations:
        print(f"WARN Task1 rows with empty relations: {empty_relations}")
    print(f"OK submit schema: task1={task1}, task2={task2}")


def check_generated_match(submit_rows: list[dict[str, Any]], generated_rows: list[dict[str, Any]], generated_path: Path) -> None:
    if submit_rows != generated_rows:
        fail(f"generated output does not match submit.jsonl: {generated_path}")
    print(f"OK generated output matches submit.jsonl: {generated_path}")


def fail(message: str) -> None:
    print(f"ERROR {message}", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
