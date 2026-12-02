#!/usr/bin/env bash
# Rebuild the final test_b submit from cached v6/v7 intermediate JSONL files.
# This does not run model inference.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
TRAVEL=tianchi/travel
SHARED_SRC=tianchi/travel/src

SPLIT=${SPLIT:-test_b}
SAFE_SPLIT=${SPLIT//[^A-Za-z0-9_]/_}
TEST_FILE=${TEST_FILE:-$TRAVEL/${SPLIT}.jsonl}
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT

REBUILD_TASK1=${REBUILD_TASK1:-1}
SYNC_SUBMIT=${SYNC_SUBMIT:-1}

TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/variants/submit_task1_${SAFE_SPLIT}_v7.jsonl}
TASK2_SUBMIT_JSONL=${TASK2_SUBMIT_JSONL:-$OUT_DIR/submit_task2_${SAFE_SPLIT}_grid_opt.jsonl}
FULL_SUBMIT_JSONL=${FULL_SUBMIT_JSONL:-$OUT_DIR/submit_full_${SAFE_SPLIT}_v7_grid_opt.jsonl}
FULL_SUBMIT_CSV=${FULL_SUBMIT_CSV:-$OUT_DIR/submit_full_${SAFE_SPLIT}_v7_grid_opt.csv}

require_file() {
  local file=$1
  local label=$2
  if [ ! -f "$file" ]; then
    echo "ERROR: missing $label: $file"
    exit 1
  fi
}

echo ""
echo "=============================================================================="
echo "Rebuild final submit from cached outputs"
echo "=============================================================================="
echo "split=$SPLIT"
echo "rebuild_task1=$REBUILD_TASK1 sync_submit=$SYNC_SUBMIT"
echo "task1=$TASK1_SUBMIT_JSONL"
echo "task2=$TASK2_SUBMIT_JSONL"
echo "full =$FULL_SUBMIT_JSONL"

require_file "$TEST_FILE" "test file"
require_file "$TASK2_SUBMIT_JSONL" "Task2 grid-opt submission"

if [ "$REBUILD_TASK1" = "1" ]; then
  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_v7_task1.py"
fi
require_file "$TASK1_SUBMIT_JSONL" "Task1 v7 submission"

build_args=(
  --travel_dir "$TRAVEL"
  --split "$SPLIT"
  --test_file "$TEST_FILE"
  --task1_file "$TASK1_SUBMIT_JSONL"
  --task2_file "$TASK2_SUBMIT_JSONL"
  --output_file "$FULL_SUBMIT_JSONL"
)
if [ "$SYNC_SUBMIT" = "1" ]; then
  build_args+=(--copy_to_submit)
fi
PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_final_submit_from_cache.py" "${build_args[@]}"

PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/convert_submit_jsonl_to_csv.py" \
  --input_file "$FULL_SUBMIT_JSONL" \
  --output_file "$FULL_SUBMIT_CSV" \
  --test_file "$TEST_FILE"

check_args=(--repo-root . --travel-dir "$TRAVEL" --generated "$FULL_SUBMIT_JSONL")
PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/check_submission_package.py" "${check_args[@]}"

echo ""
echo "Done"
echo "Full JSONL: $FULL_SUBMIT_JSONL"
echo "Full CSV  : $FULL_SUBMIT_CSV"
