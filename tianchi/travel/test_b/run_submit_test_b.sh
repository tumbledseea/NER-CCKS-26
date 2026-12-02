#!/usr/bin/env bash
# v6 final submit pipeline: Task1 inference + Task2 inference + merge CSV.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src

SPLIT=${SPLIT:-test_b}
SAFE_SPLIT=${SPLIT//[^A-Za-z0-9_]/_}
TEST_FILE=${TEST_FILE:-tianchi/travel/${SPLIT}.jsonl}
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT

SUBMIT_TAG=${SUBMIT_TAG:-v6_all_sft}
RUN_TASK1=${RUN_TASK1:-1}
RUN_TASK2=${RUN_TASK2:-1}
RUN_MERGE=${RUN_MERGE:-1}

TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK1_SUBMIT_CSV=${TASK1_SUBMIT_CSV:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}
TASK2_SUBMIT_JSONL=${TASK2_SUBMIT_JSONL:-$OUT_DIR/submit_task2_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK2_SUBMIT_CSV=${TASK2_SUBMIT_CSV:-$OUT_DIR/submit_task2_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}
FULL_SUBMIT_JSONL=${FULL_SUBMIT_JSONL:-$OUT_DIR/submit_full_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
FULL_SUBMIT_CSV=${FULL_SUBMIT_CSV:-$OUT_DIR/submit_full_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}

require_file() {
  local file=$1
  local label=$2
  if [ ! -f "$file" ]; then
    echo "ERROR: missing $label: $file"
    exit 1
  fi
}

run_task1() {
  # Champion-aligned Task1: 27B multi-view extractor + 32B relation/desc expert
  # (vLLM, schema-rotation x multi-sample vote), no beam search.
  SPLIT="$SPLIT" \
  TEST_FILE="$TEST_FILE" \
  SUBMIT_TAG="$SUBMIT_TAG" \
  TASK1_SUBMIT_JSONL="$TASK1_SUBMIT_JSONL" \
  TASK1_SUBMIT_CSV="$TASK1_SUBMIT_CSV" \
  bash "$ROOT/run_task1_mve_beam.sh"
}

run_task2() {
  SPLIT="$SPLIT" \
  TEST_FILE="$TEST_FILE" \
  SUBMIT_TAG="$SUBMIT_TAG" \
  TASK2_SUBMIT_JSONL="$TASK2_SUBMIT_JSONL" \
  TASK2_SUBMIT_CSV="$TASK2_SUBMIT_CSV" \
  bash "$ROOT/run_infer_task2_full_lora.sh"
}

merge_full_submit() {
  mkdir -p "$OUT_DIR"
  require_file "$TASK1_SUBMIT_JSONL" "Task1 submission JSONL"
  require_file "$TASK2_SUBMIT_JSONL" "Task2 submission JSONL"

  echo ""
  echo "=============================================================================="
  echo "Merge v6 Task1 + Task2"
  echo "=============================================================================="
  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/merge_submissions.py" \
    --task1_file "$TASK1_SUBMIT_JSONL" \
    --task2_file "$TASK2_SUBMIT_JSONL" \
    --test_file "$TEST_FILE" \
    --output_file "$FULL_SUBMIT_JSONL"

  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/convert_submit_jsonl_to_csv.py" \
    --input_file "$FULL_SUBMIT_JSONL" \
    --output_file "$FULL_SUBMIT_CSV" \
    --test_file "$TEST_FILE"
}

main() {
  require_file "$TEST_FILE" "test file"
  mkdir -p "$OUT_DIR"

  echo ""
  echo "=============================================================================="
  echo "v6 final submit pipeline"
  echo "=============================================================================="
  echo "==> split=$SPLIT"
  echo "==> submit tag=$SUBMIT_TAG"
  echo "==> run_task1=$RUN_TASK1 run_task2=$RUN_TASK2 run_merge=$RUN_MERGE"

  if [ "$RUN_TASK1" = "1" ]; then
    run_task1
  fi
  if [ "$RUN_TASK2" = "1" ]; then
    run_task2
  fi
  if [ "$RUN_MERGE" = "1" ]; then
    merge_full_submit
  fi

  echo ""
  echo "=============================================================================="
  echo "Done"
  echo "=============================================================================="
  echo "Task1 JSONL: $TASK1_SUBMIT_JSONL"
  echo "Task1 CSV  : $TASK1_SUBMIT_CSV"
  echo "Task2 JSONL: $TASK2_SUBMIT_JSONL"
  echo "Task2 CSV  : $TASK2_SUBMIT_CSV"
  if [ "$RUN_MERGE" = "1" ]; then
    echo "Full JSONL : $FULL_SUBMIT_JSONL"
    echo "Full CSV   : $FULL_SUBMIT_CSV"
  fi
}

main "$@"
