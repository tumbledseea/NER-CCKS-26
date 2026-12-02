#!/usr/bin/env bash
# One-click Task1 MvE beam pipeline.
#
# It trains missing adapters if needed, then runs:
#   Stage 1: 27B multi-view joint extractor (vLLM, schema-rotation x multi-sample)
#   Stage 2: candidate pair builder
#   Stage 3: 32B relation/description expert (vLLM, default greedy)
#   Stage 4: final vote + constraints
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
SUBMIT_TAG=${SUBMIT_TAG:-v6_mve_beam}
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT

TASK1_ADAPTER=${TASK1_ADAPTER:-$ROOT/qwen3.6-27b_lora_task1_mve_all_sft}
REL_ADAPTER=${REL_ADAPTER:-$ROOT/qwen3-32b_lora_task1_relation_desc_all_sft}

RUN_TRAIN_TASK1=${RUN_TRAIN_TASK1:-auto}
RUN_TRAIN_REL=${RUN_TRAIN_REL:-auto}
FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_INFER=${FORCE_INFER:-1}
RUN_EVAL=${RUN_EVAL:-auto}

TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK1_SUBMIT_CSV=${TASK1_SUBMIT_CSV:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}
TASK1_EVAL_LOG=$OUT_DIR/task1_${SUBMIT_TAG}_eval.txt

adapter_exists() {
  local adapter_dir=$1
  [ -f "$adapter_dir/adapter_model.safetensors" ] || [ -f "$adapter_dir/adapter_model.bin" ]
}

should_train() {
  local mode=$1
  local adapter=$2
  if [ "$mode" = "1" ]; then
    return 0
  fi
  if [ "$mode" = "0" ]; then
    return 1
  fi
  ! adapter_exists "$adapter"
}

main() {
  if [ ! -f "$TEST_FILE" ]; then
    echo "ERROR: missing input file: $TEST_FILE"
    exit 1
  fi
  mkdir -p "$OUT_DIR"

  echo ""
  echo "=============================================================================="
  echo "One-click v6 Task1 MvE beam"
  echo "=============================================================================="
  echo "==> split=$SPLIT test_file=$TEST_FILE"
  echo "==> submit_tag=$SUBMIT_TAG"
  echo "==> task1_adapter=$TASK1_ADAPTER"
  echo "==> relation_adapter=$REL_ADAPTER"

  if should_train "$RUN_TRAIN_TASK1" "$TASK1_ADAPTER"; then
    echo ""
    echo "==> Train 27B Task1 full-data MvE adapter..."
    ADAPTER_TAG=mve_all_sft FORCE="$FORCE_TRAIN" bash "$ROOT/run_train_task1_full_lora.sh"
  else
    echo "==> Skip 27B Task1 training."
  fi

  if should_train "$RUN_TRAIN_REL" "$REL_ADAPTER"; then
    echo ""
    echo "==> Train 32B relation/description expert..."
    FORCE="$FORCE_TRAIN" bash "$ROOT/run_train_task1_relation_desc_32b.sh"
  else
    echo "==> Skip 32B relation/description training."
  fi

  echo ""
  echo "==> Run Stage 1-4 Task1 MvE beam inference..."
  FORCE="$FORCE_INFER" \
  SPLIT="$SPLIT" \
  TEST_FILE="$TEST_FILE" \
  SUBMIT_TAG="$SUBMIT_TAG" \
  TASK1_ADAPTER="$TASK1_ADAPTER" \
  REL_ADAPTER="$REL_ADAPTER" \
  TASK1_SUBMIT_JSONL="$TASK1_SUBMIT_JSONL" \
  TASK1_SUBMIT_CSV="$TASK1_SUBMIT_CSV" \
  bash "$ROOT/run_task1_mve_beam.sh"

  if [ "$RUN_EVAL" = "1" ] || { [ "$RUN_EVAL" = "auto" ] && [ "$SPLIT" = "train" ]; }; then
    echo ""
    echo "=============================================================================="
    echo "Evaluate Task1"
    echo "=============================================================================="
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/eval_task1_f1.py" \
      --pred_file "$TASK1_SUBMIT_JSONL" \
      --gold_file "$TEST_FILE" | tee "$TASK1_EVAL_LOG"
  fi

  echo ""
  echo "=============================================================================="
  echo "Done"
  echo "=============================================================================="
  echo "Task1 JSONL: $TASK1_SUBMIT_JSONL"
  echo "Task1 CSV  : $TASK1_SUBMIT_CSV"
  if [ -f "$TASK1_EVAL_LOG" ]; then
    echo "Task1 eval : $TASK1_EVAL_LOG"
  fi
}

main "$@"
