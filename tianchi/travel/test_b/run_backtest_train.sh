#!/usr/bin/env bash
# Backtest current v6 on the original train.jsonl.
#
# This script does not build a submit CSV. It runs the same inference prompts
# intended for test_b, but uses train.jsonl as input, then prints Task1/Task2 F1.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src

SPLIT=${SPLIT:-train}
SAFE_SPLIT=${SPLIT//[^A-Za-z0-9_]/_}
TEST_FILE=${TEST_FILE:-tianchi/travel/train.jsonl}
SUBMIT_TAG=${SUBMIT_TAG:-v6_train_f1}
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT

RUN_TASK1=${RUN_TASK1:-1}
RUN_TASK2=${RUN_TASK2:-1}
FORCE=${FORCE:-1}

TASK1_ADAPTER=${TASK1_ADAPTER:-$ROOT/qwen3.6-27b_lora_task1_mve_all_sft}
REL_ADAPTER=${REL_ADAPTER:-$ROOT/qwen3-32b_lora_task1_relation_desc_all_sft}
ADAPTER_TAG=${ADAPTER_TAG:-all_sft}

TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/pred_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK2_SUBMIT_JSONL=${TASK2_SUBMIT_JSONL:-$OUT_DIR/pred_task2_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK1_EVAL_LOG=${TASK1_EVAL_LOG:-$OUT_DIR/task1_${SUBMIT_TAG}_eval.txt}
TASK2_EVAL_LOG=${TASK2_EVAL_LOG:-$OUT_DIR/task2_${SUBMIT_TAG}_eval.txt}

require_file() {
  local file=$1
  local label=$2
  if [ ! -f "$file" ]; then
    echo "ERROR: missing $label: $file"
    exit 1
  fi
}

run_task1_backtest() {
  echo ""
  echo "=============================================================================="
  echo "Task1 train inference: v6 MvE (vLLM, no beam)"
  echo "=============================================================================="
  SPLIT="$SPLIT" \
  TEST_FILE="$TEST_FILE" \
  SUBMIT_TAG="$SUBMIT_TAG" \
  FORCE="$FORCE" \
  WRITE_CSV=0 \
  TASK1_ADAPTER="$TASK1_ADAPTER" \
  REL_ADAPTER="$REL_ADAPTER" \
  TASK1_SUBMIT_JSONL="$TASK1_SUBMIT_JSONL" \
  bash "$ROOT/run_task1_mve_beam.sh"

  echo ""
  echo "=============================================================================="
  echo "Evaluate Task1 F1 on train.jsonl"
  echo "=============================================================================="
  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/eval_task1_f1.py" \
    --pred_file "$TASK1_SUBMIT_JSONL" \
    --gold_file "$TEST_FILE" | tee "$TASK1_EVAL_LOG"
}

run_task2_backtest() {
  echo ""
  echo "=============================================================================="
  echo "Task2 train inference: v6 type-LoRA vote"
  echo "=============================================================================="
  SPLIT="$SPLIT" \
  TEST_FILE="$TEST_FILE" \
  SUBMIT_TAG="$SUBMIT_TAG" \
  FORCE="$FORCE" \
  WRITE_CSV=0 \
  DOWNLOAD_MEDIA="${DOWNLOAD_MEDIA:-0}" \
  ADAPTER_TAG="$ADAPTER_TAG" \
  TASK2_SUBMIT_JSONL="$TASK2_SUBMIT_JSONL" \
  bash "$ROOT/run_infer_task2_full_lora.sh"

  echo ""
  echo "=============================================================================="
  echo "Evaluate Task2 F1 on train.jsonl"
  echo "=============================================================================="
  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/eval_task2_f1.py" \
    --pred_file "$TASK2_SUBMIT_JSONL" \
    --gold_file "$TEST_FILE" | tee "$TASK2_EVAL_LOG"
}

main() {
  require_file "$TEST_FILE" "train gold file"
  mkdir -p "$OUT_DIR"

  echo ""
  echo "=============================================================================="
  echo "v6 train.jsonl F1 backtest"
  echo "=============================================================================="
  echo "==> train file : $TEST_FILE"
  echo "==> split      : $SPLIT"
  echo "==> tag        : $SUBMIT_TAG"
  echo "==> run_task1  : $RUN_TASK1"
  echo "==> run_task2  : $RUN_TASK2"
  echo "==> force infer: $FORCE"
  echo "==> output dir : $OUT_DIR"
  echo "==> decode     : task1=vLLM stage1_samples=${STAGE1_SAMPLES:-3} task2_beams=${TASK2_NUM_BEAMS:-unset}"
  echo "==> no submit CSV will be generated"

  if [ "$RUN_TASK1" = "1" ]; then
    run_task1_backtest
  fi
  if [ "$RUN_TASK2" = "1" ]; then
    run_task2_backtest
  fi

  echo ""
  echo "=============================================================================="
  echo "Done"
  echo "=============================================================================="
  if [ "$RUN_TASK1" = "1" ]; then
    echo "Task1 pred : $TASK1_SUBMIT_JSONL"
    echo "Task1 eval : $TASK1_EVAL_LOG"
  fi
  if [ "$RUN_TASK2" = "1" ]; then
    echo "Task2 pred : $TASK2_SUBMIT_JSONL"
    echo "Task2 eval : $TASK2_EVAL_LOG"
  fi
}

main "$@"
