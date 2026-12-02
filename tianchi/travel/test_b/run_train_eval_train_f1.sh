#!/usr/bin/env bash
# One command for current v6:
#   1) train full-data Task1 MvE LoRA and 32B relation-desc LoRA
#   2) train full-data Task2 base/type LoRAs
#   3) infer on the original train.jsonl and print Task1/Task2 F1
#
# No test_b submit file is generated here.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DOWNLOAD_MEDIA=${DOWNLOAD_MEDIA:-0}

FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_INFER=${FORCE_INFER:-1}
TRAIN_TASK1_MVE=${TRAIN_TASK1_MVE:-1}
TRAIN_TASK1_REL=${TRAIN_TASK1_REL:-1}
TRAIN_TASK2=${TRAIN_TASK2:-1}
RUN_TASK1=${RUN_TASK1:-1}
RUN_TASK2=${RUN_TASK2:-1}
FAST_EVAL=${FAST_EVAL:-0}
BEAM_EVAL=${BEAM_EVAL:-1}
if [ "$FAST_EVAL" = "1" ]; then
  SUBMIT_TAG=${SUBMIT_TAG:-v6_train_f1_fast}
elif [ "$BEAM_EVAL" = "1" ]; then
  SUBMIT_TAG=${SUBMIT_TAG:-v6_train_f1_beam}
else
  SUBMIT_TAG=${SUBMIT_TAG:-v6_train_f1}
fi

if [ "$FAST_EVAL" = "1" ]; then
  export TASK1_MVE_VIEWS=${TASK1_MVE_VIEWS:-"standard triples"}
  export STAGE1_SAMPLES=${STAGE1_SAMPLES:-1}
  export MAX_PAIRS_PER_DOC=${MAX_PAIRS_PER_DOC:-30}
  export MAX_SAME_SENTENCE_PAIRS=${MAX_SAME_SENTENCE_PAIRS:-20}
  export REL_CUTOFF_LEN=${REL_CUTOFF_LEN:-2048}
  export N_TASK2_SAMPLES=${N_TASK2_SAMPLES:-3}
elif [ "$BEAM_EVAL" = "1" ]; then
  # Task1 is vLLM (no beam): deterministic single-sample greedy for the train check.
  export STAGE1_SAMPLES=${STAGE1_SAMPLES:-1}
  export STAGE1_TEMPERATURE=${STAGE1_TEMPERATURE:-0.0}
  export TASK2_NUM_BEAMS=${TASK2_NUM_BEAMS:-5}
  export DO_SAMPLE=${DO_SAMPLE:-false}
  export TASK2_TEMPERATURE=${TASK2_TEMPERATURE:-0.0}
  export TASK2_TOP_P=${TASK2_TOP_P:-1.0}
  export N_TASK2_SAMPLES=${N_TASK2_SAMPLES:-1}
  export VOTE_CONFIG=${VOTE_CONFIG:-none}
  export VOTE_THRESHOLD=${VOTE_THRESHOLD:-1}
fi

echo ""
echo "=============================================================================="
echo "v6 train + train.jsonl F1"
echo "=============================================================================="
echo "==> single GPU CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "==> train task1_mve=$TRAIN_TASK1_MVE task1_relation_desc=$TRAIN_TASK1_REL task2=$TRAIN_TASK2"
echo "==> force_train=$FORCE_TRAIN (0 skips existing LoRA adapters)"
echo "==> eval  task1=$RUN_TASK1 task2=$RUN_TASK2"
echo "==> fast_eval=$FAST_EVAL"
echo "==> beam_eval=$BEAM_EVAL"
echo "==> submit_tag=$SUBMIT_TAG"
if [ "$FAST_EVAL" = "1" ]; then
  echo "==> fast knobs: views=$TASK1_MVE_VIEWS stage1_samples=$STAGE1_SAMPLES max_pairs=$MAX_PAIRS_PER_DOC task2_samples=$N_TASK2_SAMPLES"
elif [ "$BEAM_EVAL" = "1" ]; then
  echo "==> beam knobs: task1_views=${TASK1_MVE_VIEWS:-standard triples subject_groups object_groups} task1_stage1_samples=$STAGE1_SAMPLES task2_samples=$N_TASK2_SAMPLES task2_num_beams=$TASK2_NUM_BEAMS"
fi
echo "==> no submit CSV will be generated"

FORCE="$FORCE_TRAIN" \
TRAIN_TASK1_MVE="$TRAIN_TASK1_MVE" \
TRAIN_TASK1_REL="$TRAIN_TASK1_REL" \
TRAIN_TASK2="$TRAIN_TASK2" \
RUN_BACKTEST=0 \
bash "$ROOT/run_train_all_full_lora.sh"

echo ""
echo "==> Training step finished. Starting train.jsonl inference + F1..."
FORCE="$FORCE_INFER" \
RUN_TASK1="$RUN_TASK1" \
RUN_TASK2="$RUN_TASK2" \
SPLIT=train \
TEST_FILE=tianchi/travel/train.jsonl \
SUBMIT_TAG="$SUBMIT_TAG" \
WRITE_CSV=0 \
bash "$ROOT/run_backtest_train.sh"
