#!/usr/bin/env bash
# Evaluate an already-trained v6 Task1 LoRA on train.jsonl with aligned vLLM greedy inference.
#
# This is intentionally a narrow sanity-check path:
#   - no training
#   - no MvE / beam / 32B relation-desc expert
#   - one standard joint prompt, matching the v6 standard joint SFT prompt
#   - vLLM greedy decoding: temperature=0, top_p=1, top_k disabled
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
SUBMIT_TAG=${SUBMIT_TAG:-v6_task1_train_greedy_vllm}

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
VLLM_ENV=${VLLM_ENV:-}
TASK1_VLLM_CONFIG=${TASK1_VLLM_CONFIG:-'{"enforce_eager":true,"compilation_config":{"mode":0}}'}
TASK1_ADAPTER=${TASK1_ADAPTER:-$ROOT/qwen3.6-27b_lora_task1_mve_all_sft}

DATA_DIR=$ROOT/data/$SAFE_SPLIT/task1_greedy_vllm/$SUBMIT_TAG
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT
PRED_DIR=$OUT_DIR/task1_greedy_vllm/$SUBMIT_TAG

DATASET_NAME=travel_task1_v6_${SAFE_SPLIT}_${SUBMIT_TAG}_predict
PROMPT_FILE=$DATA_DIR/task1_${SAFE_SPLIT}_predict.jsonl
PRED_FILE=$PRED_DIR/generated_predictions.jsonl
TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/pred_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK1_EVAL_LOG=${TASK1_EVAL_LOG:-$OUT_DIR/task1_${SUBMIT_TAG}_eval.txt}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}

FORCE=${FORCE:-0}
TASK1_TEMPERATURE=${TASK1_TEMPERATURE:-0.0}
TASK1_TOP_P=${TASK1_TOP_P:-1.0}
TASK1_TOP_K=${TASK1_TOP_K:-0}
TASK1_REPETITION_PENALTY=${TASK1_REPETITION_PENALTY:-1.0}
TASK1_CUTOFF_LEN=${TASK1_CUTOFF_LEN:-2048}
TASK1_MAX_NEW_TOKENS=${TASK1_MAX_NEW_TOKENS:-4096}
TASK1_GPU_MEMORY_UTILIZATION=${TASK1_GPU_MEMORY_UTILIZATION:-0.9}
TASK1_BATCH_SIZE=${TASK1_BATCH_SIZE:-1024}

adapter_exists() {
  local adapter_dir=$1
  [ -f "$adapter_dir/adapter_model.safetensors" ] || [ -f "$adapter_dir/adapter_model.bin" ]
}

activate_env() {
  local env_file=$1
  if [ -n "$env_file" ] && [ -f "$env_file" ]; then
    echo "==> Activating env: $env_file"
    # shellcheck source=/dev/null
    source "$env_file"
  else
    echo "==> Env not found, using current shell: $env_file"
  fi
}

prepare_vllm_runtime() {
  local cache_root=${TASK1_CACHE_ROOT:-$OUT_DIR/.cache/task1_greedy_vllm}
  export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
  export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}
  export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$cache_root/xdg}
  export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$cache_root/vllm}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$cache_root/torchinductor}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$cache_root/triton}
  mkdir -p "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
  echo "==> vLLM config: $TASK1_VLLM_CONFIG"
  echo "==> cache root : $cache_root"
}

require_file() {
  local file=$1
  local label=$2
  if [ ! -f "$file" ]; then
    echo "ERROR: missing $label: $file"
    exit 1
  fi
}

main() {
  require_file "$TEST_FILE" "train file"
  if ! adapter_exists "$TASK1_ADAPTER"; then
    echo "ERROR: missing Task1 adapter: $TASK1_ADAPTER"
    echo "       This script only evaluates an already-trained LoRA."
    exit 1
  fi

  mkdir -p "$DATA_DIR" "$PRED_DIR" "$OUT_DIR"
  activate_env "$VLLM_ENV"
  prepare_vllm_runtime

  echo ""
  echo "=============================================================================="
  echo "Task1 train greedy vLLM eval"
  echo "=============================================================================="
  echo "==> test_file : $TEST_FILE"
  echo "==> adapter   : $TASK1_ADAPTER"
  echo "==> prompt    : standard joint v6 prompt"
  echo "==> decoding  : temperature=$TASK1_TEMPERATURE top_p=$TASK1_TOP_P top_k=$TASK1_TOP_K repetition_penalty=$TASK1_REPETITION_PENALTY"
  echo "==> output tag: $SUBMIT_TAG"

  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_task1_v6_test_predict.py" \
    --test_file "$TEST_FILE" \
    --output_file "$PROMPT_FILE" \
    --dataset_name "$DATASET_NAME" \
    --dataset_info_file "$DATA_DIR/dataset_info.json" \
    --view standard

  if [ -f "$PRED_FILE" ] && [ "$FORCE" != "1" ]; then
    echo "==> vLLM prediction cached: $PRED_FILE"
  else
    echo "==> Running vLLM greedy inference..."
    python scripts/vllm_infer.py \
      --model_name_or_path "$MODEL" \
      --adapter_name_or_path "$TASK1_ADAPTER" \
      --dataset "$DATASET_NAME" \
      --dataset_dir "$DATA_DIR" \
      --template qwen3_5_nothink \
      --vllm_config "$TASK1_VLLM_CONFIG" \
      --cutoff_len "$TASK1_CUTOFF_LEN" \
      --max_new_tokens "$TASK1_MAX_NEW_TOKENS" \
      --temperature "$TASK1_TEMPERATURE" \
      --top_p "$TASK1_TOP_P" \
      --top_k "$TASK1_TOP_K" \
      --repetition_penalty "$TASK1_REPETITION_PENALTY" \
      --gpu_memory_utilization "$TASK1_GPU_MEMORY_UTILIZATION" \
      --batch_size "$TASK1_BATCH_SIZE" \
      --seed 42 \
      --save_name "$PRED_FILE"
  fi

  echo "==> Convert generated predictions to Task1 JSONL..."
  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/predict_to_submission.py" \
    --predict_file "$PRED_FILE" \
    --test_prompt_file "$PROMPT_FILE" \
    --output_file "$TASK1_SUBMIT_JSONL"

  echo ""
  echo "=============================================================================="
  echo "Evaluate Task1 F1 on train.jsonl"
  echo "=============================================================================="
  PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/eval_task1_f1.py" \
    --pred_file "$TASK1_SUBMIT_JSONL" \
    --gold_file "$TEST_FILE" | tee "$TASK1_EVAL_LOG"

  echo ""
  echo "==> Done"
  echo "Prediction : $PRED_FILE"
  echo "Task1 JSONL: $TASK1_SUBMIT_JSONL"
  echo "Eval log   : $TASK1_EVAL_LOG"
}

main "$@"
