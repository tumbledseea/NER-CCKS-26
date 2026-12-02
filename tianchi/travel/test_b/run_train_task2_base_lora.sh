#!/usr/bin/env bash
# Train the v6 base Task2 LoRA on all gold Task2 rows.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src
DATA=tianchi/travel/data
BASE_DATA=$ROOT/data/task2_base
CONFIG_TEMPLATE=$ROOT/configs/qwen3.6-27b_task2_base_full_sft_template.yaml
CONFIG_DIR=$ROOT/outputs/train_configs/task2_base

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
LLAMAFACTORY_ENV=${LLAMAFACTORY_ENV:-}
ADAPTER_TAG=${ADAPTER_TAG:-all_sft}
OUT=$ROOT/qwen3.6-27b_lora_task2_${ADAPTER_TAG}
RUN_CONFIG=$CONFIG_DIR/qwen3.6-27b_task2_base_${ADAPTER_TAG}.yaml

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}

DOWNLOAD_MEDIA=${DOWNLOAD_MEDIA:-0}
FORCE=${FORCE:-0}
FORCE_BUILD=${FORCE_BUILD:-1}
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1048576}
LORA_RANK=${LORA_RANK:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-1.0e-4}
EPOCHS=${EPOCHS:-2.0}
GRAD_ACCUMULATION_STEPS=${GRAD_ACCUMULATION_STEPS:-8}
SAVE_STEPS=${SAVE_STEPS:-200}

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

resolve_lf_train() {
  if command -v llamafactory-cli >/dev/null 2>&1; then
    LF_TRAIN=(llamafactory-cli train)
  else
    LF_TRAIN=(python -m llamafactory.cli train)
  fi
}

build_data() {
  mkdir -p "$BASE_DATA" "$CONFIG_DIR"
  if [ "$DOWNLOAD_MEDIA" = "1" ]; then
    echo "==> Downloading/checking train media cache..."
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/download_media_cache.py" \
      --input_file tianchi/travel/train.jsonl \
      --media_cache_dir "$DATA/media_cache"
  else
    echo "==> Skipping media download (DOWNLOAD_MEDIA=0)."
  fi

  if [ "$FORCE_BUILD" != "1" ] && [ -f "$BASE_DATA/task2_v6_full_sft_train.json" ]; then
    echo "==> Task2 base data exists, skip build: $BASE_DATA/task2_v6_full_sft_train.json"
    return
  fi

  echo "==> Building v6 full-data Task2 base SFT data..."
  PYTHONPATH=$SHARED_SRC python3 "$ROOT/src/build_task2_full_sft_data.py" \
    --train_file tianchi/travel/train.jsonl \
    --media_cache_dir "$DATA/media_cache" \
    --output_dir "$BASE_DATA" \
    --dataset_dir "$BASE_DATA" \
    --dataset_info_file "$BASE_DATA/dataset_info.json"
}

make_config() {
  sed \
    -e "s|__MODEL__|$MODEL|g" \
    -e "s|__IMAGE_MAX_PIXELS__|$IMAGE_MAX_PIXELS|g" \
    -e "s|__LORA_RANK__|$LORA_RANK|g" \
    -e "s|__LORA_ALPHA__|$LORA_ALPHA|g" \
    -e "s|__LORA_DROPOUT__|$LORA_DROPOUT|g" \
    -e "s|__DATASET_DIR__|$BASE_DATA|g" \
    -e "s|__OUTPUT_DIR__|$OUT|g" \
    -e "s|__SAVE_STEPS__|$SAVE_STEPS|g" \
    -e "s|__GRAD_ACCUMULATION_STEPS__|$GRAD_ACCUMULATION_STEPS|g" \
    -e "s|__LEARNING_RATE__|$LR|g" \
    -e "s|__NUM_TRAIN_EPOCHS__|$EPOCHS|g" \
    "$CONFIG_TEMPLATE" > "$RUN_CONFIG"
}

main() {
  if adapter_exists "$OUT" && [ "$FORCE" != "1" ]; then
    echo "==> Task2 base adapter exists, skip train and data build: $OUT"
    return
  fi

  activate_env "$LLAMAFACTORY_ENV"
  resolve_lf_train
  build_data

  echo ""
  echo "=============================================================================="
  echo "Train v6 Task2 base full-data LoRA"
  echo "=============================================================================="
  echo "==> Output: $OUT"
  echo "==> Hyperparams: epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUMULATION_STEPS"
  make_config
  echo "==> Config: $RUN_CONFIG"
  "${LF_TRAIN[@]}" "$RUN_CONFIG"
  echo "==> Done: $OUT"
}

main "$@"
