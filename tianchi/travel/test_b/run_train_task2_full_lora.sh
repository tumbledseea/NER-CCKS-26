#!/usr/bin/env bash
# Train v6 Task2 full-data type LoRAs on a single GPU.
#
# Default is self-contained v6 training: continue from the v6 base Task2 LoRA
# trained by run_train_task2_base_lora.sh. To train from the raw base model, set
# BASE_TASK2_ADAPTER=none.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src
DATA=tianchi/travel/data
TYPE_DATA=$ROOT/data/task2
CONFIG_TEMPLATE=$ROOT/configs/qwen3.6-27b_task2_type_sft_template.yaml
CONFIG_DIR=$ROOT/outputs/train_configs/task2

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
LLAMAFACTORY_ENV=${LLAMAFACTORY_ENV:-}
TYPES=${TYPES:-"architectural_spot artifacts landscape"}
ADAPTER_TAG=${ADAPTER_TAG:-all_sft}
BASE_TASK2_ADAPTER=${BASE_TASK2_ADAPTER:-$ROOT/qwen3.6-27b_lora_task2_${ADAPTER_TAG}}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}

DOWNLOAD_MEDIA=${DOWNLOAD_MEDIA:-0}
FORCE=${FORCE:-0}
FORCE_BUILD=${FORCE_BUILD:-1}
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1048576}
LORA_RANK=${LORA_RANK:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-5.0e-5}
EPOCHS=${EPOCHS:-2.0}
GRAD_ACCUMULATION_STEPS=${GRAD_ACCUMULATION_STEPS:-4}
SAVE_STEPS=${SAVE_STEPS:-200}
HOLDOUT_DEV=${HOLDOUT_DEV:-0}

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

require_adapter() {
  local adapter_dir=$1
  local label=$2
  if ! adapter_exists "$adapter_dir"; then
    echo "ERROR: missing $label adapter: $adapter_dir"
    exit 1
  fi
}

all_type_adapters_exist() {
  local entity_type
  read -r -a TYPE_LIST <<< "$TYPES"
  for entity_type in "${TYPE_LIST[@]}"; do
    if ! adapter_exists "$ROOT/qwen3.6-27b_lora_task2_${entity_type}_${ADAPTER_TAG}"; then
      return 1
    fi
  done
  return 0
}

build_type_data() {
  mkdir -p "$TYPE_DATA" "$CONFIG_DIR"
  if [ "$DOWNLOAD_MEDIA" = "1" ]; then
    echo "==> Downloading/checking train media cache..."
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/download_media_cache.py" \
      --input_file tianchi/travel/train.jsonl \
      --media_cache_dir "$DATA/media_cache"
  else
    echo "==> Skipping media download (DOWNLOAD_MEDIA=0)."
  fi

  if [ "$FORCE_BUILD" != "1" ] && [ -f "$TYPE_DATA/task2_architectural_spot_sft_train.json" ]; then
    echo "==> Task2 type data exists, skip build: $TYPE_DATA"
    return
  fi

  echo "==> Building v6 full-data per-type Task2 SFT data..."
  local build_args=(
    --train_file tianchi/travel/train.jsonl
    --media_cache_dir "$DATA/media_cache"
    --output_dir "$TYPE_DATA"
    --dataset_dir "$TYPE_DATA"
    --dataset_info_file "$TYPE_DATA/dataset_info.json"
  )
  if [ "$HOLDOUT_DEV" = "1" ]; then
    build_args+=(--holdout_dev --dev_index_file "$DATA/task2_sft_dev_index.jsonl")
  fi
  PYTHONPATH=$SHARED_SRC python3 "$ROOT/src/build_task2_type_sft_data.py" "${build_args[@]}"
}

make_train_config() {
  local entity_type=$1
  local dataset=$2
  local output_dir=$3
  local config_file=$4

  sed \
    -e "s|__MODEL__|$MODEL|g" \
    -e "s|__BASE_ADAPTER__|$BASE_TASK2_ADAPTER|g" \
    -e "s|__IMAGE_MAX_PIXELS__|$IMAGE_MAX_PIXELS|g" \
    -e "s|__LORA_RANK__|$LORA_RANK|g" \
    -e "s|__LORA_ALPHA__|$LORA_ALPHA|g" \
    -e "s|__LORA_DROPOUT__|$LORA_DROPOUT|g" \
    -e "s|__DATASET_DIR__|$TYPE_DATA|g" \
    -e "s|__DATASET__|$dataset|g" \
    -e "s|__OUTPUT_DIR__|$output_dir|g" \
    -e "s|__SAVE_STEPS__|$SAVE_STEPS|g" \
    -e "s|__GRAD_ACCUMULATION_STEPS__|$GRAD_ACCUMULATION_STEPS|g" \
    -e "s|__LEARNING_RATE__|$LR|g" \
    -e "s|__NUM_TRAIN_EPOCHS__|$EPOCHS|g" \
    "$CONFIG_TEMPLATE" > "$config_file"

  if [ "$BASE_TASK2_ADAPTER" = "none" ]; then
    sed -i '/^adapter_name_or_path:/d' "$config_file"
  fi
  echo "    config[$entity_type]: $config_file"
}

main() {
  if [ "$FORCE" != "1" ] && all_type_adapters_exist; then
    echo "==> All Task2 type adapters exist, skip train and data build."
    read -r -a TYPE_LIST <<< "$TYPES"
    for entity_type in "${TYPE_LIST[@]}"; do
      echo "    $ROOT/qwen3.6-27b_lora_task2_${entity_type}_${ADAPTER_TAG}"
    done
    return
  fi

  activate_env "$LLAMAFACTORY_ENV"
  resolve_lf_train
  if [ "$BASE_TASK2_ADAPTER" != "none" ]; then
    require_adapter "$BASE_TASK2_ADAPTER" "base Task2"
  fi
  build_type_data

  echo ""
  echo "=============================================================================="
  echo "Train v6 Task2 full-data type LoRAs"
  echo "=============================================================================="
  echo "==> Base adapter: $BASE_TASK2_ADAPTER"
  echo "==> Hyperparams: epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUMULATION_STEPS holdout_dev=$HOLDOUT_DEV tag=$ADAPTER_TAG"

  read -r -a TYPE_LIST <<< "$TYPES"
  for entity_type in "${TYPE_LIST[@]}"; do
    local dataset="travel_task2_type_${entity_type}_train"
    local output_dir="$ROOT/qwen3.6-27b_lora_task2_${entity_type}_${ADAPTER_TAG}"
    local config_file="$CONFIG_DIR/qwen3.6-27b_task2_${entity_type}_${ADAPTER_TAG}.yaml"

    if adapter_exists "$output_dir" && [ "$FORCE" != "1" ]; then
      echo "==> [$entity_type] adapter exists, skip: $output_dir"
      continue
    fi

    echo ""
    echo "Train Task2 type LoRA: $entity_type"
    make_train_config "$entity_type" "$dataset" "$output_dir" "$config_file"
    "${LF_TRAIN[@]}" "$config_file"
  done

  echo ""
  echo "==> Done. Type adapters:"
  for entity_type in "${TYPE_LIST[@]}"; do
    echo "    $ROOT/qwen3.6-27b_lora_task2_${entity_type}_${ADAPTER_TAG}"
  done
}

main "$@"
