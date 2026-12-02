#!/usr/bin/env bash
# Train the v6 Task1 LoRA on all gold Task1 rows.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src
DATA=$ROOT/data/task1
CONFIG_TEMPLATE=$ROOT/configs/qwen3.6-27b_task1_full_sft_template.yaml
CONFIG_DIR=$ROOT/outputs/train_configs/task1

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
LLAMAFACTORY_ENV=${LLAMAFACTORY_ENV:-}
ADAPTER_TAG=${ADAPTER_TAG:-all_sft}
OUT=$ROOT/qwen3.6-27b_lora_task1_${ADAPTER_TAG}
RUN_CONFIG=$CONFIG_DIR/qwen3.6-27b_task1_${ADAPTER_TAG}.yaml

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}

FORCE=${FORCE:-0}
FORCE_BUILD=${FORCE_BUILD:-1}
TRAIN_ON_ALL=${TRAIN_ON_ALL:-1}
HOLDOUT_DEV=${HOLDOUT_DEV:-0}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-2.0e-5}
EPOCHS=${EPOCHS:-2.0}
GRAD_ACCUMULATION_STEPS=${GRAD_ACCUMULATION_STEPS:-8}
SAVE_STEPS=${SAVE_STEPS:-500}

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
  mkdir -p "$DATA" "$CONFIG_DIR"
  if [ "$FORCE_BUILD" != "1" ] && [ -f "$DATA/task1_v6_entity_sft_train.jsonl" ]; then
    echo "==> Task1 data exists, skip build: $DATA/task1_v6_entity_sft_train.jsonl"
    return
  fi

  echo "==> Building v6 Task1 SFT data..."
  local build_args=(
    --train_file tianchi/travel/train.jsonl
    --output_dir "$DATA"
    --seed 42
  )
  if [ "$TRAIN_ON_ALL" = "1" ]; then
    build_args+=(--train_on_all)
  fi
  if [ "$HOLDOUT_DEV" = "1" ]; then
    build_args+=(--holdout_dev --dev_ratio 0.2)
  fi
  PYTHONPATH=$SHARED_SRC python3 "$ROOT/src/build_task1_v6_entity_sft.py" "${build_args[@]}"
}

make_config() {
  sed \
    -e "s|__MODEL__|$MODEL|g" \
    -e "s|__LORA_RANK__|$LORA_RANK|g" \
    -e "s|__LORA_ALPHA__|$LORA_ALPHA|g" \
    -e "s|__LORA_DROPOUT__|$LORA_DROPOUT|g" \
    -e "s|__DATASET_DIR__|$DATA|g" \
    -e "s|__OUTPUT_DIR__|$OUT|g" \
    -e "s|__SAVE_STEPS__|$SAVE_STEPS|g" \
    -e "s|__GRAD_ACCUMULATION_STEPS__|$GRAD_ACCUMULATION_STEPS|g" \
    -e "s|__LEARNING_RATE__|$LR|g" \
    -e "s|__NUM_TRAIN_EPOCHS__|$EPOCHS|g" \
    "$CONFIG_TEMPLATE" > "$RUN_CONFIG"
}

main() {
  if adapter_exists "$OUT" && [ "$FORCE" != "1" ]; then
    echo "==> Task1 adapter exists, skip train and data build: $OUT"
    return
  fi

  activate_env "$LLAMAFACTORY_ENV"
  resolve_lf_train
  build_data

  echo ""
  echo "=============================================================================="
  echo "Train v6 Task1 full-data LoRA"
  echo "=============================================================================="
  echo "==> Output: $OUT"
  echo "==> Train on all: $TRAIN_ON_ALL"
  echo "==> Holdout dev: $HOLDOUT_DEV"
  echo "==> Hyperparams: epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUMULATION_STEPS"
  make_config
  echo "==> Config: $RUN_CONFIG"
  "${LF_TRAIN[@]}" "$RUN_CONFIG"
  echo "==> Done: $OUT"
}

main "$@"
