#!/usr/bin/env bash
# Train the v6 32B relation/description expert on all Task1 train relations.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src
DATA=$ROOT/data/task1_relation_desc
CONFIG_TEMPLATE=$ROOT/configs/qwen3-32b_relation_desc_sft_template.yaml
CONFIG_DIR=$ROOT/outputs/train_configs/task1_relation_desc

MODEL=${REL_MODEL:?Set REL_MODEL to your local Qwen3-32B directory}
LLAMAFACTORY_ENV=${LLAMAFACTORY_ENV:-}
ADAPTER_TAG=${REL_ADAPTER_TAG:-all_sft}
OUT=$ROOT/qwen3-32b_lora_task1_relation_desc_${ADAPTER_TAG}
RUN_CONFIG=$CONFIG_DIR/qwen3-32b_task1_relation_desc_${ADAPTER_TAG}.yaml

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}

FORCE=${FORCE:-0}
FORCE_BUILD=${FORCE_BUILD:-1}
NEG_PER_POSITIVE=${NEG_PER_POSITIVE:-3}
MAX_SAME_SENTENCE_PAIRS=${MAX_SAME_SENTENCE_PAIRS:-80}
LORA_RANK=${REL_LORA_RANK:-32}
LORA_ALPHA=${REL_LORA_ALPHA:-64}
LORA_DROPOUT=${REL_LORA_DROPOUT:-0.05}
LR=${REL_LR:-2.0e-5}
EPOCHS=${REL_EPOCHS:-2.0}
GRAD_ACCUMULATION_STEPS=${REL_GRAD_ACCUMULATION_STEPS:-8}
SAVE_STEPS=${REL_SAVE_STEPS:-200}
CUTOFF_LEN=${REL_CUTOFF_LEN:-4096}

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
  if [ "$FORCE_BUILD" != "1" ] && [ -f "$DATA/task1_v6_relation_desc_train.jsonl" ]; then
    echo "==> Relation-desc data exists, skip build: $DATA/task1_v6_relation_desc_train.jsonl"
    return
  fi
  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_task1_relation_desc_sft.py" \
    --train_file tianchi/travel/train.jsonl \
    --output_dir "$DATA" \
    --dataset_info_file "$DATA/dataset_info.json" \
    --neg_per_positive "$NEG_PER_POSITIVE" \
    --max_same_sentence_pairs "$MAX_SAME_SENTENCE_PAIRS"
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
    -e "s|__CUTOFF_LEN__|$CUTOFF_LEN|g" \
    "$CONFIG_TEMPLATE" > "$RUN_CONFIG"
}

main() {
  if adapter_exists "$OUT" && [ "$FORCE" != "1" ]; then
    echo "==> Relation-desc adapter exists, skip train and data build: $OUT"
    return
  fi

  activate_env "$LLAMAFACTORY_ENV"
  resolve_lf_train
  build_data

  echo ""
  echo "=============================================================================="
  echo "Train v6 32B relation/description expert"
  echo "=============================================================================="
  echo "==> Model: $MODEL"
  echo "==> Output: $OUT"
  echo "==> Hyperparams: epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUMULATION_STEPS"
  make_config
  echo "==> Config: $RUN_CONFIG"
  "${LF_TRAIN[@]}" "$RUN_CONFIG"
  echo "==> Done: $OUT"
}

main "$@"
