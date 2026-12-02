#!/usr/bin/env bash
# Run v6 Task2 inference: per-type predict data -> type LoRA samples -> vote.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

ROOT=tianchi/travel/test_b
SHARED_SRC=tianchi/travel/src
DATA=tianchi/travel/data
CONFIG_TEMPLATE=$ROOT/configs/qwen3.6-27b_task2_type_predict_template.yaml

SPLIT=${SPLIT:-test_b}
SAFE_SPLIT=${SPLIT//[^A-Za-z0-9_]/_}
TEST_FILE=${TEST_FILE:-tianchi/travel/${SPLIT}.jsonl}
TYPE_DATA=$ROOT/data/$SAFE_SPLIT/task2
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
LLAMAFACTORY_ENV=${LLAMAFACTORY_ENV:-}
ADAPTER_TAG=${ADAPTER_TAG:-all_sft}
SUBMIT_TAG=${SUBMIT_TAG:-v6_all_sft}
SAMPLE_DIR=$OUT_DIR/task2_type_samples/$SUBMIT_TAG
MERGED_DIR=$OUT_DIR/task2_merged_samples/$SUBMIT_TAG
TMP_DIR=$OUT_DIR/tmp/task2_$SUBMIT_TAG

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}
RUN_START_TS=$(date +%s)
HEARTBEAT_SECONDS=${HEARTBEAT_SECONDS:-60}

N_TASK2_SAMPLES=${N_TASK2_SAMPLES:-${N_SAMPLES:-10}}
FORCE=${FORCE:-0}
DOWNLOAD_MEDIA=${DOWNLOAD_MEDIA:-0}
MEDIA_WORKERS=${MEDIA_WORKERS:-8}
STRICT_IMAGE_CACHE=${STRICT_IMAGE_CACHE:-1}
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1048576}
DO_SAMPLE=${DO_SAMPLE:-true}
TASK2_TEMPERATURE=${TASK2_TEMPERATURE:-${TEMPERATURE:-0.35}}
TASK2_TOP_P=${TASK2_TOP_P:-${TOP_P:-0.85}}
TASK2_NUM_BEAMS=${TASK2_NUM_BEAMS:-1}
TASK2_REPETITION_PENALTY=${TASK2_REPETITION_PENALTY:-1.05}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-4}
VOTE_THRESHOLD=${VOTE_THRESHOLD:-2}
VOTE_CONFIG=${VOTE_CONFIG:-$ROOT/configs/task2_type_vote_default.json}
WRITE_CSV=${WRITE_CSV:-1}

TASK2_SUBMIT_JSONL=${TASK2_SUBMIT_JSONL:-$OUT_DIR/submit_task2_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK2_SUBMIT_CSV=${TASK2_SUBMIT_CSV:-$OUT_DIR/submit_task2_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}

ENTITY_TYPES=(architectural_spot artifacts landscape)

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

count_jsonl_rows() {
  local file=$1
  if [ -f "$file" ]; then
    wc -l < "$file" | tr -d ' '
  else
    echo 0
  fi
}

log_elapsed() {
  local label=$1
  local start_ts=$2
  local now
  now=$(date +%s)
  echo "==> ${label} done in $((now - start_ts))s"
}

run_with_heartbeat() {
  local label=$1
  shift
  local start_ts
  start_ts=$(date +%s)
  "$@" &
  local cmd_pid=$!
  (
    while kill -0 "$cmd_pid" 2>/dev/null; do
      sleep "$HEARTBEAT_SECONDS"
      if kill -0 "$cmd_pid" 2>/dev/null; then
        now=$(date +%s)
        echo "==> ${label} still running... elapsed=$((now - start_ts))s"
      fi
    done
  ) &
  local hb_pid=$!
  trap 'echo "==> interrupted, stopping current LLaMAFactory command..."; kill "$cmd_pid" "$hb_pid" 2>/dev/null || true; wait "$cmd_pid" 2>/dev/null || true; exit 130' INT TERM
  set +e
  wait "$cmd_pid"
  local status=$?
  set -e
  trap - INT TERM
  kill "$hb_pid" 2>/dev/null || true
  wait "$hb_pid" 2>/dev/null || true
  return "$status"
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
    echo "       Train first: bash $ROOT/run_train_task2_full_lora.sh"
    exit 1
  fi
}

require_file() {
  local file=$1
  local label=$2
  if [ ! -f "$file" ]; then
    echo "ERROR: missing $label: $file"
    exit 1
  fi
}

build_predict_data() {
  mkdir -p "$TYPE_DATA" "$OUT_DIR" "$SAMPLE_DIR" "$MERGED_DIR" "$TMP_DIR"
  if [ "$DOWNLOAD_MEDIA" = "1" ]; then
    echo "==> Downloading/checking media cache..."
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/download_media_cache.py" \
      --input_file "$TEST_FILE" \
      --media_cache_dir "$DATA/media_cache" \
      --workers "$MEDIA_WORKERS"
  else
    echo "==> Skipping media download (DOWNLOAD_MEDIA=0)."
  fi

  echo "==> Building v6 per-type Task2 predict data for $TEST_FILE..."
  PYTHONPATH=$SHARED_SRC python3 "$ROOT/src/build_task2_type_predict_data.py" \
    --test_file "$TEST_FILE" \
    --media_cache_dir "$DATA/media_cache" \
    --output_dir "$TYPE_DATA" \
    --dataset_dir "$TYPE_DATA" \
    --dataset_info_file "$TYPE_DATA/dataset_info.json" \
    --split_name "$SAFE_SPLIT"
  validate_images
}

validate_images() {
  PYTHONPATH=$SHARED_SRC python3 - "$TYPE_DATA/task2_${SAFE_SPLIT}_type_predict_index.jsonl" "$STRICT_IMAGE_CACHE" <<'PY'
import json
import sys
from pathlib import Path

index_file = Path(sys.argv[1])
strict = sys.argv[2] == "1"
rows = [json.loads(line) for line in index_file.read_text(encoding="utf-8").splitlines() if line.strip()]
missing = [str(row.get("id")) for row in rows if not row.get("image_ok")]
ok = len(rows) - len(missing)
print(f"==> Task2 image_ok: {ok}/{len(rows)}")
if missing:
    print(f"WARNING: missing cached images for {len(missing)} ids, first ids: {','.join(missing[:20])}")
    if strict:
        raise SystemExit(
            "ERROR: STRICT_IMAGE_CACHE=1. Set DOWNLOAD_MEDIA=1, or put images in "
            "tianchi/travel/data/media_cache, or set STRICT_IMAGE_CACHE=0."
        )
PY
}

make_predict_config() {
  local adapter=$1
  local dataset=$2
  local output_dir=$3
  local seed=$4
  local config_file=$5

  sed \
    -e "s|__MODEL__|$MODEL|g" \
    -e "s|__ADAPTER__|$adapter|g" \
    -e "s|__IMAGE_MAX_PIXELS__|$IMAGE_MAX_PIXELS|g" \
    -e "s|__DO_SAMPLE__|$DO_SAMPLE|g" \
    -e "s|__TEMPERATURE__|$TASK2_TEMPERATURE|g" \
    -e "s|__TOP_P__|$TASK2_TOP_P|g" \
    -e "s|__NUM_BEAMS__|$TASK2_NUM_BEAMS|g" \
    -e "s|__REPETITION_PENALTY__|$TASK2_REPETITION_PENALTY|g" \
    -e "s|__SEED__|$seed|g" \
    -e "s|__DATASET_DIR__|$TYPE_DATA|g" \
    -e "s|__DATASET__|$dataset|g" \
    -e "s|__OUTPUT_DIR__|$output_dir|g" \
    -e "s|__EVAL_BATCH_SIZE__|$EVAL_BATCH_SIZE|g" \
    "$CONFIG_TEMPLATE" > "$config_file"
}

run_type_samples() {
  local entity_type=$1
  local type_i=$2
  local type_total=$3
  local adapter="$ROOT/qwen3.6-27b_lora_task2_${entity_type}_${ADAPTER_TAG}"
  local dataset="travel_task2_type_${SAFE_SPLIT}_${entity_type}_predict"
  local index_file="$TYPE_DATA/task2_${SAFE_SPLIT}_${entity_type}_predict_index.jsonl"
  local rows
  rows=$(count_jsonl_rows "$index_file")
  require_adapter "$adapter" "$entity_type"

  for k in $(seq 1 "$N_TASK2_SAMPLES"); do
    local saved="$SAMPLE_DIR/${entity_type}_sample_${k}.jsonl"
    if [ -f "$saved" ] && [ "$FORCE" != "1" ]; then
      echo "==> Task2 [$type_i/$type_total][$entity_type] sample $k/$N_TASK2_SAMPLES cached rows=$(count_jsonl_rows "$saved"): $saved"
      continue
    fi
    local step_start
    step_start=$(date +%s)
    echo "==> Task2 [$type_i/$type_total][$entity_type] sample $k/$N_TASK2_SAMPLES beam predict rows=$rows num_beams=$TASK2_NUM_BEAMS do_sample=$DO_SAMPLE temperature=$TASK2_TEMPERATURE..."
    local run_dir="$TMP_DIR/${entity_type}_${k}"
    local cfg="$TMP_DIR/${entity_type}_${k}.yaml"
    mkdir -p "$run_dir"
    make_predict_config "$adapter" "$dataset" "$run_dir" $((1000 + k)) "$cfg"
    run_with_heartbeat "Task2 [$entity_type] sample $k/$N_TASK2_SAMPLES LLaMAFactory predict" "${LF_TRAIN[@]}" "$cfg"
    mv "$run_dir/generated_predictions.jsonl" "$saved"
    log_elapsed "Task2 [$entity_type] sample $k/$N_TASK2_SAMPLES predict" "$step_start"
  done
}

merge_sample() {
  local k=$1
  local output_file="$MERGED_DIR/task2_${SAFE_SPLIT}_type_lora_sample_${k}.jsonl"
  if [ -f "$output_file" ] && [ "$FORCE" != "1" ]; then
    echo "==> Task2 merge sample $k cached rows=$(count_jsonl_rows "$output_file"): $output_file"
    return
  fi
  local step_start
  step_start=$(date +%s)
  echo "==> Task2 merge sample $k/$N_TASK2_SAMPLES..."
  PYTHONPATH=$SHARED_SRC python3 "$ROOT/src/merge_task2_type_predictions.py" \
    --combined_index "$TYPE_DATA/task2_${SAFE_SPLIT}_type_predict_index.jsonl" \
    --architectural_spot_index "$TYPE_DATA/task2_${SAFE_SPLIT}_architectural_spot_predict_index.jsonl" \
    --architectural_spot_predict "$SAMPLE_DIR/architectural_spot_sample_${k}.jsonl" \
    --artifacts_index "$TYPE_DATA/task2_${SAFE_SPLIT}_artifacts_predict_index.jsonl" \
    --artifacts_predict "$SAMPLE_DIR/artifacts_sample_${k}.jsonl" \
    --landscape_index "$TYPE_DATA/task2_${SAFE_SPLIT}_landscape_predict_index.jsonl" \
    --landscape_predict "$SAMPLE_DIR/landscape_sample_${k}.jsonl" \
    --output_file "$output_file"
  log_elapsed "Task2 merge sample $k/$N_TASK2_SAMPLES" "$step_start"
}

vote_and_convert() {
  local sample_files=()
  for k in $(seq 1 "$N_TASK2_SAMPLES"); do
    merge_sample "$k"
    sample_files+=("$MERGED_DIR/task2_${SAFE_SPLIT}_type_lora_sample_${k}.jsonl")
  done

  if [ -n "$VOTE_CONFIG" ] && [ -f "$VOTE_CONFIG" ]; then
    echo "==> Voting Task2 with config: $VOTE_CONFIG"
    PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/task2_vote_tuned_submission.py" \
      --predict_files "${sample_files[@]}" \
      --index_file "$TYPE_DATA/task2_${SAFE_SPLIT}_type_predict_index.jsonl" \
      --vocab_file "$DATA/task2_label_vocab.json" \
      --feature_groups_file "$DATA/task2_feature_groups.json" \
      --config_file "$VOTE_CONFIG" \
      --output_file "$TASK2_SUBMIT_JSONL"
  else
    echo "==> Voting Task2 with global threshold=$VOTE_THRESHOLD"
    PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/task2_vote_submission.py" \
      --predict_files "${sample_files[@]}" \
      --index_file "$TYPE_DATA/task2_${SAFE_SPLIT}_type_predict_index.jsonl" \
      --vocab_file "$DATA/task2_label_vocab.json" \
      --feature_groups_file "$DATA/task2_feature_groups.json" \
      --vote_threshold "$VOTE_THRESHOLD" \
      --output_file "$TASK2_SUBMIT_JSONL"
  fi

  if [ "$WRITE_CSV" = "1" ]; then
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/convert_submit_jsonl_to_csv.py" \
      --input_file "$TASK2_SUBMIT_JSONL" \
      --output_file "$TASK2_SUBMIT_CSV" \
      --test_file "$TEST_FILE"
  else
    echo "==> Skip Task2 CSV conversion (WRITE_CSV=0)."
  fi
}

main() {
  require_file "$TEST_FILE" "test file"
  activate_env "$LLAMAFACTORY_ENV"
  resolve_lf_train
  build_predict_data

  echo ""
  echo "=============================================================================="
  echo "v6 Task2 full-data type-LoRA inference on $TEST_FILE"
  echo "=============================================================================="
  echo "==> samples=$N_TASK2_SAMPLES do_sample=$DO_SAMPLE temperature=$TASK2_TEMPERATURE top_p=$TASK2_TOP_P num_beams=$TASK2_NUM_BEAMS"
  echo "==> adapter tag=$ADAPTER_TAG"
  echo "==> submit tag=$SUBMIT_TAG"
  local type_i=0
  local type_total=${#ENTITY_TYPES[@]}
  for entity_type in "${ENTITY_TYPES[@]}"; do
    type_i=$((type_i + 1))
    run_type_samples "$entity_type" "$type_i" "$type_total"
  done

  echo ""
  echo "==> Voting and converting Task2 submission..."
  echo "==> Task2 vote config=$VOTE_CONFIG threshold=$VOTE_THRESHOLD"
  vote_and_convert

  echo ""
  echo "==> Done Task2"
  echo "Task2 JSONL: $TASK2_SUBMIT_JSONL"
  if [ "$WRITE_CSV" = "1" ]; then
    echo "Task2 CSV  : $TASK2_SUBMIT_CSV"
  fi
  log_elapsed "Task2 total" "$RUN_START_TS"
}

main "$@"
