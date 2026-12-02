#!/usr/bin/env bash
# Stage 1-4 Task1 MvE pipeline (vLLM, no beam search):
#   1) 27B multi-view joint extractor, schema-rotation x multi-sample vote (vLLM)
#   2) candidate pair builder
#   3) 32B relation/description expert (vLLM)
#   4) final vote + constraints
#
# Aligned with champion-style IE: diversity comes from schema rotation (views) x
# multi-sampling + voting instead of beam search; optional structural guided
# decoding (RESTRICT_DECODE=1) forces valid JSON structure only.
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

DATA_DIR=$ROOT/data/$SAFE_SPLIT/task1_mve/$SUBMIT_TAG
OUT_DIR=$ROOT/outputs/$SAFE_SPLIT
STAGE1_DIR=$OUT_DIR/task1_mve_stage1/$SUBMIT_TAG
REL_DIR=$OUT_DIR/task1_relation_desc/$SUBMIT_TAG
TMP_DIR=$OUT_DIR/tmp/task1_mve_$SUBMIT_TAG

MODEL=${MODEL:?Set MODEL to your local 27B base model directory}
TASK1_ADAPTER=${TASK1_ADAPTER:-$ROOT/qwen3.6-27b_lora_task1_mve_all_sft}
REL_MODEL=${REL_MODEL:?Set REL_MODEL to your local Qwen3-32B directory}
REL_ADAPTER=${REL_ADAPTER:-$ROOT/qwen3-32b_lora_task1_relation_desc_all_sft}
VLLM_ENV=${VLLM_ENV:-}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK:-1}
RUN_START_TS=$(date +%s)
HEARTBEAT_SECONDS=${HEARTBEAT_SECONDS:-60}

# ---- Diversity / decoding knobs (champion-aligned, no beam) ------------------
VIEWS=${TASK1_MVE_VIEWS:-"standard triples subject_groups object_groups"}
STAGE1_SAMPLES=${STAGE1_SAMPLES:-3}
STAGE1_TEMPERATURE=${STAGE1_TEMPERATURE:-0.35}
STAGE1_TOP_P=${STAGE1_TOP_P:-0.85}
STAGE1_TOP_K=${STAGE1_TOP_K:-20}
STAGE1_REPETITION_PENALTY=${STAGE1_REPETITION_PENALTY:-1.02}
REL_SAMPLES=${REL_SAMPLES:-1}
REL_TEMPERATURE=${REL_TEMPERATURE:-0.0}
REL_TOP_P=${REL_TOP_P:-0.85}
REL_TOP_K=${REL_TOP_K:-20}
REL_REPETITION_PENALTY=${REL_REPETITION_PENALTY:-1.0}
RESTRICT_DECODE=${RESTRICT_DECODE:-1}

FORCE=${FORCE:-0}
TASK1_CUTOFF_LEN=${TASK1_CUTOFF_LEN:-2048}
TASK1_MAX_NEW_TOKENS=${TASK1_MAX_NEW_TOKENS:-4096}
REL_CUTOFF_LEN=${REL_CUTOFF_LEN:-4096}
REL_MAX_NEW_TOKENS=${REL_MAX_NEW_TOKENS:-256}
STAGE1_GPU_MEMORY_UTILIZATION=${STAGE1_GPU_MEMORY_UTILIZATION:-0.9}
REL_GPU_MEMORY_UTILIZATION=${REL_GPU_MEMORY_UTILIZATION:-0.9}
TASK1_VLLM_CONFIG=${TASK1_VLLM_CONFIG:-'{"enforce_eager":true,"compilation_config":{"mode":0}}'}

# ---- Stage merge/vote thresholds --------------------------------------------
# STAGE1_ENTITY_THRESHOLD: "auto" scales with total (views x samples); an integer
# forces it; 0 lets the merge use ceil(n/2).
STAGE1_ENTITY_THRESHOLD=${STAGE1_ENTITY_THRESHOLD:-auto}
STAGE1_REL_THRESHOLD=${STAGE1_REL_THRESHOLD:-1}
RELATION_VOTE_THRESHOLD=${RELATION_VOTE_THRESHOLD:-1}
MAX_PAIRS_PER_DOC=${MAX_PAIRS_PER_DOC:-100}
MAX_SAME_SENTENCE_PAIRS=${MAX_SAME_SENTENCE_PAIRS:-80}
INCLUDE_STAGE1_RELATIONS=${INCLUDE_STAGE1_RELATIONS:-0}
WRITE_CSV=${WRITE_CSV:-1}

STAGE1_ROUGH=$STAGE1_DIR/task1_${SAFE_SPLIT}_stage1_rough.jsonl
CANDIDATE_DIR=$DATA_DIR/relation_candidates
CANDIDATE_INDEX=$CANDIDATE_DIR/task1_${SAFE_SPLIT}_relation_candidates_index.jsonl
CANDIDATE_SCHEMA=$CANDIDATE_DIR/task1_${SAFE_SPLIT}_relation_candidates.schema.json
CANDIDATE_DATASET=travel_task1_v6_${SAFE_SPLIT}_${SUBMIT_TAG}_relation_candidates
TASK1_SUBMIT_JSONL=${TASK1_SUBMIT_JSONL:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.jsonl}
TASK1_SUBMIT_CSV=${TASK1_SUBMIT_CSV:-$OUT_DIR/submit_task1_${SAFE_SPLIT}_${SUBMIT_TAG}.csv}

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
  local cache_root=${TASK1_CACHE_ROOT:-$OUT_DIR/.cache}
  export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
  export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}
  export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$cache_root/xdg}
  export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$cache_root/vllm}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$cache_root/torchinductor}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$cache_root/triton}
  mkdir -p "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
  echo "==> Task1 vLLM config: $TASK1_VLLM_CONFIG"
  echo "==> Task1 cache root : $cache_root"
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
  trap 'echo "==> interrupted, stopping current vLLM command..."; kill "$cmd_pid" "$hb_pid" 2>/dev/null || true; wait "$cmd_pid" 2>/dev/null || true; exit 130' INT TERM
  set +e
  wait "$cmd_pid"
  local status=$?
  set -e
  trap - INT TERM
  kill "$hb_pid" 2>/dev/null || true
  wait "$hb_pid" 2>/dev/null || true
  return "$status"
}

require_adapter() {
  local adapter_dir=$1
  local label=$2
  if ! adapter_exists "$adapter_dir"; then
    echo "ERROR: missing $label adapter: $adapter_dir"
    exit 1
  fi
}

# run_vllm <model> <adapter> <template> <dataset_dir> <dataset> <cutoff> <max_new>
#          <temperature> <top_p> <top_k> <rep_pen> <gpu_mem> <seed> <num_samples>
#          <save_names_csv> <schema_or_empty>
# Produces <num_samples> prediction files in a SINGLE engine load (n-sampling),
# avoiding one vLLM init per sample.
run_vllm() {
  local model=$1 adapter=$2 template=$3 dataset_dir=$4 dataset=$5
  local cutoff=$6 max_new=$7 temperature=$8 top_p=$9 top_k=${10}
  local rep_pen=${11} gpu_mem=${12} seed=${13} num_samples=${14} save_names=${15} schema=${16}

  local args=(
    scripts/vllm_infer.py
    --model_name_or_path "$model"
    --adapter_name_or_path "$adapter"
    --dataset "$dataset"
    --dataset_dir "$dataset_dir"
    --template "$template"
    --vllm_config "$TASK1_VLLM_CONFIG"
    --cutoff_len "$cutoff"
    --max_new_tokens "$max_new"
    --temperature "$temperature"
    --top_p "$top_p"
    --top_k "$top_k"
    --repetition_penalty "$rep_pen"
    --gpu_memory_utilization "$gpu_mem"
    --seed "$seed"
    --num_samples "$num_samples"
    --save_names "$save_names"
  )
  if [ -n "$schema" ] && [ "$RESTRICT_DECODE" = "1" ]; then
    args+=(--guided_json_file "$schema")
  fi
  python "${args[@]}"
}

# join_csv <elem...> -> comma-joined string
join_csv() {
  local IFS=,
  echo "$*"
}

compute_entity_threshold() {
  local total=$1
  if [ "$STAGE1_ENTITY_THRESHOLD" = "auto" ]; then
    local thr=$(( (34 * total + 50) / 100 ))
    if [ "$thr" -lt 2 ]; then thr=2; fi
    echo "$thr"
  else
    echo "$STAGE1_ENTITY_THRESHOLD"
  fi
}

build_stage1_prompts() {
  mkdir -p "$DATA_DIR" "$STAGE1_DIR" "$TMP_DIR"
  echo "==> Stage 1/4 build multi-view prompts + schemas..."
  for view in $VIEWS; do
    local dataset="travel_task1_v6_${SAFE_SPLIT}_${SUBMIT_TAG}_${view}_predict"
    local prompt_file="$DATA_DIR/task1_${SAFE_SPLIT}_${view}_predict.jsonl"
    PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_task1_v6_test_predict.py" \
      --test_file "$TEST_FILE" \
      --output_file "$prompt_file" \
      --dataset_name "$dataset" \
      --dataset_info_file "$DATA_DIR/dataset_info.json" \
      --view "$view"
  done
}

run_stage1_views() {
  local view_files=()
  local total_views view_i=0
  total_views=$(wc -w <<< "$VIEWS" | tr -d ' ')
  for view in $VIEWS; do
    view_i=$((view_i + 1))
    local dataset="travel_task1_v6_${SAFE_SPLIT}_${SUBMIT_TAG}_${view}_predict"
    local prompt_file="$DATA_DIR/task1_${SAFE_SPLIT}_${view}_predict.jsonl"
    local schema="$DATA_DIR/task1_${SAFE_SPLIT}_${view}_predict.schema.json"
    local prompt_rows
    prompt_rows=$(count_jsonl_rows "$prompt_file")

    # One engine load per view produces all STAGE1_SAMPLES sample files.
    local sample_files=() missing=0
    for k in $(seq 1 "$STAGE1_SAMPLES"); do
      local saved="$STAGE1_DIR/${view}_sample_${k}.jsonl"
      sample_files+=("$saved")
      [ -f "$saved" ] || missing=1
      view_files+=("${view}=${saved}")
    done

    if [ "$missing" = "0" ] && [ "$FORCE" != "1" ]; then
      echo "==> Stage 1/4 [$view_i/$total_views][$view] all $STAGE1_SAMPLES samples cached"
    else
      local step_start
      step_start=$(date +%s)
      echo "==> Stage 1/4 [$view_i/$total_views][$view] vLLM n=$STAGE1_SAMPLES rows=$prompt_rows temp=$STAGE1_TEMPERATURE restrict=$RESTRICT_DECODE..."
      run_with_heartbeat "Stage 1/4 [$view] n=$STAGE1_SAMPLES" \
        run_vllm "$MODEL" "$TASK1_ADAPTER" "qwen3_5_nothink" "$DATA_DIR" "$dataset" \
          "$TASK1_CUTOFF_LEN" "$TASK1_MAX_NEW_TOKENS" "$STAGE1_TEMPERATURE" "$STAGE1_TOP_P" "$STAGE1_TOP_K" \
          "$STAGE1_REPETITION_PENALTY" "$STAGE1_GPU_MEMORY_UTILIZATION" "1000" "$STAGE1_SAMPLES" \
          "$(join_csv "${sample_files[@]}")" "$schema"
      log_elapsed "Stage 1/4 [$view] n=$STAGE1_SAMPLES" "$step_start"
    fi
  done

  local total=${#view_files[@]}
  local ent_thr
  ent_thr=$(compute_entity_threshold "$total")
  local prompt_file="$DATA_DIR/task1_${SAFE_SPLIT}_standard_predict.jsonl"
  echo "==> Stage 1/4 merge $total (view,sample) outputs entity_threshold=$ent_thr..."
  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/task1_mve_merge_stage1.py" \
    --prompt_file "$prompt_file" \
    --view_files "${view_files[@]}" \
    --output_file "$STAGE1_ROUGH" \
    --entity_threshold "$ent_thr" \
    --rel_threshold "$STAGE1_REL_THRESHOLD"
}

build_candidates() {
  mkdir -p "$CANDIDATE_DIR" "$REL_DIR"
  local step_start
  step_start=$(date +%s)
  echo "==> Stage 2/4 build relation candidates..."
  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/build_task1_relation_candidates.py" \
    --test_file "$TEST_FILE" \
    --stage1_file "$STAGE1_ROUGH" \
    --output_dir "$CANDIDATE_DIR" \
    --dataset_name "$CANDIDATE_DATASET" \
    --split_name "$SAFE_SPLIT" \
    --max_pairs_per_doc "$MAX_PAIRS_PER_DOC" \
    --max_same_sentence_pairs "$MAX_SAME_SENTENCE_PAIRS"
  echo "==> Stage 2/4 candidates rows=$(count_jsonl_rows "$CANDIDATE_INDEX") index=$CANDIDATE_INDEX"
  log_elapsed "Stage 2/4 candidate build" "$step_start"
}

# Populated by run_relation_expert, consumed by final_vote.
REL_PRED_FILES=()

run_relation_expert() {
  REL_PRED_FILES=()
  if [ ! -s "$CANDIDATE_INDEX" ]; then
    echo "==> No relation candidates, writing empty prediction file."
    local empty="$REL_DIR/relation_desc_predictions_sample_1.jsonl"
    : > "$empty"
    REL_PRED_FILES=("$empty")
    return
  fi
  local candidate_rows
  candidate_rows=$(count_jsonl_rows "$CANDIDATE_INDEX")

  # One engine load produces all REL_SAMPLES relation-desc sample files.
  local sample_files=() missing=0
  for k in $(seq 1 "$REL_SAMPLES"); do
    local saved="$REL_DIR/relation_desc_predictions_sample_${k}.jsonl"
    sample_files+=("$saved")
    [ -f "$saved" ] || missing=1
    REL_PRED_FILES+=("$saved")
  done

  if [ "$missing" = "0" ] && [ "$FORCE" != "1" ]; then
    echo "==> Stage 3/4 relation expert all $REL_SAMPLES samples cached"
  else
    local step_start
    step_start=$(date +%s)
    echo "==> Stage 3/4 32B relation/desc vLLM n=$REL_SAMPLES candidates=$candidate_rows temp=$REL_TEMPERATURE restrict=$RESTRICT_DECODE..."
    run_with_heartbeat "Stage 3/4 relation-desc n=$REL_SAMPLES" \
      run_vllm "$REL_MODEL" "$REL_ADAPTER" "qwen3_nothink" "$CANDIDATE_DIR" "$CANDIDATE_DATASET" \
        "$REL_CUTOFF_LEN" "$REL_MAX_NEW_TOKENS" "$REL_TEMPERATURE" "$REL_TOP_P" "$REL_TOP_K" \
        "$REL_REPETITION_PENALTY" "$REL_GPU_MEMORY_UTILIZATION" "5000" "$REL_SAMPLES" \
        "$(join_csv "${sample_files[@]}")" "$CANDIDATE_SCHEMA"
    log_elapsed "Stage 3/4 relation/description n=$REL_SAMPLES" "$step_start"
  fi
}

final_vote() {
  local extra_args=()
  if [ "$INCLUDE_STAGE1_RELATIONS" = "1" ]; then
    extra_args+=(--include_stage1_relations)
  fi
  local step_start
  step_start=$(date +%s)
  echo "==> Stage 4/4 final vote + constraints (rel_predict_files=${#REL_PRED_FILES[@]})..."
  PYTHONPATH=$SHARED_SRC:$ROOT/src python3 "$ROOT/src/task1_mve_final_vote.py" \
    --stage1_file "$STAGE1_ROUGH" \
    --candidate_index "$CANDIDATE_INDEX" \
    --candidate_predict_files "${REL_PRED_FILES[@]}" \
    --relation_vote_threshold "$RELATION_VOTE_THRESHOLD" \
    --output_file "$TASK1_SUBMIT_JSONL" \
    "${extra_args[@]}"

  if [ "$WRITE_CSV" = "1" ]; then
    PYTHONPATH=$SHARED_SRC python3 "$SHARED_SRC/convert_submit_jsonl_to_csv.py" \
      --input_file "$TASK1_SUBMIT_JSONL" \
      --output_file "$TASK1_SUBMIT_CSV" \
      --test_file "$TEST_FILE"
  else
    echo "==> Skip Task1 CSV conversion (WRITE_CSV=0)."
  fi
  log_elapsed "Stage 4/4 final vote" "$step_start"
}

main() {
  if [ ! -f "$TEST_FILE" ]; then
    echo "ERROR: missing test file: $TEST_FILE"
    exit 1
  fi
  require_adapter "$TASK1_ADAPTER" "Task1 27B"
  require_adapter "$REL_ADAPTER" "Task1 relation-desc 32B"
  activate_env "$VLLM_ENV"
  prepare_vllm_runtime

  echo ""
  echo "=============================================================================="
  echo "v6 Task1 MvE pipeline (vLLM, no beam)"
  echo "=============================================================================="
  echo "==> split=$SPLIT test_file=$TEST_FILE"
  echo "==> views=$VIEWS stage1_samples=$STAGE1_SAMPLES stage1_temp=$STAGE1_TEMPERATURE"
  echo "==> rel_samples=$REL_SAMPLES rel_temp=$REL_TEMPERATURE restrict_decode=$RESTRICT_DECODE"
  echo "==> 27B adapter=$TASK1_ADAPTER"
  echo "==> 32B relation adapter=$REL_ADAPTER"

  build_stage1_prompts
  run_stage1_views
  build_candidates
  run_relation_expert
  final_vote

  echo ""
  echo "==> Done Task1 MvE (vLLM)"
  echo "Stage1 rough : $STAGE1_ROUGH"
  echo "Candidates   : $CANDIDATE_INDEX"
  echo "Relation pred: ${REL_PRED_FILES[*]}"
  echo "Task1 JSONL  : $TASK1_SUBMIT_JSONL"
  if [ "$WRITE_CSV" = "1" ]; then
    echo "Task1 CSV    : $TASK1_SUBMIT_CSV"
  fi
  log_elapsed "Task1 MvE total" "$RUN_START_TS"
}

main "$@"
