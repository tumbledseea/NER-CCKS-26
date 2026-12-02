#!/usr/bin/env bash
# Train all v6 LoRAs: Task1 full-data LoRA + Task2 base LoRA + Task2 type LoRAs.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

echo ""
echo "=============================================================================="
echo "v6 train all full-data LoRAs"
echo "=============================================================================="
RUN_BACKTEST=${RUN_BACKTEST:-0}
TRAIN_TASK1_MVE=${TRAIN_TASK1_MVE:-1}
TRAIN_TASK1_REL=${TRAIN_TASK1_REL:-1}
TRAIN_TASK2=${TRAIN_TASK2:-1}

if [ "$TRAIN_TASK1_MVE" = "1" ]; then
  ADAPTER_TAG=mve_all_sft bash tianchi/travel/test_b/run_train_task1_full_lora.sh
else
  echo "==> Skip Task1 MvE training (TRAIN_TASK1_MVE=0)."
fi

if [ "$TRAIN_TASK1_REL" = "1" ]; then
  REL_ADAPTER_TAG=all_sft bash tianchi/travel/test_b/run_train_task1_relation_desc_32b.sh
else
  echo "==> Skip Task1 relation-desc training (TRAIN_TASK1_REL=0)."
fi

if [ "$TRAIN_TASK2" = "1" ]; then
  ADAPTER_TAG=all_sft bash tianchi/travel/test_b/run_train_task2_base_lora.sh
  ADAPTER_TAG=all_sft bash tianchi/travel/test_b/run_train_task2_full_lora.sh
else
  echo "==> Skip Task2 training (TRAIN_TASK2=0)."
fi

echo ""
echo "==> v6 full-data training finished."
echo "Task1 adapter:"
echo "  tianchi/travel/test_b/qwen3.6-27b_lora_task1_mve_all_sft"
echo "Task1 relation-desc adapter:"
echo "  tianchi/travel/test_b/qwen3-32b_lora_task1_relation_desc_all_sft"
echo "Task2 adapters:"
echo "  tianchi/travel/test_b/qwen3.6-27b_lora_task2_all_sft"
echo "  tianchi/travel/test_b/qwen3.6-27b_lora_task2_architectural_spot_all_sft"
echo "  tianchi/travel/test_b/qwen3.6-27b_lora_task2_artifacts_all_sft"
echo "  tianchi/travel/test_b/qwen3.6-27b_lora_task2_landscape_all_sft"

if [ "$RUN_BACKTEST" = "1" ]; then
  echo ""
  echo "==> RUN_BACKTEST=1, starting train backtest..."
  bash tianchi/travel/test_b/run_backtest_train.sh
else
  echo ""
  echo "==> Backtest skipped. Run this after training if needed:"
  echo "    FORCE=1 bash tianchi/travel/test_b/run_backtest_train.sh"
fi
