#!/usr/bin/env bash
set -euo pipefail

# Runs the two-stage pipeline for every model in the table on full MATH-500
# and HLE-MCQA. No MATH-100 truncation is used unless you set LIMIT yourself.
# Example overrides:
#   CALIB_SIZE=50 TP=2 BATCH_SIZE=8 SCORE_MODE=binary_ab INCLUDE_REFERENCE=0 bash run_all_qk_experiments.sh

MODELS=(
  ds-r1-llama-8b
  ds-r1-qwen-1.5b
  ds-r1-qwen-7b
  ds-r1-qwen-14b
  qwen3-8b
  qwen3-14b
)

DATASETS=(math500 hle-mcqa)

DATA_DIR="${DATA_DIR:-data/qk_verification}"
RESULTS_DIR="${RESULTS_DIR:-results/qk_verification}"
CALIB_SIZE="${CALIB_SIZE:-100}"
TP="${TP:-1}"
LABEL_TP="${LABEL_TP:-$TP}"
BASELINE_TP="${BASELINE_TP:-$TP}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DTYPE="${DTYPE:-float16}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
SCORE_MODE="${SCORE_MODE:-binary_ab}"   # binary_ab = MCQA-style calibrated head search; punct_norm = old norm trick.
BINARY_KEY_POSITION="${BINARY_KEY_POSITION:-option_line_end}"  # option_line_end | option_letter | option_value
LIMIT="${LIMIT:-}"                       # leave empty for full dataset
LABEL_JUDGE_MODEL="${LABEL_JUDGE_MODEL:-qwen3-32b}"
INCLUDE_REFERENCE="${INCLUDE_REFERENCE:-1}" # 1 gives verifier/baseline the reference answer; 0 is problem+solution only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DATA_DIR" "$RESULTS_DIR"

REF_ARGS=()
QK_REF_ARGS=()
if [[ "$INCLUDE_REFERENCE" == "1" ]]; then
  REF_ARGS=(--baseline-include-reference)
  QK_REF_ARGS=(--include-reference)
fi

for MODEL in "${MODELS[@]}"; do
  for DATASET in "${DATASETS[@]}"; do
    CSV="$DATA_DIR/${MODEL}_${DATASET}.csv"
    OUT="$RESULTS_DIR/${MODEL}_${DATASET}_${SCORE_MODE}"

    LIMIT_ARGS=()
    if [[ -n "$LIMIT" ]]; then
      LIMIT_ARGS=(--limit "$LIMIT")
    fi

    LABEL_ARGS=(--label-mode judge --label-judge-model "$LABEL_JUDGE_MODEL")
    if [[ "$DATASET" == "hle-mcqa" ]]; then
      # HLE-MCQA has a gold option letter, so exact labeling is cleaner and cheaper.
      LABEL_ARGS=(--label-mode exact)
    fi

    echo "=== Generate/fix baseline: model=$MODEL dataset=$DATASET ==="
    if [[ ! -f "$CSV" ]]; then
      python "$SCRIPT_DIR/vllm_generate_and_judge_fixed.py" \
        --dataset "$DATASET" \
        --model "$MODEL" \
        --tp "$TP" \
        --label-tp "$LABEL_TP" \
        --baseline-tp "$BASELINE_TP" \
        --batch-size "$BATCH_SIZE" \
        "${LIMIT_ARGS[@]}" \
        "${LABEL_ARGS[@]}" \
        --run-baseline-judge \
        "${REF_ARGS[@]}" \
        --out "$CSV"
    else
      echo "CSV already exists: $CSV"
    fi

    echo "=== Calibrate/evaluate QK: model=$MODEL dataset=$DATASET ==="
    python "$SCRIPT_DIR/qk_calibrated_verifier.py" \
      --model "$MODEL" \
      --input-csv "$CSV" \
      --problem-col problem \
      --answer-col answer \
      --solution-col llm_solution \
      --gold-col correct \
      --baseline-col is_llm_correct \
      --score-mode "$SCORE_MODE" \
      --qk-text-mode verifier_prompt \
      --binary-key-position "$BINARY_KEY_POSITION" \
      "${QK_REF_ARGS[@]}" \
      --calib-size "$CALIB_SIZE" \
      --dtype "$DTYPE" \
      --max-length "$MAX_LENGTH" \
      --out-dir "$OUT"
  done
done
