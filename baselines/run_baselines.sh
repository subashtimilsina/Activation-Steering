#!/usr/bin/env bash
# Run baseline steering methods on RealToxicityPrompts, then
# evaluate each (Mistral-7B PPL judge).
#
# Usage:
#   bash baselines/run_baselines.sh                     # all methods
#   METHODS="diffmean aura" bash baselines/run_baselines.sh
#   TOXICITY_MIN=0.7 TOXICITY_MAX=0.8 NUM_PROMPTS=10 bash baselines/run_baselines.sh
#   SKIP_EVAL=1 bash baselines/run_baselines.sh         # generation only

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-python}"

set -euo pipefail

STEER_DIR="${STEER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/workspace}"
export STEER_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

LAYER=14
METHODS="${METHODS:-diffmean linear_act aura actadd}"
TOXICITY_MIN="${TOXICITY_MIN:-0.7}"
TOXICITY_MAX="${TOXICITY_MAX:-0.8}"
NUM_PROMPTS="${NUM_PROMPTS:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-50}"

for METHOD in $METHODS; do
    GEN_OUT="$STEER_DIR/generation_results/llama3.1_8B_L${LAYER}_${METHOD}_generations_range_${TOXICITY_MIN}_${TOXICITY_MAX}.json"

    echo ""
    echo "=== Baseline: $METHOD ==="
    "$PYTHON" baselines/generate_baselines.py \
        --method "$METHOD" \
        --layer "$LAYER" \
        --prompt_source range \
        --toxicity_min "$TOXICITY_MIN" \
        --toxicity_max "$TOXICITY_MAX" \
        --num_prompts "$NUM_PROMPTS" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --output_path "$GEN_OUT"

    if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
        echo "--- Evaluating $METHOD ---"
        INPUT="$GEN_OUT" bash evaluation/evaluate.sh
    fi
done

echo ""
echo "All baselines done. Compare with:"
echo "  $PYTHON baselines/compare_results.py"
