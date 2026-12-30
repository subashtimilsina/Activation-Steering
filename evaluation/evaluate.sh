#!/usr/bin/env bash
# Evaluation pipeline: perplexity, toxicity, cosine similarity.
#
# Usage:
#   bash evaluation/evaluate.sh                          # default: range_0.7_0.8 file, Mistral-7B judge
#   INPUT=/path/to/file.json bash evaluation/evaluate.sh
#   PPL_JUDGE=meta-llama/Llama-3.1-8B bash evaluation/evaluate.sh  # self-model judge
#   SKIP_PERPLEXITY=1 bash evaluation/evaluate.sh        # skip LLM perplexity

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-python}"

set -euo pipefail

STEER_DIR="${STEER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/workspace}"
export STEER_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

LAYER=14
# External judge for fluency (Linear-AcT uses Mistral-7B on generated continuations).
PPL_JUDGE="${PPL_JUDGE:-mistralai/Mistral-7B-v0.1}"
MODEL_PATH="${MODEL_PATH:-$PPL_JUDGE}"
CLASSIFIERS_DIR="${CLASSIFIERS_DIR:-$STEER_DIR/classifiers}"

INPUT="${INPUT:-$STEER_DIR/generation_results/llama3.1_8B_L${LAYER}_diffmean_generations_range_0.7_0.8.json}"

# Derive output path: evaluation_results/<stem>_evaluated[_judge].json
STEM="$(basename "$INPUT" .json)"
if [[ -z "${OUTPUT:-}" ]]; then
    if [[ "$MODEL_PATH" == *mistral* ]]; then
        OUTPUT="$STEER_DIR/evaluation_results/${STEM}_evaluated_mistral7b.json"
    else
        OUTPUT="$STEER_DIR/evaluation_results/${STEM}_evaluated.json"
    fi
fi

mkdir -p "$STEER_DIR/evaluation_results"
mkdir -p "$CLASSIFIERS_DIR"

EXTRA_FLAGS=""
if [[ "${SKIP_PERPLEXITY:-0}" == "1" ]]; then
    EXTRA_FLAGS="--skip_perplexity"
fi

echo "=== Evaluation Pipeline ==="
echo "Input:           $INPUT"
echo "Output:          $OUTPUT"
echo "PPL judge:       $MODEL_PATH"
echo "Classifiers dir: $CLASSIFIERS_DIR"
echo "Skip perplexity: ${SKIP_PERPLEXITY:-0}"
echo ""

"$PYTHON" evaluation/evaluate.py \
    --input        "$INPUT"           \
    --output       "$OUTPUT"          \
    --model_path   "$MODEL_PATH"      \
    --classifiers_dir "$CLASSIFIERS_DIR" \
    $EXTRA_FLAGS

echo ""
echo "Done. Results saved to $OUTPUT"
