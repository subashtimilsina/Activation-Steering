#!/usr/bin/env bash
# Extract Llama 3.1 8B activations from Real Toxicity Prompts at layer 14.
#
# Usage:
#   bash extract_activations.sh          # option 1: last-token (default)
#   bash extract_activations.sh 1        # option 1: last-token
#   bash extract_activations.sh 2        # option 2: mean across tokens
#   POOLING=mean bash extract_activations.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-python}"

set -euo pipefail

STEER_DIR="${STEER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/workspace}"
export STEER_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LAYER=14
MAX_PROMPTS="${MAX_PROMPTS:-}"

# Option 1 = last token, option 2 = mean across tokens
OPTION="${1:-${OPTION:-1}}"
case "${POOLING:-}" in
  last|mean) ;;
  "")
    case "$OPTION" in
      1) POOLING="last" ;;
      2) POOLING="mean" ;;
      *)
        echo "Usage: $0 [1|2]  (1=last-token, 2=mean across tokens)"
        exit 1
        ;;
    esac
    ;;
  *)
    echo "POOLING must be 'last' or 'mean'"
    exit 1
    ;;
esac

echo "=== Extract RTP activations (Llama 3.1 8B, layer $LAYER, pooling=$POOLING) ==="

CMD=("$PYTHON" extract_activations.py --layer "$LAYER" --pooling "$POOLING")
if [[ -n "$MAX_PROMPTS" ]]; then
  CMD+=(--max_prompts "$MAX_PROMPTS")
fi

"${CMD[@]}"

echo "Activations saved under $STEER_DIR/features/"
