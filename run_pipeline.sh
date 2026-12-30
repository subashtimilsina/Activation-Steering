#!/usr/bin/env bash
# Full pipeline: download RTP -> extract activations -> steer with each baseline -> evaluate.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "Step 1/3: Prepare RealToxicityPrompts"
bash prepare_dataset.sh

echo "Step 2/3: Extract activations"
bash extract_activations.sh

echo "Step 3/3: Generate and evaluate with each baseline"
bash baselines/run_baselines.sh

"${PYTHON:-python}" baselines/compare_results.py
