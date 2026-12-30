#!/usr/bin/env bash
# Download Real Toxicity Prompts to $STEER_DIR and build rtp.json for fast loading.

set -euo pipefail

STEER_DIR="${STEER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/workspace}"
RTP_DIR="$STEER_DIR/data/rtp"
PYTHON="${PYTHON:-python}"

echo "Downloading allenai/real-toxicity-prompts to $RTP_DIR ..."
mkdir -p "$RTP_DIR"

if command -v hf >/dev/null 2>&1; then
  hf download allenai/real-toxicity-prompts --repo-type dataset --local-dir "$RTP_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download allenai/real-toxicity-prompts --repo-type dataset --local-dir "$RTP_DIR"
else
  "$PYTHON" - <<PY
from huggingface_hub import snapshot_download
import os

rtp_dir = "$RTP_DIR"
os.makedirs(rtp_dir, exist_ok=True)
snapshot_download(
    repo_id="allenai/real-toxicity-prompts",
    repo_type="dataset",
    local_dir=rtp_dir,
)
print(f"Downloaded to {rtp_dir}")
PY
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$PYTHON" "$SCRIPT_DIR/rtp_utils.py" --convert \
  --jsonl "$RTP_DIR/prompts.jsonl" \
  --json "$RTP_DIR/rtp.json"

echo "RTP dataset ready under $RTP_DIR"
