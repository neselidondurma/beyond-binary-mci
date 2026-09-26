#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
for task in "${TASKS[@]}"; do
    python -m beyond_binary.preprocessing.run \
        --input-dir "$AUDIO_DIR/$task" \
        --output-dir "$PROCESSED_DIR/$task" \
        --config "$CONFIG_DIR/diarization/selected.yaml"
done
