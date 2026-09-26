#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
for task in "${TASKS[@]}"; do
    python -m beyond_binary.features.extract \
        --input-dir "$PROCESSED_DIR/$task" \
        --output-dir "$SHARD_DIR/$task" \
        --config "$CONFIG_DIR/extraction.yaml"
done
