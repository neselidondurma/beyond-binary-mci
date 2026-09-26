#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
for task in "${TASKS[@]}"; do
    python -m beyond_binary.features.merge --shard-dir "$SHARD_DIR/$task" --output-dir "$FEATURE_DIR/$task"
done
