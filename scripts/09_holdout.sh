#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
python -m beyond_binary.modeling.holdout \
    --selection "$RESULTS_DIR/selected_models.yaml" \
    --config-dir "$CONFIG_DIR" \
    --dev-metadata "$METADATA_DIR/development.csv" \
    --holdout-metadata "$METADATA_DIR/holdout.csv" \
    --dev-features "$FEATURE_DIR" \
    --holdout-features "$FEATURE_DIR" \
    --output-dir "$RESULTS_DIR/holdout"
