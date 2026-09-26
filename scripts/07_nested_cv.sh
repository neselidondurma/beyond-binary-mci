#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
for experiment in level1 regression classification; do
    python -m beyond_binary.modeling.run_ncv \
        --config "$CONFIG_DIR/ncv/$experiment.yaml" \
        --config-dir "$CONFIG_DIR" \
        --metadata "$METADATA_DIR/development.csv" \
        --features-dir "$FEATURE_DIR" \
        --output-dir "$RESULTS_DIR/ncv/$experiment"
done
