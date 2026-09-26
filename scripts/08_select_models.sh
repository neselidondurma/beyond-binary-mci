#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
export REPO_DIR="$ROOT"
export RESULTS_DIR="$RESULTS_DIR/ncv"
export SELECTION_CONFIG="$CONFIG_DIR/selection.yaml"
export SELECTED_MODELS="$OUTPUT_DIR/results/selected_models.yaml"
jupyter nbconvert --to notebook --execute --inplace "$ROOT/notebooks/select_models.ipynb"
