#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
python -m beyond_binary.analysis.make_figures \
    --results-dir "$RESULTS_DIR/ncv" \
    --holdout-dir "$RESULTS_DIR/holdout" \
    --output-dir "$FIGURE_DIR"
