#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
python -m beyond_binary.preprocessing.grid_search \
    --wav-dir "$DIARIZATION_DIR/tuning/wav" \
    --textgrid-dir "$DIARIZATION_DIR/tuning/textgrid" \
    --config "$CONFIG_DIR/diarization/grid.yaml" \
    --output-dir "$OUTPUT_DIR/diarization/grid"
