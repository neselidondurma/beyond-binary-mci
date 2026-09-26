#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
python -m beyond_binary.preprocessing.summarize \
    --input-dir "$OUTPUT_DIR/diarization/grid" \
    --output "$OUTPUT_DIR/diarization/grid_summary.csv"
TASK_ID=0 NUM_TASKS=1 python -m beyond_binary.preprocessing.grid_search \
    --wav-dir "$DIARIZATION_DIR/validation/wav" \
    --textgrid-dir "$DIARIZATION_DIR/validation/textgrid" \
    --config "$CONFIG_DIR/diarization/selected.yaml" \
    --output-dir "$OUTPUT_DIR/diarization/validation"
python -m beyond_binary.preprocessing.summarize \
    --input-dir "$OUTPUT_DIR/diarization/validation" \
    --output "$OUTPUT_DIR/diarization/validation_summary.csv"
