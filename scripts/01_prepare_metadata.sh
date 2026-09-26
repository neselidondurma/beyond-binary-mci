#!/usr/bin/env bash
source "${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/common.sh"
python -m beyond_binary.data.prepare --registry "$REGISTRY" --qc-keys "$QC_KEYS" --output-dir "$METADATA_DIR"
python -m beyond_binary.data.table1 --metadata-dir "$METADATA_DIR" --output-dir "$FIGURE_DIR/tables"
