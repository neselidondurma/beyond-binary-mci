#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export REPO_DIR="$(pwd)"

STEPS=(
    01_prepare_metadata
    02_diarization_grid_search
    03_diarization_validation
    04_preprocess_audio
    05_extract_features
    06_merge_features
    07_nested_cv
    08_select_models
    09_holdout
    10_figures_tables
)
PARALLEL_STEPS=" 02_diarization_grid_search 04_preprocess_audio 05_extract_features 07_nested_cv "
FROM="${FROM:-01}"
TO="${TO:-10}"
SCHEDULER="${SCHEDULER:-local}"
ARRAY_SIZE="${ARRAY_SIZE:-8}"
SBATCH_ARGS="${SBATCH_ARGS:-}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

previous=""
for step in "${STEPS[@]}"; do
    number="${step%%_*}"
    if [[ "$number" < "$FROM" || "$number" > "$TO" ]]; then
        continue
    fi
    if [[ "$SCHEDULER" == "slurm" ]]; then
        array=""
        if [[ "$PARALLEL_STEPS" == *" $step "* ]]; then
            array="--array=0-$((ARRAY_SIZE - 1))"
        fi
        dependency=""
        if [[ -n "$previous" ]]; then
            dependency="--dependency=afterok:$previous"
        fi
        previous=$(sbatch --parsable $SBATCH_ARGS $array $dependency \
            --job-name="$step" --output="$LOG_DIR/%x_%A_%a.out" --error="$LOG_DIR/%x_%A_%a.err" \
            "scripts/$step.sh")
        echo "Submitted $step as job $previous"
    else
        echo "Running $step"
        bash "scripts/$step.sh" 2>&1 | tee "$LOG_DIR/$step.log"
    fi
done
