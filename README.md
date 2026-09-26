# Beyond Binary: Speech Representations Across the Cognitive Score Hierarchy

Code for the Interspeech paper *"Beyond Binary: Speech Representations Across the Cognitive Score Hierarchy"*.
It predicts task-level (Level 1), domain-level (Level 2) and global (Level 3) cognitive scores from
speech recorded during the MMSE and five CERAD+ tasks, comparing eGeMAPS features with wav2vec 2.0 and
HuBERT embeddings.

The recordings and clinical data (TREND study) cannot be shared publicly. This repository contains the complete
analysis code, so that the pipeline can be rerun on the original data or adapted to other cohorts.

## Pipeline

| Step | Script | Paper |
|------|--------|-------|
| 01 | `scripts/01_prepare_metadata.sh` | Sec. 2.1: exclusion criteria, subject-disjoint development/hold-out split (80/20), domain scores, Table 1 |
| 02 | `scripts/02_diarization_grid_search.sh` | Sec. 2.2: preprocessing and diarization grid search on the tuning split (DER, JER, purity, coverage; 250 ms collar) |
| 03 | `scripts/03_diarization_validation.sh` | Sec. 2.2: grid summary and evaluation of the selected configuration on the validation split |
| 04 | `scripts/04_preprocess_audio.sh` | Sec. 2.2: high-pass filter, spectral gating, loudness normalisation, diarization; *Prosody-Preserved* and *Concatenated* streams |
| 05 | `scripts/05_extract_features.sh` | Sec. 2.3: eGeMAPS (prosody, voice quality, all), wav2vec 2.0 and HuBERT (last layer, mean pooled) |
| 06 | `scripts/06_merge_features.sh` | Collects per-recording features into one table per task and feature set |
| 07 | `scripts/07_nested_cv.sh` | Sec. 2.4: 5x3 subject-disjoint nested cross-validation (Level 1, Level 2/3 regression, Level 3 classification) |
| 08 | `scripts/08_select_models.sh` | Sec. 2.4: best model per target, hyperparameters by majority vote across outer folds (`notebooks/select_models.ipynb`) |
| 09 | `scripts/09_holdout.sh` | Sec. 3.4: retraining on the development set, evaluation on the hold-out set, SVM coefficients |
| 10 | `scripts/10_figures_tables.sh` | Figures 2-5 and Table 2 |

`run_all.sh` runs all steps in order.

## Installation

```bash
conda create -n beyond-binary python=3.11
conda activate beyond-binary
pip install -r requirements.txt
```

The diarization model `pyannote/speaker-diarization-3.1` is gated on Hugging Face. Accept its terms and export a token:

```bash
export HF_TOKEN=<your token>
```

## Input data

All paths can be set through environment variables (defaults in brackets).

| Variable | Content |
|----------|---------|
| `DATA_DIR` (`data/`) | Root of the input data |
| `REGISTRY` (`$DATA_DIR/registry.xlsx`) | Clinical registry export, one row per participant and visit |
| `QC_KEYS` (`$DATA_DIR/qc_passed_sessions.csv`) | Sessions that passed acoustic quality control in all six tasks (column `strat_key`, `<id>_<YYYYMMDD>`) |
| `AUDIO_DIR` (`$DATA_DIR/audio/`) | Raw recordings, `<Task>/<YYYYMMDD>_<id>_CERAD_<Task>_*.wav` |
| `DIARIZATION_DIR` (`$DATA_DIR/diarization_reference/`) | Manually annotated recordings, `{tuning,validation}/{wav,textgrid}/` |
| `OUTPUT_DIR` (`outputs/`) | All generated files |

Task folder names: `MiniMentalStatus`, `RecognizeWordList`, `BostonNamingTest`, `RecallWordList`, `VerbalFluency`,
`PhonematicFluency`. Acoustic quality control (duration, RMS energy, clipping, SNR) is performed upstream and is not part of this
repository.

## Running

Locally, all steps in sequence:

```bash
./run_all.sh
```

A range of steps:

```bash
FROM=07 TO=10 ./run_all.sh
```

On a SLURM cluster, each step is submitted as a job that depends on the previous one. Steps 02, 04, 05 and 07 run as job arrays
and split their work across `ARRAY_SIZE` tasks:

```bash
SCHEDULER=slurm ARRAY_SIZE=8 SBATCH_ARGS="--partition=<partition> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=24:00:00" ./run_all.sh
```

Any single step can also be run on its own, e.g. `bash scripts/07_nested_cv.sh`. Steps skip experiments whose outputs already exist.

## Configuration

| File | Content |
|------|---------|
| `config/diarization/grid.yaml` | Preprocessing and diarization search space |
| `config/diarization/selected.yaml` | Configuration used for all recordings |
| `config/extraction.yaml` | Feature extraction settings and SSL checkpoints |
| `config/feature_sets/*.yaml` | Feature sets used in the models |
| `config/models/*.yaml` | Estimators and hyperparameter grids |
| `config/ncv/*.yaml` | Tasks, targets, feature sets and models per experiment |
| `config/selection.yaml` | Targets carried forward to the hold-out evaluation |
| `config/selected_models.yaml` | Majority-vote configurations reported in the paper |

## Outputs

| File | Paper |
|------|-------|
| `outputs/figures/tables/table1_demographics.csv`, `table1_tests.csv` | Table 1 |
| `outputs/figures/level1_pearson_heatmap.pdf` | Figure 2 |
| `outputs/figures/level2_merged_pearson_views.pdf` | Figure 3 |
| `outputs/figures/pearson_r_across_levels.pdf` | Figure 4 |
| `outputs/figures/interspeech_compact.pdf` | Figure 5 |
| `outputs/figures/tables/table2_top_models.csv` | Table 2 |
| `outputs/results/selected_models.yaml` | Hold-out model configurations |
| `outputs/results/ncv/` | Fold-level nested cross-validation results |
| `outputs/results/holdout/` | Hold-out metrics, predictions and SVM coefficients |

## License

MIT, see `LICENSE`.
