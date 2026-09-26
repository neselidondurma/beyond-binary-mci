import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from beyond_binary.analysis import figures
from beyond_binary.analysis.results import (
    BINARY_TARGETS, DOMAIN_TARGETS, FEATURE_LABELS, GLOBAL_TARGETS, LEVEL1_TARGETS, TASK_LABELS,
    best_model_table, load_results,
)

REG_METRICS = ["outer_test_pearson_r", "outer_test_r2", "outer_test_mae"]
CLS_METRICS = ["outer_test_bal_acc", "outer_test_f1", "outer_test_auc"]


def fmt(mean, std, digits=2):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def save(fig, path, **kwargs):
    fig.savefig(path, bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"Saved {path}")


def table2(holdout_summary):
    df = pd.read_csv(holdout_summary)
    return pd.DataFrame({
        "Level - Target": df["level"] + ": " + df["label"],
        "Input Test": df["task"].map(TASK_LABELS),
        "Feature": df["feature"].map(FEATURE_LABELS),
        "Model": df["model"],
        "DEV Set": [fmt(m, s) for m, s in zip(df["ncv_mean"], df["ncv_std"])],
        "HO Set": df["holdout_score"].round(2),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--holdout-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    res = Path(args.results_dir)
    out = Path(args.output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    level1 = best_model_table(load_results(res / "level1", LEVEL1_TARGETS), REG_METRICS)
    regression = load_results(res / "regression")
    level2 = best_model_table(regression[regression["target"].isin(DOMAIN_TARGETS)], REG_METRICS)
    level3 = best_model_table(regression[regression["target"].isin(GLOBAL_TARGETS)], REG_METRICS)
    level3_bin = best_model_table(load_results(res / "classification", BINARY_TARGETS), CLS_METRICS)

    for name, table, metric in [
        ("level1", level1, "outer_test_pearson_r"),
        ("level2", level2, "outer_test_pearson_r"),
        ("level3_regression", level3, "outer_test_pearson_r"),
        ("level3_classification", level3_bin, "outer_test_bal_acc"),
    ]:
        table.to_csv(out / "tables" / f"{name}_best_models.csv", index=False)
        wide = table.assign(value=[fmt(m, s) for m, s in zip(table[f"{metric}_mean"], table[f"{metric}_std"])])
        wide.pivot_table(index=["target", "task"], columns="feature", values="value", aggfunc="first", observed=True).to_csv(
            out / "tables" / f"{name}_{metric}.csv"
        )

    save(figures.level1_heatmap(level1), out / "level1_pearson_heatmap.pdf", dpi=300)
    save(figures.level2_merged(level2), out / "level2_merged_pearson_views.pdf", dpi=300)
    dilution = figures.dilution_table(level1, level2, level3)
    dilution.to_csv(out / "tables" / "pearson_r_across_levels.csv", index=False)
    save(figures.dilution_plot(dilution), out / "pearson_r_across_levels.pdf", dpi=300)

    holdout = Path(args.holdout_dir)
    table2(holdout / "holdout_summary.csv").to_csv(out / "tables" / "table2_top_models.csv", index=False)
    coef_files = sorted(glob.glob(str(holdout / "coefficients" / "binary_mci_*.csv")))
    if coef_files:
        save(figures.feature_importance(pd.read_csv(coef_files[0])), out / "interspeech_compact.pdf", pad_inches=0.01)


if __name__ == "__main__":
    main()
