import argparse
import glob
import os

import pandas as pd

KEYS = ["hp_cutoff", "prop_decrease", "min_duration_off", "clustering_threshold", "min_cluster_size", "num_speakers", "order"]
METRICS = [f"{m}_{u}" for u in ["clinical", "strict"] for m in ["DER", "JER", "PUR", "COV", "Miss", "FA", "Conf"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(args.input_dir, "grid_search_results_*task*.csv"))], ignore_index=True)
    keys = [k for k in KEYS if df[k].notna().any()] + ["heuristic"]
    metrics = [m for m in METRICS if m in df.columns]
    summary = df.groupby(keys, dropna=False)[metrics].mean().reset_index()
    summary["n_files"] = df.groupby(keys, dropna=False).size().values
    summary = summary.sort_values(["JER_clinical", "DER_clinical"]).reset_index(drop=True)
    summary.to_csv(args.output, index=False)
    print(summary.head(10).to_string())


if __name__ == "__main__":
    main()
