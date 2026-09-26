import argparse
import itertools
import os
import warnings
from pathlib import Path

import pandas as pd
from scipy.linalg import LinAlgWarning
from sklearn.exceptions import ConvergenceWarning

from beyond_binary.modeling.estimators import build_estimator
from beyond_binary.modeling.nested_cv import run_classification, run_regression
from beyond_binary.utils import load_features, load_metadata, load_yaml, shard

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=LinAlgWarning)


def experiment_grid(cfg):
    if "pairs" in cfg:
        pairs = list(cfg["pairs"].items())
    else:
        pairs = list(itertools.product(cfg["tasks"], cfg["targets"]))
    return [(task, target, feat, model) for (task, target), feat, model in itertools.product(pairs, cfg["feature_sets"], cfg["models"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = run_classification if cfg["task_type"] == "classification" else run_regression
    settings = {k: cfg.get(k) for k in ["outer", "inner", "scaling", "pca_components"]}

    experiments = experiment_grid(cfg)
    task_id, num_tasks = shard()
    mine = [e for i, e in enumerate(experiments) if i % num_tasks == task_id]
    print(f"Shard {task_id}/{num_tasks}: {len(mine)} of {len(experiments)} experiments")

    metadata = load_metadata(args.metadata)
    for task, target, feat_name, model_name in mine:
        feat_cfg = load_yaml(os.path.join(args.config_dir, "feature_sets", f"{feat_name}.yaml"))
        model_cfg = load_yaml(os.path.join(args.config_dir, "models", f"{model_name}.yaml"))
        res_path = out_dir / f"{task}_{target}_{feat_cfg['name']}_{model_cfg['name']}.csv"
        if res_path.exists():
            print(f"Skipping existing {res_path.name}")
            continue
        if metadata[target].nunique() < 2:
            print(f"Skipping {target}: constant target")
            continue
        print(f"Running {task} | {target} | {feat_cfg['name']} | {model_cfg['name']}")
        features, feature_cols = load_features(Path(args.features_dir) / task / feat_cfg["file"])
        merged = pd.merge(metadata[["strat_key", "id", target]], features, on="strat_key", how="inner")
        res = runner(
            merged[feature_cols], merged[target], merged["id"],
            build_estimator(model_cfg["name"]), model_cfg["params"], settings,
        )
        if res.empty:
            continue
        res.insert(1, "task", task)
        res.insert(2, "target", target)
        res.insert(3, "feature", feat_cfg["name"])
        res.insert(4, "model", model_cfg["name"])
        res.to_csv(res_path, index=False)
        print(f"Saved {res_path}")


if __name__ == "__main__":
    main()
