import ast
from pathlib import Path

from beyond_binary.analysis.results import load_results
from beyond_binary.utils import load_yaml, save_yaml


def majority_vote_winner(df, target, metric):
    df_target = df[df["target"] == target]
    if df_target.empty:
        raise ValueError(f"No results for target {target}")
    stats = df_target.groupby(["task", "feature", "model"])[metric].agg(["mean", "std"]).reset_index()
    winner = stats.sort_values(by=["mean", "std"], ascending=[False, True]).iloc[0]
    folds = df_target[
        (df_target["task"] == winner["task"])
        & (df_target["feature"] == winner["feature"])
        & (df_target["model"] == winner["model"])
    ]
    params = folds["best_params"].value_counts().index[0]
    return {
        "task": winner["task"],
        "feature": winner["feature"],
        "model": winner["model"],
        "params": ast.literal_eval(params),
        "ncv_mean": float(winner["mean"]),
        "ncv_std": float(winner["std"]),
        "n_folds_with_params": int((folds["best_params"] == params).sum()),
    }


def select_models(selection_config, results_dir):
    cfg = load_yaml(selection_config)
    cache = {}
    selected = []
    for item in cfg["selections"]:
        if item["results"] not in cache:
            cache[item["results"]] = load_results(Path(results_dir) / item["results"])
        winner = majority_vote_winner(cache[item["results"]], item["target"], item["metric"])
        selected.append({
            "level": item["level"],
            "label": item["label"],
            "target": item["target"],
            "task_type": item["task_type"],
            "metric": item["metric"],
            **winner,
        })
    return selected


def write_selection(selected, path):
    save_yaml({"models": selected}, path)
