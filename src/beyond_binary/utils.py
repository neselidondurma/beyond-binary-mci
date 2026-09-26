import os
from pathlib import Path

import pandas as pd
import yaml


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def shard():
    task_id = int(os.environ.get("TASK_ID", os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    num_tasks = int(os.environ.get("NUM_TASKS", os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    return task_id, num_tasks


def hf_token():
    return os.environ.get("HF_TOKEN") or None


def recording_key(name):
    parts = Path(str(name)).name.split("_")
    return f"{parts[1]}_{parts[0]}"


def load_metadata(path):
    df = pd.read_csv(path)
    if df["doa"].dtype != "int64":
        df["doa"] = df["doa"].astype(str).str.replace("-", "", regex=False).astype(int)
    df["strat_key"] = df["id"].astype(str) + "_" + df["doa"].astype(str)
    return df


ID_COLUMNS = ["file_id", "source_filename"]


def load_features(path):
    df = pd.read_parquet(path)
    id_col = "file_id" if "file_id" in df.columns else "source_filename"
    df["strat_key"] = df[id_col].map(recording_key)
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    df.columns = [str(c) for c in df.columns]
    feature_cols = [c for c in df.columns if c != "strat_key"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return df, feature_cols
