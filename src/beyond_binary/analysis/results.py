import glob
import os

import pandas as pd

TASK_LABELS = {
    "MiniMentalStatus": "MMSE",
    "RecognizeWordList": "RW",
    "BostonNamingTest": "BNT",
    "RecallWordList": "RL",
    "VerbalFluency": "VF",
    "PhonematicFluency": "PF",
}
TASK_ORDER = list(TASK_LABELS.values())

FEATURE_LABELS = {
    "egemaps_voice_quality": "EG V-Qual",
    "egemaps_prosody": "EG Prosody",
    "egemaps_all": "EG All",
    "wav2vec2": "W2V2",
    "hubert": "HuBERT",
}
FEATURE_ORDER = list(FEATURE_LABELS.values())

MODEL_LABELS = {
    "Ridge": "Ri",
    "SVR": "SVR",
    "XGBRegressor": "XG",
    "LogReg": "LogReg",
    "SVM": "SVM",
    "XGBoost": "XG",
}

LEVEL1_TARGETS = {
    "mmst": "MMSE",
    "wl_erkennen_ja": "RW",
    "boston": "BNT",
    "wl_abruf": "RL",
    "semanfl": "VF",
    "phonemfl": "PF",
}
DOMAIN_TARGETS = {
    "domain_language": "LAN",
    "domain_memory": "MEM",
    "domain_executive": "EXE",
    "domain_visuospatial": "VIS",
}
DOMAIN_ORDER = ["LAN", "MEM", "EXE", "VIS"]
GLOBAL_TARGETS = {"cerad_total_score_chandler": "CERAD"}
BINARY_TARGETS = {
    "binary_mci": "MCI Binary",
    "cerad_total_score_chandler_binary_clinical": "CERAD Binary",
}
TARGET_LABELS = {**LEVEL1_TARGETS, **DOMAIN_TARGETS, **GLOBAL_TARGETS, **BINARY_TARGETS}


def load_results(directory, targets=None):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(directory, "*.csv")))]
    if not frames:
        raise FileNotFoundError(f"No result files in {directory}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["fold"].astype(str).str.isdigit()].copy()
    df["fold"] = df["fold"].astype(int)
    if targets is not None:
        df = df[df["target"].isin(targets)].copy()
    return df


def label(df):
    df = df.copy()
    df["task_label"] = df["task"].map(TASK_LABELS)
    df["feature_label"] = df["feature"].map(FEATURE_LABELS)
    df["model_label"] = df["model"].map(MODEL_LABELS)
    df["target_label"] = df["target"].map(TARGET_LABELS)
    return df


def best_model_table(df, metrics):
    df = label(df)
    agg = {}
    for m in metrics:
        agg[f"{m}_mean"] = (m, "mean")
        agg[f"{m}_std"] = (m, "std")
    table = df.groupby(["task_label", "feature_label", "model_label", "target_label"]).agg(**agg).reset_index()
    table["task_label"] = pd.Categorical(table["task_label"], categories=TASK_ORDER, ordered=True)
    table["feature_label"] = pd.Categorical(table["feature_label"], categories=FEATURE_ORDER, ordered=True)
    table = table.sort_values(["task_label", "feature_label", "model_label", "target_label"])
    value_cols = [c for c in table.columns if c.endswith("_mean") or c.endswith("_std")]
    table[value_cols] = table[value_cols].round(2)
    primary_mean, primary_std = f"{metrics[0]}_mean", f"{metrics[0]}_std"
    best = (
        table.sort_values(
            ["task_label", "feature_label", "target_label", primary_mean, primary_std],
            ascending=[True, True, True, False, True],
        )
        .groupby(["task_label", "feature_label", "target_label"], observed=True)
        .head(1)
        .reset_index(drop=True)
    )
    return best.rename(columns={"task_label": "task", "feature_label": "feature", "model_label": "model", "target_label": "target"})


def pivot(best, metric, target=None):
    sub = best if target is None else best[best["target"] == target]
    return (
        sub.pivot_table(index=["target", "task"], columns="feature", values=[f"{metric}_mean", f"{metric}_std"], observed=True)
        .reindex(columns=FEATURE_ORDER, level=1)
    )
