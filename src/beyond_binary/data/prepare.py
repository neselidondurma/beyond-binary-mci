import argparse
import io
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_SCORES = [
    "mci_form_1k5sd", "cerad_total_score_chandler", "phonemfl", "memory_domain", "boston", "mmst",
    "semanfl", "wl_erkennen_ja", "wl_erkennennein", "wl_abruf",
]
TIME_POINTS = ["fu5", "fu6", "fu5_plus", "coro"]
KEEP_STATUS = ["Stable HC", "Stable MCI", "Progressor"]
OUTPUT_COLUMNS = [
    "id", "doa", "redcap_event_name", "age", "geschlecht", "ausb", "mci_form_1k5sd", "binary_mci",
    "Status_Refined", "Status_Binary", "total_visits", "days_since_first_audio", "months_since_first_audio",
    "total_audio_range_months", "semanfl", "boston", "mmst", "phonemfl", "wl_abruf", "wl_erkennen_ja",
    "wl_erkennennein", "fig_abr", "fig_abz", "trail_a", "trail_b", "trail_b_geteilt_durch_a", "trail_b_minus_a",
    "cerad_total_score_chandler",
]
FIXED_MAX = {"boston": 15, "wl_abruf": 10, "wl_erkennen_ja": 10, "fig_abr": 11, "fig_abz": 11}
OPEN_ENDED = ["semanfl", "phonemfl"]
TIMED = ["trail_a", "trail_b", "trail_b_geteilt_durch_a", "trail_b_minus_a"]
DOMAINS = {
    "domain_memory": ["fig_abr_scaled", "wl_abruf_scaled"],
    "domain_language": ["semanfl_scaled", "boston_scaled", "phonemfl_scaled"],
    "domain_executive": ["trail_b_scaled", "trail_a_scaled", "trail_b_geteilt_durch_a_scaled", "trail_b_minus_a_scaled"],
    "domain_visuospatial": ["fig_abz_scaled"],
}


def map_trajectory(path):
    if all(v == 0 for v in path):
        return "Stable HC"
    if all(v == 1 for v in path):
        return "Stable MCI"
    if path[0] == 0 and path[-1] == 1:
        return "Progressor"
    if path[0] == 1 and path[-1] == 0:
        return "Reverter"
    return "Fluctuator"


def subject_trajectories(df):
    subjects = df.sort_values(["id", "months_since_first_audio"]).groupby("id").agg(
        {"binary_mci": lambda x: list(x.astype(int))}
    ).reset_index()
    subjects["Status_Refined"] = subjects["binary_mci"].apply(map_trajectory)
    subjects["total_visits"] = subjects["binary_mci"].apply(len)
    return subjects.drop(columns=["binary_mci"])


def add_session_keys(df):
    df = df.dropna(subset=["id", "doa"])
    dates = pd.to_datetime(df["doa"], errors="coerce").dt.strftime("%Y%m%d")
    df["strat_key"] = df["id"].astype(str) + "_" + dates
    df = df.dropna(subset=["strat_key"])
    return df[~df["strat_key"].str.contains("nan", na=False)]


def add_audio_baseline(df):
    df["doa"] = pd.to_datetime(df["doa"])
    baseline = df.groupby("id")["doa"].min().rename("audio_baseline_date").reset_index()
    df = df.merge(baseline, on="id")
    df["days_since_first_audio"] = (df["doa"] - df["audio_baseline_date"]).dt.days
    df["months_since_first_audio"] = df["days_since_first_audio"] / 30.44
    span = df.groupby("id")["months_since_first_audio"].max().rename("total_audio_range_months").reset_index()
    return df.merge(span, on="id")


def apply_exclusions(df, qc_keys):
    native = df[df["sprache_muttersprache_deutsch_jn"] == 1]["id"].unique()
    df = df[df["id"].isin(native)]
    df = df[df["redcap_event_name"].isin(TIME_POINTS)]
    for col in REQUIRED_SCORES:
        df = df.dropna(subset=[col])
        df = df[df[col] != 999]
    df = df[df["trail_a_korrekt_durchgefuehrt"] == 1]
    df = df[df["trail_b_korrekt_durchgefuehrt"] == 1]
    df = df[~(df["untersuchungsort"] == 0)]
    df = df[df["untersuchungsort"].isin([9.0, 7.0])]
    df = df[df["moca_sprachaufnahmen_jn"] == 1]
    df = df[df["moca_app_abgestuerzt_jn"] == 0]
    df = df.copy()
    df["binary_mci"] = df["mci_form_1k5sd"].apply(lambda x: 1 if x in [1, 2, 3, 4] else 0)
    df = add_session_keys(df)
    df = add_audio_baseline(df)
    subjects = subject_trajectories(df)
    df = df[df["id"].isin(subjects[subjects["Status_Refined"].isin(KEEP_STATUS)]["id"])]
    df = df[df["strat_key"].isin(qc_keys)].copy()
    return pd.merge(df, subjects, how="left", on="id")


def split_subjects(df, test_size=0.2, random_state=5):
    subjects = df.sort_values(["id", "age"]).drop_duplicates("id").copy()
    age_bin = pd.qcut(subjects["age"].rank(method="first"), q=2, labels=["Younger", "Older"])
    dur_bin = pd.qcut(subjects["months_since_first_audio"].rank(method="first"), q=2, labels=["ShortFollowup", "LongFollowup"])
    edu_bin = pd.qcut(subjects["ausb"].rank(method="first"), q=2, labels=["ShortEdu", "LongEdu"])
    strata = (
        subjects["Status_Refined"].astype(str) + "_" + subjects["geschlecht"].astype(str) + "_"
        + age_bin.astype(str) + "_" + dur_bin.astype(str) + "_" + edu_bin.astype(str)
    )
    counts = strata.value_counts()
    rare = counts[counts < 2].index
    if len(rare) > 0:
        strata[strata.isin(rare)] = counts.idxmax()
    train_ids, holdout_ids = train_test_split(subjects["id"], test_size=test_size, random_state=random_state, stratify=strata)
    df = df.copy()
    df["Status_Binary"] = df["Status_Refined"].apply(lambda x: "Stable" if "Stable" in str(x) else "Converter")
    return df[df["id"].isin(train_ids)].copy(), df[df["id"].isin(holdout_ids)].copy()


def add_domain_scores(train, holdout):
    train, holdout = train.copy(), holdout.copy()
    scaled = []
    for col, max_value in FIXED_MAX.items():
        for d in (train, holdout):
            d[f"{col}_scaled"] = d[col] / max_value
        scaled.append(f"{col}_scaled")
    for col in OPEN_ENDED:
        p95 = train[col].quantile(0.95)
        for d in (train, holdout):
            d[f"{col}_scaled"] = d[col] / p95
        scaled.append(f"{col}_scaled")
    for col in TIMED:
        p05, p95 = train[col].quantile(0.05), train[col].quantile(0.95)
        for d in (train, holdout):
            d[f"{col}_scaled"] = (p95 - d[col]) / (p95 - p05)
        scaled.append(f"{col}_scaled")
    for d in (train, holdout):
        d[scaled] = d[scaled].clip(0, 1)
        for name, cols in DOMAINS.items():
            d[name] = d[cols].mean(axis=1)
        d["cerad_total_score_chandler_binary_clinical"] = d["cerad_total_score_chandler"].apply(lambda x: 0 if x >= 85.1 else 1)
    return train, holdout


def roundtrip(df):
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--qc-keys", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    registry = pd.read_excel(args.registry)
    qc_keys = pd.read_csv(args.qc_keys)["strat_key"].unique()
    cohort = apply_exclusions(registry, qc_keys)
    train, holdout = split_subjects(cohort)
    train, holdout = add_domain_scores(roundtrip(train[OUTPUT_COLUMNS]), roundtrip(holdout[OUTPUT_COLUMNS]))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "development.csv", index=False)
    holdout.to_csv(out / "holdout.csv", index=False)
    print(f"Sessions: {len(cohort)} | participants: {cohort['id'].nunique()}")
    print(f"Development: {len(train)} recordings / {train['id'].nunique()} participants")
    print(f"Hold-out: {len(holdout)} recordings / {holdout['id'].nunique()} participants")


if __name__ == "__main__":
    main()
