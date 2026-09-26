import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

CONTINUOUS = {
    "age": "Age (years)",
    "phonemfl": "Phonemic Fluency (PF)",
    "mmst": "MMSE",
    "domain_language": "Language Domain (LAN)",
    "cerad_total_score_chandler": "CERAD+ (Total)",
}
GROUPS = {0: "HC", 1: "MCI"}


def fmt(x, digits):
    return f"{x:.{digits}f}"


def describe(df, set_name):
    subjects = df.groupby("id").first()
    visits = df.groupby("id").size()
    rows = []
    for code, group in GROUPS.items():
        rec = df[df["binary_mci"] == code]
        subj = subjects[subjects["binary_mci"] == code]
        row = {"set": set_name, "group": group, "Recordings (N)": len(rec), "Subjects (N)": len(subj),
               "Sex (% Female)": f"{fmt((subj['geschlecht'] == 1).mean() * 100, 1)}%"}
        for col, name in CONTINUOUS.items():
            digits = 2 if col == "domain_language" else 1
            row[name] = f"{fmt(rec[col].mean(), digits)} ± {fmt(rec[col].std(), 1)}"
        v = visits[subj.index]
        row["Avg. Rec."] = f"{fmt(v.mean(), 1)} ± {fmt(v.std(), 1)}"
        rows.append(row)
    return rows


def compare(dev, holdout):
    rows = []
    for code, group in GROUPS.items():
        a, b = dev[dev["binary_mci"] == code], holdout[holdout["binary_mci"] == code]
        for col, name in CONTINUOUS.items():
            rows.append({"group": group, "variable": name, "test": "t-test",
                         "p": ttest_ind(a[col].dropna(), b[col].dropna(), equal_var=False).pvalue})
        table = pd.crosstab(pd.concat([a["geschlecht"], b["geschlecht"]]),
                            ["development"] * len(a) + ["holdout"] * len(b))
        rows.append({"group": group, "variable": "Sex", "test": "chi-square", "p": chi2_contingency(table)[1]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    dev = pd.read_csv(Path(args.metadata_dir) / "development.csv")
    holdout = pd.read_csv(Path(args.metadata_dir) / "holdout.csv")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(describe(dev, "Development") + describe(holdout, "Hold-out")).set_index(["set", "group"]).T
    table.to_csv(out / "table1_demographics.csv")
    tests = compare(dev, holdout)
    tests.to_csv(out / "table1_tests.csv", index=False)
    print(table.to_string())
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
