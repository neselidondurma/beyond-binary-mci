import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from beyond_binary.modeling.estimators import build_estimator
from beyond_binary.utils import load_features, load_metadata, load_yaml


def build_pipeline(model_name, params):
    pca_value = params.get("pca__n_components")
    use_pca = pca_value is not None and str(pca_value).lower() != "none"
    pca_step = ("pca", PCA(n_components=pca_value, random_state=42)) if use_pca else ("pca", "passthrough")
    pipeline = Pipeline([("scaler", StandardScaler()), pca_step, ("model", build_estimator(model_name))])
    model_params = {k: v for k, v in params.items() if use_pca or not k.startswith("pca__")}
    pipeline.set_params(**model_params)
    return pipeline


def feature_file(config_dir, feature_name):
    return load_yaml(os.path.join(config_dir, "feature_sets", f"{feature_name}.yaml"))["file"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True)
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--dev-metadata", required=True)
    parser.add_argument("--holdout-metadata", required=True)
    parser.add_argument("--dev-features", required=True)
    parser.add_argument("--holdout-features", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "coefficients").mkdir(parents=True, exist_ok=True)
    dev_meta = load_metadata(args.dev_metadata)
    ho_meta = load_metadata(args.holdout_metadata)

    summary = []
    for sel in load_yaml(args.selection)["models"]:
        target, task = sel["target"], sel["task"]
        name = f"{target}_{task}_{sel['feature']}_{sel['model']}"
        fname = feature_file(args.config_dir, sel["feature"])
        dev_feat, cols = load_features(Path(args.dev_features) / task / fname)
        ho_feat, _ = load_features(Path(args.holdout_features) / task / fname)
        train = pd.merge(dev_meta[["strat_key", "id", target]], dev_feat, on="strat_key")
        test = pd.merge(ho_meta[["strat_key", "id", target]], ho_feat, on="strat_key")
        X_train, y_train = train[cols], train[target]
        X_test, y_test = test.reindex(columns=cols, fill_value=0), test[target]

        pipeline = build_pipeline(sel["model"], sel["params"])
        pipeline.fit(X_train, y_train)

        row = {**{k: sel[k] for k in ["level", "label", "target", "task", "feature", "model", "ncv_mean", "ncv_std"]},
               "n_train": len(train), "n_holdout": len(test)}
        preds = pd.DataFrame({"id": test["id"].values, "strat_key": test["strat_key"].values, "y_true": y_test.values})
        if sel["task_type"] == "classification":
            probs = pipeline.predict_proba(X_test)[:, 1]
            preds["y_prob"] = probs
            preds["y_pred"] = pipeline.predict(X_test)
            row["holdout_bal_acc"] = balanced_accuracy_score(y_test, preds["y_pred"])
            row["holdout_auc"] = roc_auc_score(y_test, probs)
            row["holdout_score"] = row["holdout_bal_acc"]
        else:
            preds["y_pred"] = pipeline.predict(X_test)
            row["holdout_pearson_r"] = pearsonr(y_test, preds["y_pred"])[0]
            row["holdout_r2"] = r2_score(y_test, preds["y_pred"])
            row["holdout_score"] = row["holdout_pearson_r"]
        preds.to_parquet(out_dir / "predictions" / f"{name}.parquet", index=False)

        model = pipeline.named_steps["model"]
        if pipeline.named_steps["pca"] == "passthrough" and hasattr(model, "coef_"):
            coef = np.ravel(model.coef_[0] if np.ndim(model.coef_) > 1 else model.coef_)
            pd.DataFrame({"feature": cols, "coefficient": coef, "abs_coefficient": np.abs(coef)}).sort_values(
                "abs_coefficient", ascending=False
            ).to_csv(out_dir / "coefficients" / f"{name}.csv", index=False)

        summary.append(row)
        print(f"{name}: holdout={row['holdout_score']:.4f}")

    pd.DataFrame(summary).to_csv(out_dir / "holdout_summary.csv", index=False)


if __name__ == "__main__":
    main()
