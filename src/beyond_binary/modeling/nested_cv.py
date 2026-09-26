import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _pipeline_parts(param_grid, settings):
    grid = {f"model__{k}": v for k, v in param_grid.items()}
    pca_options = settings.get("pca_components")
    if pca_options is not None:
        if not isinstance(pca_options, list):
            pca_options = [pca_options]
        grid["pca__n_components"] = pca_options
        pca_step = ("pca", PCA(random_state=42))
    else:
        pca_step = ("pca", "passthrough")
    if settings.get("scaling") == "standard":
        scaler = ColumnTransformer(
            [("num", StandardScaler(), make_column_selector(dtype_include=np.number))], remainder="passthrough"
        )
    else:
        scaler = "passthrough"
    return grid, pca_step, scaler


def run_classification(X, y, groups, model, param_grid, settings):
    y = pd.Series(np.asarray(y)) if isinstance(y, np.ndarray) else y
    groups = pd.Series(groups) if isinstance(groups, (np.ndarray, list)) else groups
    grid_params, pca_step, scaler = _pipeline_parts(param_grid, settings)
    outer_cv = StratifiedGroupKFold(n_splits=settings.get("outer", 5), shuffle=True, random_state=42)
    scoring = {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "roc_auc": "roc_auc"}
    results = []
    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pipeline = Pipeline([("scaler", scaler), pca_step, ("model", model)])
        inner_cv = StratifiedGroupKFold(n_splits=settings.get("inner", 3), shuffle=True, random_state=42 + fold)
        search = GridSearchCV(
            pipeline, grid_params, cv=inner_cv, scoring=scoring, n_jobs=-1,
            refit="balanced_accuracy", return_train_score=True,
        )
        try:
            search.fit(X_train, y_train, groups=groups.iloc[train_idx])
        except Exception as e:
            print(f"Fold {fold + 1} failed: {e}")
            continue
        cv_res = pd.DataFrame(search.cv_results_)
        best = search.best_index_
        no_pca = cv_res["param_pca__n_components"].isnull()
        pca_gain = search.best_score_ - cv_res[no_pca]["mean_test_balanced_accuracy"].max() if no_pca.any() else 0
        train_pred = search.best_estimator_.predict(X_train)
        test_pred = search.best_estimator_.predict(X_test)
        if hasattr(search.best_estimator_, "predict_proba"):
            probs = search.best_estimator_.predict_proba(X_test)
            auc = roc_auc_score(y_test, probs[:, 1]) if probs.shape[1] == 2 else roc_auc_score(y_test, probs, multi_class="ovr")
        else:
            auc = roc_auc_score(y_test, test_pred, multi_class="ovr")
        inner_val_f1 = cv_res["mean_test_f1_macro"][best]
        inner_val_bal_acc = cv_res["mean_test_balanced_accuracy"][best]
        outer_train_f1 = f1_score(y_train, train_pred, average="macro")
        outer_train_bal_acc = balanced_accuracy_score(y_train, train_pred)
        outer_test_f1 = f1_score(y_test, test_pred, average="macro")
        outer_test_bal_acc = balanced_accuracy_score(y_test, test_pred)
        results.append({
            "fold": fold + 1,
            "outer_test_f1": outer_test_f1,
            "outer_test_bal_acc": outer_test_bal_acc,
            "outer_test_auc": auc,
            "inner_val_f1": inner_val_f1,
            "outer_train_f1": outer_train_f1,
            "opt_bias_f1": inner_val_f1 - outer_test_f1,
            "gen_gap_f1": outer_train_f1 - outer_test_f1,
            "inner_train_f1": cv_res["mean_train_f1_macro"][best],
            "inner_train_bal_acc": cv_res["mean_train_balanced_accuracy"][best],
            "inner_val_bal_acc": inner_val_bal_acc,
            "outer_train_bal_acc": outer_train_bal_acc,
            "opt_bias_bal_acc": inner_val_bal_acc - outer_test_bal_acc,
            "gen_gap_bal_acc": outer_train_bal_acc - outer_test_bal_acc,
            "pca_gain": pca_gain,
            "selected_pca": search.best_params_.get("pca__n_components", "None"),
            "best_params": str(search.best_params_),
        })
        print(f"Fold {fold + 1}: bal_acc={outer_test_bal_acc:.4f} auc={auc:.4f}")
    return pd.DataFrame(results)


def run_regression(X, y, groups, model, param_grid, settings):
    y = pd.Series(y) if isinstance(y, np.ndarray) else y
    groups = pd.Series(groups) if isinstance(groups, (np.ndarray, list)) else groups
    grid_params, pca_step, scaler = _pipeline_parts(param_grid, settings)
    outer_cv = GroupKFold(n_splits=settings.get("outer", 5))
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error"}
    results = []
    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pipeline = Pipeline([("scaler", scaler), pca_step, ("model", model)])
        inner_cv = GroupKFold(n_splits=settings.get("inner", 3))
        search = GridSearchCV(
            pipeline, grid_params, cv=inner_cv, scoring=scoring, n_jobs=-1,
            refit="r2", return_train_score=True,
        )
        try:
            search.fit(X_train, y_train, groups=groups.iloc[train_idx])
        except Exception as e:
            print(f"Fold {fold + 1} failed: {e}")
            continue
        cv_res = search.cv_results_
        best = search.best_index_
        pca_values = np.array(cv_res["param_pca__n_components"])
        no_pca = np.where(pca_values == None)[0]
        pca_gain = cv_res["mean_test_r2"][best] - np.max(cv_res["mean_test_r2"][no_pca]) if len(no_pca) > 0 else 0
        train_pred = search.best_estimator_.predict(X_train)
        test_pred = search.best_estimator_.predict(X_test)
        inner_val_r2 = cv_res["mean_test_r2"][best]
        outer_train_r2 = r2_score(y_train, train_pred)
        outer_test_r2 = r2_score(y_test, test_pred)
        results.append({
            "fold": fold + 1,
            "outer_test_r2": outer_test_r2,
            "outer_test_pearson_r": pearsonr(y_test, test_pred)[0],
            "outer_test_mae": mean_absolute_error(y_test, test_pred),
            "inner_train_r2": cv_res["mean_train_r2"][best],
            "inner_val_r2": inner_val_r2,
            "outer_train_r2": outer_train_r2,
            "outer_train_mae": mean_absolute_error(y_train, train_pred),
            "optimism_bias_r2": inner_val_r2 - outer_test_r2,
            "gen_gap_r2": outer_train_r2 - outer_test_r2,
            "pca_gain": pca_gain,
            "selected_pca": str(search.best_params_.get("pca__n_components", "None")),
            "best_params": str(search.best_params_),
        })
        print(f"Fold {fold + 1}: r={results[-1]['outer_test_pearson_r']:.4f} r2={outer_test_r2:.4f}")
    return pd.DataFrame(results)
