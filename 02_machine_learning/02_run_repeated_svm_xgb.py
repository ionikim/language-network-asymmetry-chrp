"""02_run_repeated_svm_xgb.py — Repeated Stratified 10x10 Nested CV for RBF SVM & XGBoost.

Evaluates 32_AllNonDup across M1 and M1-res using identical outer/inner CV splits as
01_run_repeated_lr.py, saving comparison_32_svm_xgb.csv and mean_oof_32_svm_xgb.csv.
"""
from __future__ import annotations

import sys
import time
from itertools import product

from ml_config import (
    CONFOUND_COLS,
    DEFAULT_N_JOBS,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_REPEATS,
    SEED_MAIN,
    SENSITIVITY_32_COLS,
    XGB_COMPAT_DIR,
    pin_blas_threads,
    resolve_output_dir,
)

pin_blas_threads()
if XGB_COMPAT_DIR.exists():
    sys.path.insert(0, str(XGB_COMPAT_DIR))

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from ml_core import compute_chrp_sips_associations, preprocess_fold
from ml_data_loader import extract_finite_matrix, load_full_dataset, split_hc_chrp_and_fep

SVM_GRID = list(product([0.5, 1.0, 5.0, 10.0, 50.0], ["scale", 0.01, 0.05, 0.1]))
XGB_GRID = list(product([2, 3], [1.0, 10.0], [25, 50]))


def fit_and_score_model(
    model_name: str,
    params: tuple,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Fit one RBF SVM or XGBoost candidate and return continuous test scores."""
    if model_name == "RBF_SVM":
        c_value, gamma = params
        clf = SVC(kernel="rbf", C=c_value, gamma=gamma, class_weight="balanced", probability=False)
        clf.fit(X_train, y_train)
        return clf.decision_function(X_test)

    if model_name == "XGBoost":
        max_depth, reg_lambda, n_estimators = params
        n_positive = float(np.sum(y_train == 1))
        n_negative = float(len(y_train) - n_positive)
        clf = xgb.XGBClassifier(
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            n_estimators=n_estimators,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.7,
            learning_rate=0.10,
            scale_pos_weight=n_negative / n_positive,
            eval_metric="logloss",
            n_jobs=1,
            random_state=SEED_MAIN,
            verbosity=0,
        )
        clf.fit(X_train, y_train)
        return clf.predict_proba(X_test)[:, 1]

    raise ValueError(f"Unsupported model: {model_name!r}")


def run_one_model_repeat(
    repeat_idx: int,
    model_name: str,
    block: str,
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Run one 10-fold outer CV repeat with inner 5-fold grid tuning."""
    n_samples = len(y_labels)
    oof_scores = np.empty(n_samples, dtype=float)
    param_grid = SVM_GRID if model_name == "RBF_SVM" else XGB_GRID
    decision_threshold = 0.0 if model_name == "RBF_SVM" else 0.5

    outer_cv = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED_MAIN + repeat_idx)
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(n_samples), y_labels)):
        inner_cv = StratifiedKFold(
            n_splits=N_INNER_FOLDS, shuffle=True, random_state=1000 + repeat_idx * 100 + fold_idx
        )
        inner_folds = [
            (
                *preprocess_fold(block, brain_features, confounds, train_idx[rel_tr], train_idx[rel_val]),
                y_labels[train_idx[rel_tr]],
                y_labels[train_idx[rel_val]],
            )
            for rel_tr, rel_val in inner_cv.split(train_idx, y_labels[train_idx])
        ]

        best_auc = -1.0
        best_params = param_grid[0]
        for params in param_grid:
            fold_aucs = [
                roc_auc_score(y_in_val, fit_and_score_model(model_name, params, X_in_tr, y_in_tr, X_in_val))
                for X_in_tr, X_in_val, y_in_tr, y_in_val in inner_folds
            ]
            mean_auc = float(np.mean(fold_aucs))
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_params = params

        X_train, X_test = preprocess_fold(block, brain_features, confounds, train_idx, test_idx)
        oof_scores[test_idx] = fit_and_score_model(model_name, best_params, X_train, y_labels[train_idx], X_test)

    repeat_auc = float(roc_auc_score(y_labels, oof_scores))
    repeat_bacc = float(balanced_accuracy_score(y_labels, (oof_scores >= decision_threshold).astype(int)))
    return oof_scores, repeat_auc, repeat_bacc


def main() -> None:
    out_dir = resolve_output_dir()
    full_df = load_full_dataset()
    main_df, y_labels, _ = split_hc_chrp_and_fep(full_df)
    confounds = extract_finite_matrix(main_df, CONFOUND_COLS, "confounds")
    brain_32 = extract_finite_matrix(main_df, SENSITIVITY_32_COLS, "32_AllNonDup")

    chrp_mask = y_labels == 1
    chrp_df = main_df.loc[chrp_mask].reset_index(drop=True)
    chrp_confounds = confounds[chrp_mask]

    summary_rows: list[dict[str, object]] = []
    oof_table = pd.DataFrame({
        "subject": main_df["subject"],
        "group_label": main_df["group_label"],
        "y": y_labels,
    })

    for model_name in ("RBF_SVM", "XGBoost"):
        decision_threshold = 0.0 if model_name == "RBF_SVM" else 0.5
        for block in ("M1", "M1-res"):
            t0 = time.time()
            repeat_outputs = Parallel(n_jobs=DEFAULT_N_JOBS)(
                delayed(run_one_model_repeat)(repeat_idx, model_name, block, brain_32, confounds, y_labels)
                for repeat_idx in range(N_REPEATS)
            )
            elapsed_sec = time.time() - t0
            oof_matrix = np.vstack([item[0] for item in repeat_outputs])
            repeat_aucs = np.array([item[1] for item in repeat_outputs], dtype=float)
            repeat_baccs = np.array([item[2] for item in repeat_outputs], dtype=float)
            mean_oof = oof_matrix.mean(axis=0)

            sips = compute_chrp_sips_associations(mean_oof[chrp_mask], chrp_df, chrp_confounds)

            oof_table[f"32_{model_name}_{block}"] = mean_oof
            summary_rows.append({
                "feature_set": "32_AllNonDup",
                "model": model_name,
                "block": block,
                "repeat_auc_mean": float(repeat_aucs.mean()),
                "repeat_auc_sd": float(repeat_aucs.std(ddof=1)),
                "mean_oof_auc": float(roc_auc_score(y_labels, mean_oof)),
                "repeat_bacc_mean": float(repeat_baccs.mean()),
                "repeat_bacc_sd": float(repeat_baccs.std(ddof=1)),
                "mean_oof_bacc": float(balanced_accuracy_score(y_labels, (mean_oof >= decision_threshold).astype(int))),
                "sips_p_partial_rho": sips["SIPS_P_total"][0],
                "sips_p_partial_p": sips["SIPS_P_total"][1],
                "sips_n_partial_rho": sips["SIPS_N_total"][0],
                "sips_n_partial_p": sips["SIPS_N_total"][1],
                "elapsed_sec": round(elapsed_sec, 1),
            })
            print(
                f"{model_name:<10} {block:<7} RepAUC={repeat_aucs.mean():.3f}±{repeat_aucs.std(ddof=1):.3f} "
                f"MeanOOF={roc_auc_score(y_labels, mean_oof):.3f} ({elapsed_sec:.1f}s)"
            )

    pd.DataFrame(summary_rows).to_csv(out_dir / "comparison_32_svm_xgb.csv", index=False)
    oof_table.to_csv(out_dir / "mean_oof_32_svm_xgb.csv", index=False)
    print(f"\nSaved SVM & XGBoost outputs to {out_dir}")


if __name__ == "__main__":
    main()
