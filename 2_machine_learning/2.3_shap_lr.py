"""Step 2.3: Leak-free Out-of-Fold Interventional LinearSHAP for Primary M1-res L2 LR (Nested LOOCV).

Uses pre-selected per-fold hyperparameters from final/tables/ml_loocv32/parameters_all.csv
and verifies exact OOF decision-score parity and SHAP additivity (< 1e-6) on every subject.

Outputs (under final/tables/ml_loocv32/):
    - oof_shap_lr.csv
    - oof_X_m1res_z.csv
    - shap_lr_loocv32_summary.csv

Usage:
    python 2_machine_learning/2.3_shap_lr.py
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from config import (
    CONFOUND_COLS,
    METRIC_LABELS,
    ML_OUT_DIR,
    MODULE_LABELS,
    SENSITIVITY_32_COLS,
    pretty_feature_name,
)
from data_loader import load_full_dataset, split_hc_chrp_and_fep
from ml_core import preprocess_m1res


def main() -> None:
    main_df, y_labels, _ = split_hc_chrp_and_fep(load_full_dataset())
    brain_features = main_df[SENSITIVITY_32_COLS].to_numpy(dtype=float)  # (187, 32)
    confounds = main_df[CONFOUND_COLS].to_numpy(dtype=float)             # (187, 4)
    n_samples, n_features = brain_features.shape

    oof_df = pd.read_csv(ML_OUT_DIR / "oof_all.csv")
    param_df = pd.read_csv(ML_OUT_DIR / "parameters_all.csv")
    if not np.array_equal(oof_df["y"].to_numpy(int), y_labels):
        raise ValueError("Target label mismatch between dataset and oof_all.csv.")

    shap_oof = np.zeros((n_samples, n_features), dtype=float)
    X_oof_scaled = np.zeros((n_samples, n_features), dtype=float)
    fold_coefs = np.zeros((n_samples, n_features), dtype=float)
    fold_top10_counts = np.zeros(n_features, dtype=int)
    max_score_diff = 0.0
    max_additivity_err = 0.0

    for subject_idx in range(n_samples):
        train_idx = np.delete(np.arange(n_samples), subject_idx)
        test_idx = np.array([subject_idx])
        X_train, X_test = preprocess_m1res(brain_features, confounds, train_idx, test_idx)
        X_oof_scaled[subject_idx] = X_test[0]

        best_c = float(ast.literal_eval(str(param_df.loc[subject_idx, "M1-res_LR"])))
        clf = LogisticRegression(
            C=best_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7
        )
        clf.fit(X_train, y_labels[train_idx])
        score_test = float(clf.decision_function(X_test)[0])
        max_score_diff = max(max_score_diff, abs(score_test - float(oof_df.loc[subject_idx, "M1-res_LR"])))

        # Exact analytical interventional LinearSHAP:
        # phi_j = w_j * (x_test_j - mean(X_train_j))  [zero subsampling variance]
        weights = clf.coef_.reshape(-1)
        train_mean = X_train.mean(axis=0)
        shap_values = weights * (X_test[0] - train_mean)
        expected_value = float(clf.intercept_[0] + np.dot(weights, train_mean))
        max_additivity_err = max(max_additivity_err, abs((expected_value + shap_values.sum()) - score_test))

        shap_oof[subject_idx] = shap_values
        fold_coefs[subject_idx] = weights
        fold_imp = np.mean(np.abs((X_train - train_mean) * weights), axis=0)
        fold_top10_counts[np.argsort(fold_imp)[-10:]] += 1

    if max_score_diff >= 1e-6:
        raise ValueError(f"OOF score mismatch: {max_score_diff:.2e}")
    if max_additivity_err >= 1e-6:
        raise ValueError(f"SHAP additivity error: {max_additivity_err:.2e}")

    # Save subject-level OOF SHAP and Z-scored residualized features
    df_shap = pd.DataFrame(shap_oof, columns=SENSITIVITY_32_COLS)
    df_shap.insert(0, "subject", main_df["subject"].values)
    df_shap.insert(1, "y", y_labels)
    df_shap.to_csv(ML_OUT_DIR / "oof_shap_lr.csv", index=False)

    df_x = pd.DataFrame(X_oof_scaled, columns=SENSITIVITY_32_COLS)
    df_x.insert(0, "subject", main_df["subject"].values)
    df_x.insert(1, "y", y_labels)
    df_x.to_csv(ML_OUT_DIR / "oof_X_m1res_z.csv", index=False)

    # Global importance summary (shared schema consumed by 2.4_figures_4_5.py)
    mean_abs_shap = np.mean(np.abs(shap_oof), axis=0)
    rel_pct = 100.0 * mean_abs_shap / mean_abs_shap.sum()
    mean_coef = fold_coefs.mean(axis=0)
    pct_neg_folds = np.mean(fold_coefs < 0, axis=0) * 100.0
    direction_str = np.where(mean_coef < 0, "Lower L−R → CHR-P", "Higher L−R → CHR-P")
    dir_consistency = np.where(mean_coef < 0, pct_neg_folds, 100.0 - pct_neg_folds)

    summary_rows = []
    for feat_idx, col in enumerate(SENSITIVITY_32_COLS):
        metric_key, module_key, _ = col.split("__")
        rho, _ = stats.spearmanr(X_oof_scaled[:, feat_idx], shap_oof[:, feat_idx])
        summary_rows.append({
            "feature": col,
            "label": pretty_feature_name(col).replace(" (L-R)", ""),
            "module": MODULE_LABELS.get(module_key, module_key),
            "metric": METRIC_LABELS.get(metric_key, metric_key),
            "mean_abs_shap": float(mean_abs_shap[feat_idx]),
            "rel_pct": float(rel_pct[feat_idx]),
            "mean_coef": float(mean_coef[feat_idx]),
            "direction": str(direction_str[feat_idx]),
            "dir_consistency_pct": float(dir_consistency[feat_idx]),
            "top10_freq_pct": float(100.0 * fold_top10_counts[feat_idx] / n_samples),
            "direction_rho_x_shap": float(rho),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary_df.insert(0, "rank", np.arange(1, len(summary_df) + 1))
    summary_df.to_csv(ML_OUT_DIR / "shap_lr_loocv32_summary.csv", index=False)

    print(f"Verified OOF max_score_diff={max_score_diff:.2e}, max_additivity_err={max_additivity_err:.2e}")
    print("\nTop 10 Features by OOF Mean |SHAP| (M1-res L2 LR, 32-feature Nested LOOCV):")
    print(summary_df.head(10)[
        ["rank", "label", "mean_abs_shap", "rel_pct", "top10_freq_pct", "direction"]
    ].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
