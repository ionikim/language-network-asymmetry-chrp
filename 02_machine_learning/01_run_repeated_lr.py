"""01_run_repeated_lr.py — Repeated Stratified 10-Fold x 10-Repeat Nested CV (L2 LR).

Compares feature sets (32_AllNonDup, 26_MultiScale, 20_Lv1_Only) x blocks (M1, M1-res)
and saves comparison_summary.csv + mean_oof_probabilities.csv to the resolved output directory.
"""
from __future__ import annotations

from ml_config import (
    CONFOUND_COLS,
    DEFAULT_N_JOBS,
    FEATURE_SET_SPECS,
    N_OUTER_FOLDS,
    N_REPEATS,
    SEED_MAIN,
    pin_blas_threads,
    resolve_output_dir,
)

pin_blas_threads()

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ml_core import compute_chrp_sips_associations, preprocess_fold, select_best_c
from ml_data_loader import extract_finite_matrix, load_full_dataset, split_hc_chrp_and_fep


def run_one_lr_repeat(
    repeat_idx: int,
    block: str,
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
) -> tuple[np.ndarray, float, float, list[float]]:
    """Run one 10-fold outer CV repeat with inner 5-fold C tuning."""
    n_samples = len(y_labels)
    oof_probs = np.empty(n_samples, dtype=float)
    chosen_c_values: list[float] = []

    outer_cv = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED_MAIN + repeat_idx)
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(n_samples), y_labels)):
        best_c = select_best_c(
            block,
            brain_features,
            confounds,
            y_labels,
            train_idx,
            split_seed=1000 + repeat_idx * 100 + fold_idx,
        )
        chosen_c_values.append(best_c)
        X_train, X_test = preprocess_fold(block, brain_features, confounds, train_idx, test_idx)
        clf = LogisticRegression(
            C=best_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7
        )
        clf.fit(X_train, y_labels[train_idx])
        oof_probs[test_idx] = clf.predict_proba(X_test)[:, 1]

    repeat_auc = float(roc_auc_score(y_labels, oof_probs))
    repeat_bacc = float(balanced_accuracy_score(y_labels, (oof_probs >= 0.5).astype(int)))
    return oof_probs, repeat_auc, repeat_bacc, chosen_c_values


def run_repeated_10x10_lr(
    block: str,
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Execute 10 repeats in parallel and aggregate repeat-level and mean-OOF metrics."""
    repeat_outputs = Parallel(n_jobs=DEFAULT_N_JOBS)(
        delayed(run_one_lr_repeat)(repeat_idx, block, brain_features, confounds, y_labels)
        for repeat_idx in range(N_REPEATS)
    )
    oof_matrix = np.vstack([item[0] for item in repeat_outputs])
    repeat_aucs = np.array([item[1] for item in repeat_outputs], dtype=float)
    repeat_baccs = np.array([item[2] for item in repeat_outputs], dtype=float)
    chosen_c_all = [c_val for item in repeat_outputs for c_val in item[3]]
    mean_oof_prob = oof_matrix.mean(axis=0)

    return {
        "repeat_auc_mean": float(repeat_aucs.mean()),
        "repeat_auc_sd": float(repeat_aucs.std(ddof=1)),
        "mean_oof_auc": float(roc_auc_score(y_labels, mean_oof_prob)),
        "repeat_bacc_mean": float(repeat_baccs.mean()),
        "repeat_bacc_sd": float(repeat_baccs.std(ddof=1)),
        "mean_oof_bacc": float(balanced_accuracy_score(y_labels, (mean_oof_prob >= 0.5).astype(int))),
        "median_c": float(np.median(chosen_c_all)),
        "mean_oof_prob": mean_oof_prob,
    }


def main() -> None:
    out_dir = resolve_output_dir()
    full_df = load_full_dataset()
    main_df, y_labels, _ = split_hc_chrp_and_fep(full_df)
    confounds = extract_finite_matrix(main_df, CONFOUND_COLS, "confounds")

    chrp_mask = y_labels == 1
    chrp_df = main_df.loc[chrp_mask].reset_index(drop=True)
    chrp_confounds = confounds[chrp_mask]

    summary_rows: list[dict[str, object]] = []
    oof_table = pd.DataFrame({
        "subject": main_df["subject"],
        "group_label": main_df["group_label"],
        "y": y_labels,
    })

    print(f"Repeated Stratified {N_OUTER_FOLDS}-Fold x {N_REPEATS} Repeats (L2 LR, N={len(y_labels)})\n")
    for feat_name, feat_cols in FEATURE_SET_SPECS:
        brain_features = extract_finite_matrix(main_df, feat_cols, feat_name)
        for block in ("M1", "M1-res"):
            metrics = run_repeated_10x10_lr(block, brain_features, confounds, y_labels)
            mean_oof_prob = np.asarray(metrics["mean_oof_prob"], dtype=float)
            sips = compute_chrp_sips_associations(mean_oof_prob[chrp_mask], chrp_df, chrp_confounds)

            oof_table[f"{feat_name}__{block}"] = mean_oof_prob
            summary_rows.append({
                "feature_set": feat_name,
                "n_features": len(feat_cols),
                "block": block,
                "repeat_auc_mean": metrics["repeat_auc_mean"],
                "repeat_auc_sd": metrics["repeat_auc_sd"],
                "mean_oof_auc": metrics["mean_oof_auc"],
                "repeat_bacc_mean": metrics["repeat_bacc_mean"],
                "repeat_bacc_sd": metrics["repeat_bacc_sd"],
                "mean_oof_bacc": metrics["mean_oof_bacc"],
                "median_c": metrics["median_c"],
                "sips_p_partial_rho": sips["SIPS_P_total"][0],
                "sips_p_partial_p": sips["SIPS_P_total"][1],
                "sips_n_partial_rho": sips["SIPS_N_total"][0],
                "sips_n_partial_p": sips["SIPS_N_total"][1],
            })
            print(
                f"{feat_name:<15} {block:<7} RepAUC={metrics['repeat_auc_mean']:.3f}±{metrics['repeat_auc_sd']:.3f} "
                f"MeanOOF={metrics['mean_oof_auc']:.3f} BalAcc={metrics['repeat_bacc_mean']:.3f}"
            )

    pd.DataFrame(summary_rows).to_csv(out_dir / "comparison_summary.csv", index=False)
    oof_table.to_csv(out_dir / "mean_oof_probabilities.csv", index=False)
    print(f"\nSaved L2 LR outputs to {out_dir}")


if __name__ == "__main__":
    main()
