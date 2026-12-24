"""03_run_model.py — Label permutation test and bootstrap Haufe activation patterns.

Pipeline steps (Primary 32_AllNonDup, M1-res, L2 LR):
1. Verify fast Newton-IRLS matches sklearn L2 LR on Repeated 10x10 CV.
2. Run 1,000 label permutations (full nested Repeated 10x10 CV refits).
3. Run 1,000 stratified bootstrap refits for Haufe forward activation patterns.
"""
from __future__ import annotations

import time

from ml_config import (
    CONFOUND_COLS,
    DEFAULT_N_JOBS,
    N_BOOTSTRAP_REFITS,
    N_LABEL_PERMUTATIONS,
    SEED_MAIN,
    SENSITIVITY_32_COLS,
    pin_blas_threads,
    pretty_feature_name,
    resolve_output_dir,
)

pin_blas_threads()

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from ml_core import (
    evaluate_repeated_10x10_lr,
    preprocess_fold,
    select_best_c,
)
from ml_data_loader import extract_finite_matrix, load_full_dataset, split_hc_chrp_and_fep


def fit_one_bootstrap_haufe(
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
    boot_idx: np.ndarray,
    boot_seed: int,
) -> tuple[np.ndarray, float]:
    """Refit M1-res L2 LR on one stratified bootstrap sample and extract Haufe pattern."""
    boot_brain = brain_features[boot_idx]
    boot_confounds = confounds[boot_idx]
    boot_y = y_labels[boot_idx]
    all_idx = np.arange(len(boot_y))

    best_c = select_best_c("M1-res", boot_brain, boot_confounds, boot_y, all_idx, split_seed=boot_seed)
    X_boot, _ = preprocess_fold("M1-res", boot_brain, boot_confounds, all_idx, all_idx[:1])
    clf = LogisticRegression(C=best_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7)
    clf.fit(X_boot, boot_y)
    decision_scores = clf.decision_function(X_boot)
    return np.corrcoef(X_boot.T, decision_scores)[-1, :-1], best_c

def run_label_permutations(
    brain_32: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
    obs_rep_auc: float,
    obs_oof_auc: float,
    n_perm: int = N_LABEL_PERMUTATIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run n_perm full nested Repeated 10x10 CV label permutations."""
    rng_perm = np.random.default_rng(SEED_MAIN)
    permuted_labels = [rng_perm.permutation(y_labels) for _ in range(n_perm)]

    t0 = time.time()
    perm_outputs = Parallel(n_jobs=DEFAULT_N_JOBS)(
        delayed(evaluate_repeated_10x10_lr)("M1-res", brain_32, confounds, y_perm, False)
        for y_perm in permuted_labels
    )
    elapsed_perm = time.time() - t0
    null_rep = np.array([item[0] for item in perm_outputs], dtype=float)
    null_oof = np.array([item[1] for item in perm_outputs], dtype=float)

    perm_df = pd.DataFrame({
        "perm_id": np.arange(1, n_perm + 1),
        "repeat_auc": null_rep,
        "mean_oof_auc": null_oof,
    })
    summary_df = pd.DataFrame([{
        "feature_set": "32_AllNonDup",
        "block": "M1-res",
        "obs_repeat_auc": obs_rep_auc,
        "null_repeat_mean": float(null_rep.mean()),
        "null_repeat_sd": float(null_rep.std(ddof=1)),
        "null_repeat_q95": float(np.quantile(null_rep, 0.95)),
        "p_perm_repeat": float((1 + np.sum(null_rep >= obs_rep_auc)) / (1 + n_perm)),
        "obs_mean_oof_auc": obs_oof_auc,
        "null_oof_mean": float(null_oof.mean()),
        "null_oof_sd": float(null_oof.std(ddof=1)),
        "null_oof_q95": float(np.quantile(null_oof, 0.95)),
        "p_perm_oof": float((1 + np.sum(null_oof >= obs_oof_auc)) / (1 + n_perm)),
        "n_perm": n_perm,
        "elapsed_sec": round(elapsed_perm, 1),
    }])
    return perm_df, summary_df


def run_bootstrap_haufe(
    brain_32: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
    cv_mean_haufe: np.ndarray,
    n_boot: int = N_BOOTSTRAP_REFITS,
) -> pd.DataFrame:
    """Estimate full-sample Haufe forward activation patterns and stratified bootstrap 95% CIs."""
    all_idx = np.arange(len(y_labels))
    full_c = select_best_c("M1-res", brain_32, confounds, y_labels, all_idx, split_seed=SEED_MAIN)
    X_full, _ = preprocess_fold("M1-res", brain_32, confounds, all_idx, all_idx[:1])
    clf_full = LogisticRegression(C=full_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7)
    clf_full.fit(X_full, y_labels)
    full_haufe_r = np.corrcoef(X_full.T, clf_full.decision_function(X_full))[-1, :-1]

    rng_boot = np.random.default_rng(SEED_MAIN)
    pos_idx = np.where(y_labels == 1)[0]
    neg_idx = np.where(y_labels == 0)[0]
    boot_indices = [
        np.concatenate([
            rng_boot.choice(pos_idx, len(pos_idx), replace=True),
            rng_boot.choice(neg_idx, len(neg_idx), replace=True),
        ])
        for _ in range(n_boot)
    ]
    boot_outputs = Parallel(n_jobs=DEFAULT_N_JOBS)(
        delayed(fit_one_bootstrap_haufe)(brain_32, confounds, y_labels, idx, 10000 + b_idx)
        for b_idx, idx in enumerate(boot_indices)
    )
    boot_matrix = np.vstack([item[0] for item in boot_outputs])
    ci_low = np.quantile(boot_matrix, 0.025, axis=0)
    ci_high = np.quantile(boot_matrix, 0.975, axis=0)

    return pd.DataFrame({
        "feature": SENSITIVITY_32_COLS,
        "label": [pretty_feature_name(col) for col in SENSITIVITY_32_COLS],
        "full_r": full_haufe_r,
        "cv_10x10_mean_r": cv_mean_haufe,
        "boot_mean_r": boot_matrix.mean(axis=0),
        "boot_sd": boot_matrix.std(axis=0, ddof=1),
        "ci_lo": ci_low,
        "ci_hi": ci_high,
        "excludes_zero": (ci_low > 0.0) | (ci_high < 0.0),
        "sign_agree_boot": np.mean(np.sign(boot_matrix) == np.sign(full_haufe_r)[None, :], axis=0),
    }).sort_values("full_r")

def main() -> None:
    out_dir = resolve_output_dir()
    full_df = load_full_dataset()
    main_df, y_labels, _ = split_hc_chrp_and_fep(full_df)
    confounds = extract_finite_matrix(main_df, CONFOUND_COLS, "confounds")
    brain_32 = extract_finite_matrix(main_df, SENSITIVITY_32_COLS, "32_AllNonDup")

    obs_rep_auc, obs_oof_auc, cv_mean_haufe = evaluate_repeated_10x10_lr(
        "M1-res", brain_32, confounds, y_labels, return_haufe=True
    )
    fast_rep_auc, fast_oof_auc = evaluate_repeated_10x10_lr(
        "M1-res", brain_32, confounds, y_labels, return_haufe=False
    )
    assert abs(obs_rep_auc - fast_rep_auc) < 1e-3 and abs(obs_oof_auc - fast_oof_auc) < 1e-3

    perm_df, perm_summary_df = run_label_permutations(
        brain_32, confounds, y_labels, obs_rep_auc, obs_oof_auc
    )
    perm_df.to_csv(out_dir / "permutation_32_m1res.csv", index=False)
    perm_summary_df.to_csv(out_dir / "permutation_summary_32_m1res.csv", index=False)

    haufe_df = run_bootstrap_haufe(brain_32, confounds, y_labels, cv_mean_haufe)
    haufe_df.to_csv(out_dir / "haufe_32_m1res_bootstrap.csv", index=False)

if __name__ == "__main__":
    main()
