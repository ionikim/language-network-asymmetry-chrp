"""Single source of truth for leakage-free CVCR preprocessing, model fitting, and scoring."""
from __future__ import annotations

import sys
from typing import Iterator

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from config import INPUT_BLOCKS, XGB_COMPAT_DIR, XGB_FIXED_PARAMS

if XGB_COMPAT_DIR.exists() and str(XGB_COMPAT_DIR) not in sys.path:
    sys.path.insert(0, str(XGB_COMPAT_DIR))

import xgboost as xgb  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Leakage-Free Preprocessing (CVCR Residualization + Train-Only Z-Scoring)
# ---------------------------------------------------------------------------
def _standardize_train_test(
    features: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Z-score parameters strictly on train_idx and fail fast on zero-variance features."""
    train_mean = features[train_idx].mean(axis=0)
    train_std = features[train_idx].std(axis=0)
    if not np.all(train_std > 1e-12):
        raise ValueError("Zero-variance feature encountered inside training fold.")
    X_train = (features[train_idx] - train_mean) / train_std
    X_test = (features[test_idx] - train_mean) / train_std
    return X_train, X_test


def build_input_blocks(
    brain_features: np.ndarray,
    confounds: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build standardized (X_train, X_test) pairs for M1 and M1-res without data leakage.

    For M1-res, applies Cross-Validated Confound Regression (CVCR; Snoek et al., 2019):
    OLS weights are estimated strictly on train_idx and subtracted from both train and test.
    """
    if np.intersect1d(train_idx, test_idx).size > 0:
        raise ValueError("Train/test index overlap detected (data leakage).")

    # Design matrix: [intercept, age, sex, mean_FD, site_FETZ] -> shape (n_samples, 5)
    design_matrix = np.c_[np.ones(len(confounds)), confounds]
    beta_train = np.linalg.lstsq(
        design_matrix[train_idx],
        brain_features[train_idx],
        rcond=None,
    )[0]
    brain_residualized = brain_features - design_matrix @ beta_train

    # Structural invariant: confounds must be orthogonal to residuals on the training split.
    max_orthogonality_err = float(
        np.max(np.abs(design_matrix[train_idx].T @ brain_residualized[train_idx]))
    )
    if max_orthogonality_err >= 1e-6:
        raise ValueError(f"CVCR orthogonality check failed: max_err={max_orthogonality_err:.2e}")

    raw_blocks = {
        "M1": brain_features,
        "M1-res": brain_residualized,
    }
    return {
        block_name: _standardize_train_test(raw_blocks[block_name], train_idx, test_idx)
        for block_name in INPUT_BLOCKS
    }


def preprocess_m1res(
    brain_features: np.ndarray,
    confounds: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper returning strictly train-fit CVCR + Z-scored (X_train, X_test)."""
    return build_input_blocks(brain_features, confounds, train_idx, test_idx)["M1-res"]


# ---------------------------------------------------------------------------
# 2. Model Fitting & Candidate Scoring (Keyed by Model Name, Zero Magic Numbers)
# ---------------------------------------------------------------------------
def fit_and_score_candidates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    model_name: str,
    param_grid: list,
) -> Iterator[tuple[np.ndarray, object | None]]:
    """Yield (test_decision_scores, fitted_estimator_or_None) for each candidate configuration."""
    if model_name == "XGBoost":
        dtrain = xgb.DMatrix(X_train, label=y_train, nthread=1)
        n_neg = float(np.sum(y_train == 0))
        n_pos = float(np.sum(y_train == 1))
        scale_pos_weight = n_neg / n_pos

        depth_lambda_pairs = dict.fromkeys((depth, lam) for depth, lam, _ in param_grid)
        for max_depth, reg_lambda in depth_lambda_pairs:
            round_candidates = [
                n_rounds
                for depth, lam, n_rounds in param_grid
                if (depth, lam) == (max_depth, reg_lambda)
            ]
            xgb_params = {
                **XGB_FIXED_PARAMS,
                "max_depth": max_depth,
                "reg_lambda": reg_lambda,
                "scale_pos_weight": scale_pos_weight,
            }
            booster = xgb.train(xgb_params, dtrain, num_boost_round=max(round_candidates))
            for n_rounds in round_candidates:
                margin_scores = booster.inplace_predict(
                    X_test,
                    iteration_range=(0, n_rounds),
                    predict_type="margin",
                )
                yield np.asarray(margin_scores, dtype=float), None
        return

    for params in param_grid:
        if model_name == "LR":
            estimator = LogisticRegression(
                C=float(params),
                solver="lbfgs",
                class_weight="balanced",
                max_iter=5000,
                tol=1e-7,
            )
        elif model_name == "RBF_SVM":
            c_value, gamma_value = params
            estimator = SVC(kernel="rbf", C=c_value, gamma=gamma_value, class_weight="balanced")
        else:
            raise ValueError(f"Unsupported model_name: {model_name!r}")

        estimator.fit(X_train, y_train)
        yield np.asarray(estimator.decision_function(X_test), dtype=float), estimator


def compute_candidate_aucs(candidate_scores: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Compute exact Mann-Whitney ROC-AUC for each row in candidate_scores (n_cand, n_val)."""
    pos_scores = candidate_scores[:, y_val == 1]
    neg_scores = candidate_scores[:, y_val == 0]
    pairwise_diff = pos_scores[:, :, None] - neg_scores[:, None, :]
    return ((pairwise_diff > 0) + 0.5 * (pairwise_diff == 0)).mean(axis=(1, 2))


def compute_haufe_pattern(X_train_scaled: np.ndarray, decision_scores: np.ndarray) -> np.ndarray:
    """Compute standardized Haufe forward activation pattern: corr(X_j, f(X)) on training data."""
    return np.corrcoef(X_train_scaled.T, decision_scores)[-1, :-1]
