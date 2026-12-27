"""Step 2.1: 32-feature Nested LOOCV classification (HC vs CHR-P, N = 187).

Pipeline:
    Load (187 x 32 brain, 187 x 4 confounds)
    -> Outer LOOCV (187 folds; hold out 1 subject per fold)
        -> Inside each fold: CVCR residualization (M1-res) + train-only Z-scoring
        -> Inner Stratified 5-fold CV maximizing ROC-AUC over pre-specified grids
        -> Refit best model on 186 training subjects & score the held-out subject
        -> Extract Haufe forward pattern for M1_LR and M1-res_LR
    -> Save OOF scores, selected hyperparameters, Haufe patterns, and summary CSV
       to final/tables/ml_loocv32/.

Usage:
    python 2_machine_learning/2.1_train_nested_loocv.py [all|linear_svm|tree]
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import (
    CONFOUND_COLS,
    HYPERPARAM_GRIDS,
    INNER_CV_SPLITS,
    INPUT_BLOCKS,
    ML_OUT_DIR,
    SEED,
    SENSITIVITY_32_COLS,
)
from data_loader import load_full_dataset, split_hc_chrp_and_fep
from ml_core import (
    build_input_blocks,
    compute_candidate_aucs,
    compute_haufe_pattern,
    fit_and_score_candidates,
)

MODEL_MODES: dict[str, tuple[str, ...]] = {
    "all": ("LR", "RBF_SVM", "XGBoost"),
    "linear_svm": ("LR", "RBF_SVM"),
    "tree": ("XGBoost",),
}


def run_single_loocv_fold(
    test_subject_idx: int,
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
    model_names: tuple[str, ...] = ("LR", "RBF_SVM", "XGBoost"),
) -> tuple[dict[str, float], dict[str, str], np.ndarray | None, np.ndarray | None]:
    """Run inner 5-fold CV tuning and outer held-out prediction for one subject."""
    train_idx = np.delete(np.arange(len(y_labels)), test_subject_idx)

    inner_auc_sums: dict[str, dict[str, np.ndarray]] = {
        block: {name: np.zeros(len(HYPERPARAM_GRIDS[name]), dtype=float) for name in model_names}
        for block in INPUT_BLOCKS
    }

    inner_cv = StratifiedKFold(
        n_splits=INNER_CV_SPLITS, shuffle=True, random_state=SEED + test_subject_idx
    )
    for inner_tr_pos, inner_val_pos in inner_cv.split(train_idx, y_labels[train_idx]):
        inner_train_idx = train_idx[inner_tr_pos]
        inner_val_idx = train_idx[inner_val_pos]

        inner_blocks = build_input_blocks(brain_features, confounds, inner_train_idx, inner_val_idx)
        for block_name, (X_in_tr, X_in_val) in inner_blocks.items():
            for model_name in model_names:
                param_grid = HYPERPARAM_GRIDS[model_name]
                candidate_scores = np.stack([
                    scores
                    for scores, _ in fit_and_score_candidates(
                        X_in_tr, y_labels[inner_train_idx], X_in_val, model_name, param_grid
                    )
                ])
                inner_auc_sums[block_name][model_name] += compute_candidate_aucs(
                    candidate_scores, y_labels[inner_val_idx]
                )

    oof_scores: dict[str, float] = {}
    selected_params: dict[str, str] = {}
    haufe_m1: np.ndarray | None = None
    haufe_m1res: np.ndarray | None = None

    outer_blocks = build_input_blocks(brain_features, confounds, train_idx, np.array([test_subject_idx]))
    for block_name, (X_out_tr, X_out_te) in outer_blocks.items():
        for model_name in model_names:
            param_grid = HYPERPARAM_GRIDS[model_name]
            result_key = f"{block_name}_{model_name}"

            best_param_idx = int(np.argmax(inner_auc_sums[block_name][model_name]))
            best_param = param_grid[best_param_idx]

            test_score, fitted_clf = next(
                fit_and_score_candidates(X_out_tr, y_labels[train_idx], X_out_te, model_name, [best_param])
            )
            oof_scores[result_key] = float(test_score[0])
            selected_params[result_key] = str(best_param)

            if result_key == "M1_LR":
                haufe_m1 = compute_haufe_pattern(X_out_tr, fitted_clf.decision_function(X_out_tr))
            elif result_key == "M1-res_LR":
                haufe_m1res = compute_haufe_pattern(X_out_tr, fitted_clf.decision_function(X_out_tr))

    return oof_scores, selected_params, haufe_m1, haufe_m1res


def main() -> None:
    t0 = time.time()
    ML_OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_df, y_labels, _ = split_hc_chrp_and_fep(load_full_dataset())
    brain_features = main_df[SENSITIVITY_32_COLS].to_numpy(dtype=float)  # (187, 32)
    confounds = main_df[CONFOUND_COLS].to_numpy(dtype=float)             # (187, 4)
    if brain_features.shape != (187, 32):
        raise ValueError(f"Expected (187, 32) brain features, got {brain_features.shape}")
    if not np.isfinite(np.c_[brain_features, confounds]).all():
        raise ValueError("Non-finite values detected in ML inputs.")

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in MODEL_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {list(MODEL_MODES)}")
    model_names = MODEL_MODES[mode]

    fold_results = Parallel(n_jobs=7, verbose=5)(
        delayed(run_single_loocv_fold)(subject_idx, brain_features, confounds, y_labels, model_names)
        for subject_idx in range(len(y_labels))
    )
    oof_list, param_list, haufe_m1_list, haufe_m1res_list = map(list, zip(*fold_results))

    oof_df = pd.DataFrame(oof_list)
    param_df = pd.DataFrame(param_list)
    oof_df["y"] = y_labels

    oof_df.to_csv(ML_OUT_DIR / f"oof_{mode}.csv", index=False)
    param_df.to_csv(ML_OUT_DIR / f"parameters_{mode}.csv", index=False)

    if "LR" in model_names:
        pd.DataFrame(haufe_m1_list, columns=SENSITIVITY_32_COLS).to_csv(ML_OUT_DIR / "patterns.csv", index=False)
        pd.DataFrame(haufe_m1res_list, columns=SENSITIVITY_32_COLS).to_csv(
            ML_OUT_DIR / "patterns_m1res.csv", index=False
        )

    summary_rows = []
    for block_name in INPUT_BLOCKS:
        for model_name in model_names:
            col = f"{block_name}_{model_name}"
            scores = oof_df[col].to_numpy(dtype=float)
            auc = float(roc_auc_score(y_labels, scores))
            bacc = float(balanced_accuracy_score(y_labels, (scores >= 0.0).astype(int)))
            top_param, top_count = Counter(param_df[col]).most_common(1)[0]
            summary_rows.append({
                "block": block_name,
                "model": model_name,
                "roc_auc": round(auc, 4),
                "balanced_acc": round(bacc, 4),
                "top_param": top_param,
                "top_param_pct": round(100.0 * top_count / len(y_labels), 1),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(ML_OUT_DIR / f"performance_{mode}.csv", index=False)
    print(f"\nCompleted 32-feature Nested LOOCV ({mode}) in {time.time() - t0:.1f}s")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
