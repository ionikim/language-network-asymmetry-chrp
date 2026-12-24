"""04_run_hamdan_check.py — Hamdan et al. (2023) Confound-Preserving Feature-Shuffling Check.

Preserves the real (confounds <-> y) relationship while randomly permuting rows of
brain_features across subjects across 100 full Nested Repeated 10x10 CV refits.
"""
from __future__ import annotations

import time

from ml_config import (
    CONFOUND_COLS,
    DEFAULT_N_JOBS,
    N_HAMDAN_SHUFFLES,
    SEED_HAMDAN,
    SENSITIVITY_32_COLS,
    pin_blas_threads,
    resolve_output_dir,
)

pin_blas_threads()

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ml_core import evaluate_repeated_10x10_lr
from ml_data_loader import extract_finite_matrix, load_full_dataset, split_hc_chrp_and_fep


def run_one_feature_shuffle(
    row_perm: np.ndarray,
    brain_features: np.ndarray,
    confounds: np.ndarray,
    y_labels: np.ndarray,
) -> tuple[float, float]:
    """Run one full Repeated 10x10 CV on row-shuffled brain features with intact (confounds, y)."""
    shuffled_brain = brain_features[row_perm]
    rep_auc, oof_auc = evaluate_repeated_10x10_lr(
        "M1-res", shuffled_brain, confounds, y_labels, return_haufe=False
    )
    return float(rep_auc), float(oof_auc)


def main() -> None:
    out_dir = resolve_output_dir()
    full_df = load_full_dataset()
    main_df, y_labels, _ = split_hc_chrp_and_fep(full_df)
    confounds = extract_finite_matrix(main_df, CONFOUND_COLS, "confounds")
    brain_32 = extract_finite_matrix(main_df, SENSITIVITY_32_COLS, "32_AllNonDup")

    rng = np.random.default_rng(SEED_HAMDAN)
    row_permutations = [rng.permutation(len(y_labels)) for _ in range(N_HAMDAN_SHUFFLES)]

    t0 = time.time()
    shuffle_outputs = Parallel(n_jobs=DEFAULT_N_JOBS)(
        delayed(run_one_feature_shuffle)(row_perm, brain_32, confounds, y_labels)
        for row_perm in row_permutations
    )
    elapsed_sec = time.time() - t0

    repeat_null = np.array([item[0] for item in shuffle_outputs], dtype=float)
    oof_null = np.array([item[1] for item in shuffle_outputs], dtype=float)

    pd.DataFrame({
        "perm_id": np.arange(1, N_HAMDAN_SHUFFLES + 1),
        "repeat_auc": repeat_null,
        "mean_oof_auc": oof_null,
    }).to_csv(out_dir / "hamdan_feature_perm_32_m1res.csv", index=False)

    print(
        f"Hamdan-inspired check ({N_HAMDAN_SHUFFLES} shuffles, {elapsed_sec:.1f}s): "
        f"Repeat null={repeat_null.mean():.3f}±{repeat_null.std(ddof=1):.3f}, "
        f"Mean-OOF null={oof_null.mean():.3f}±{oof_null.std(ddof=1):.3f}"
    )


if __name__ == "__main__":
    main()
