"""Step 2.2: Statistical inference for 32-feature Nested LOOCV (final/tables/ml_loocv32/):
1. Paired Delta-AUC tests (M1-res vs M1; exact DeLong + paired stratified bootstrap, 2,000 resamples)
   and 95% stratified bootstrap CIs for M1 and M1-res AUCs.
2. Within-CHR-P partial Spearman correlations between M1-res OOF scores and SIPS P / SIPS N
   (adjusted for age, sex, mean_FD, site_FETZ; BH-FDR across 6 tests).
3. Bootstrap refit Haufe forward patterns for primary M1-res L2 LR (1,000 stratified resamples).
4. Permutation test for primary M1-res L2 LR (1,000 full nested LOOCV refits).

Usage:
    python 2_machine_learning/2.2_inference.py [all|paired|sips|haufe|perm] [n_perm]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import CONFOUND_COLS, HYPERPARAM_GRIDS, ML_OUT_DIR as OUT_DIR, MODEL_NAMES, SENSITIVITY_32_COLS
from data_loader import load_full_dataset, split_hc_chrp_and_fep
from ml_core import preprocess_m1res

C_GRID = HYPERPARAM_GRIDS["LR"]


# ---------------------------------------------------------------------------
# 1. Exact Paired DeLong Test (Sun & Xu, 2014) + Stratified Bootstrap CIs
# ---------------------------------------------------------------------------
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=float)
    result[order] = midranks
    return result


def _fast_delong_components(scores_2d: np.ndarray, y_true: np.ndarray):
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    m, n = len(pos_idx), len(neg_idx)
    k = scores_2d.shape[0]

    ordered = np.hstack([scores_2d[:, pos_idx], scores_2d[:, neg_idx]])
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = _midrank(ordered[r, :m])
        ty[r, :] = _midrank(ordered[r, m:])
        tz[r, :] = _midrank(ordered[r, :])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1.0) / 2.0) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    delong_cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, delong_cov


def paired_delong_test(scores_a: np.ndarray, scores_b: np.ndarray, y_true: np.ndarray):
    aucs, cov = _fast_delong_components(np.vstack([scores_a, scores_b]), y_true)
    delta = float(aucs[0] - aucs[1])
    var_delta = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_delta <= 1e-15:
        return delta, 0.0, 0.0, 1.0
    se = float(np.sqrt(var_delta))
    z = delta / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return delta, se, z, p_val


def run_paired_and_ci(oof_df: pd.DataFrame, n_boot: int = 2000, seed: int = 42):
    y = oof_df["y"].to_numpy(int)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]

    ip = rng.integers(len(pos), size=(n_boot, len(pos)))
    inn = rng.integers(len(neg), size=(n_boot, len(neg)))
    u = np.array([np.bincount(r, minlength=len(pos)) for r in ip], dtype=float)
    v = np.array([np.bincount(r, minlength=len(neg)) for r in inn], dtype=float)

    def boot_aucs(scores: np.ndarray) -> np.ndarray:
        diff = scores[pos, None] - scores[neg]
        mat = (diff > 0) + 0.5 * (diff == 0)
        return ((u @ mat) * v).sum(axis=1) / diff.size

    ci_rows = []
    for block in ("M1", "M1-res"):
        for model in MODEL_NAMES:
            scores = oof_df[f"{block}_{model}"].to_numpy(float)
            b = boot_aucs(scores)
            lo, hi = np.quantile(b, [0.025, 0.975])
            ci_rows.append({
                "block": block,
                "model": model,
                "roc_auc": float(roc_auc_score(y, scores)),
                "boot_ci_lo": float(lo),
                "boot_ci_hi": float(hi),
            })
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT_DIR / "auc_bootstrap_ci.csv", index=False)

    paired_rows = []
    for model in MODEL_NAMES:
        sa = oof_df[f"M1-res_{model}"].to_numpy(float)
        sb = oof_df[f"M1_{model}"].to_numpy(float)
        delta, se_d, z_d, p_d = paired_delong_test(sa, sb, y)
        boot_delta = boot_aucs(sa) - boot_aucs(sb)
        lo, hi = np.quantile(boot_delta, [0.025, 0.975])
        p_b = float(2.0 * min(np.mean(boot_delta <= 0.0), np.mean(boot_delta >= 0.0)))
        p_b = min(1.0, max(p_b, 1.0 / (n_boot + 1)))
        paired_rows.append({
            "comparison": "M1-res - M1",
            "model": model,
            "auc_m1res": float(roc_auc_score(y, sa)),
            "auc_m1": float(roc_auc_score(y, sb)),
            "delta_auc": delta,
            "delong_se": se_d,
            "delong_z": z_d,
            "delong_p": p_d,
            "boot_ci_lo": float(lo),
            "boot_ci_hi": float(hi),
            "boot_p": p_b,
        })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT_DIR / "paired_delta_auc.csv", index=False)
    return ci_df, paired_df


# ---------------------------------------------------------------------------
# 2. Within-CHR-P Partial Spearman Correlations (SIPS P & N)
# ---------------------------------------------------------------------------
def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def run_sips_correlations(df: pd.DataFrame, oof_df: pd.DataFrame) -> pd.DataFrame:
    chrp_mask = oof_df["y"].to_numpy(int) == 1
    C_chrp = df.loc[chrp_mask, CONFOUND_COLS].to_numpy(float)

    rows = []
    for model in MODEL_NAMES:
        scores_chrp = oof_df.loc[chrp_mask, f"M1-res_{model}"].to_numpy(float)
        for domain, col in (("SIPS_Positive", "SIPS_P_total"), ("SIPS_Negative", "SIPS_N_total")):
            sym = df.loc[chrp_mask, col].to_numpy(float)
            valid = np.isfinite(sym) & np.isfinite(scores_chrp) & np.isfinite(C_chrp).all(axis=1)
            x_r = stats.rankdata(scores_chrp[valid])
            y_r = stats.rankdata(sym[valid])
            D = np.c_[np.ones(valid.sum()), C_chrp[valid]]
            rx = x_r - D @ np.linalg.lstsq(D, x_r, rcond=None)[0]
            ry = y_r - D @ np.linalg.lstsq(D, y_r, rcond=None)[0]
            rho, p_val = stats.pearsonr(rx, ry)
            rows.append({
                "model": model,
                "domain": domain,
                "n": int(valid.sum()),
                "partial_rho": float(rho),
                "p_value": float(p_val),
            })

    sips_df = pd.DataFrame(rows)
    sips_df["q_fdr"] = _bh_fdr(sips_df["p_value"].to_numpy(float))
    sips_df.to_csv(OUT_DIR / "sips_correlations.csv", index=False)
    return sips_df


# ---------------------------------------------------------------------------
# 3. Fast L2 LR Path (uses shared ml_core.preprocess_m1res for Permutation & Haufe)
# ---------------------------------------------------------------------------
def fast_l2_lr_path(A_tr: np.ndarray, y_tr: np.ndarray, A_te: np.ndarray, c_grid: list[float]) -> np.ndarray:
    n, p = A_tr.shape
    n_pos = float(np.sum(y_tr == 1))
    n_neg = float(n - n_pos)
    w_s = np.where(y_tr == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    Xa = np.c_[np.ones(n), A_tr]
    eye_p = np.eye(p + 1)
    eye_p[0, 0] = 0.0

    beta = np.zeros(p + 1, dtype=float)
    scores = np.empty((len(c_grid), len(A_te)), dtype=float)
    for idx, c_val in enumerate(c_grid):
        inv_c = 1.0 / c_val
        for _ in range(25):
            z = Xa @ beta
            prob = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            g = Xa.T @ (w_s * (prob - y_tr)) + inv_c * (eye_p @ beta)
            H = (Xa.T * (w_s * prob * (1.0 - prob))) @ Xa + inv_c * eye_p
            step = np.linalg.solve(H, g)
            beta -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        scores[idx, :] = beta[0] + A_te @ beta[1:]
    return scores


def select_best_c(B: np.ndarray, C: np.ndarray, y: np.ndarray, tr_idx: np.ndarray, split_seed: int) -> float:
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed)
    auc_sums = np.zeros(len(C_GRID), dtype=float)
    for inner_tr_rel, inner_val_rel in inner_cv.split(tr_idx, y[tr_idx]):
        m = tr_idx[inner_tr_rel]
        n = tr_idx[inner_val_rel]
        A_in, V_in = preprocess_m1res(B, C, m, n)
        S = fast_l2_lr_path(A_in, y[m], V_in, C_GRID)
        diff = S[:, y[n] == 1, None] - S[:, None, y[n] == 0]
        auc_sums += ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(1, 2))
    return C_GRID[int(np.argmax(auc_sums))]


def _one_bootstrap_haufe(B, C, y, boot_idx, boot_seed):
    B_b, C_b, y_b = B[boot_idx], C[boot_idx], y[boot_idx]
    all_idx = np.arange(len(y_b))
    best_c = select_best_c(B_b, C_b, y_b, all_idx, split_seed=boot_seed)
    A_b, _ = preprocess_m1res(B_b, C_b, all_idx, all_idx[:1])
    clf = LogisticRegression(C=best_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7)
    clf.fit(A_b, y_b)
    z_b = clf.decision_function(A_b)
    return np.corrcoef(A_b.T, z_b)[-1, :-1], best_c


def run_bootstrap_haufe(B, C, y, n_boot=1000, n_jobs=7, seed=42):
    all_idx = np.arange(len(y))
    full_c = select_best_c(B, C, y, all_idx, split_seed=seed)
    A_full, _ = preprocess_m1res(B, C, all_idx, all_idx[:1])
    clf_full = LogisticRegression(C=full_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7)
    clf_full.fit(A_full, y)
    z_full = clf_full.decision_function(A_full)
    full_r = np.corrcoef(A_full.T, z_full)[-1, :-1]

    loocv_mean_r = pd.read_csv(OUT_DIR / "patterns_m1res.csv").mean(axis=0).to_numpy(float)

    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boot_indices = [
        np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        for _ in range(n_boot)
    ]

    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_one_bootstrap_haufe)(B, C, y, idx, 10000 + b)
        for b, idx in enumerate(boot_indices)
    )
    elapsed = time.time() - t0

    boot_patterns = np.vstack([r[0] for r in results])
    ci_lo = np.quantile(boot_patterns, 0.025, axis=0)
    ci_hi = np.quantile(boot_patterns, 0.975, axis=0)
    excludes_zero = (ci_lo > 0.0) | (ci_hi < 0.0)
    sign_agree_boot = np.mean(np.sign(boot_patterns) == np.sign(full_r)[None, :], axis=0)

    haufe_df = pd.DataFrame({
        "feature": SENSITIVITY_32_COLS,
        "full_r": full_r,
        "loocv_mean_r": loocv_mean_r,
        "boot_mean_r": boot_patterns.mean(axis=0),
        "boot_sd": boot_patterns.std(axis=0, ddof=1),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_excludes_zero": excludes_zero,
        "sign_agree_boot": sign_agree_boot,
    })
    haufe_df.to_csv(OUT_DIR / "haufe_m1res_bootstrap.csv", index=False)
    print(f"Bootstrap Haufe ({n_boot} refits, full C={full_c}) done in {elapsed:.1f}s")
    return haufe_df


def run_one_m1res_loocv(B, C, y_use, outer_cache):
    n_samples = len(y_use)
    oof_scores = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        tr_idx, A_out, V_out = outer_cache[i]
        best_c = select_best_c(B, C, y_use, tr_idx, split_seed=42 + i)
        oof_scores[i] = float(fast_l2_lr_path(A_out, y_use[tr_idx], V_out, [best_c])[0, 0])
    return float(roc_auc_score(y_use, oof_scores))


def run_permutation_test(B, C, y, obs_auc, n_perm=1000, n_jobs=7, seed=42):
    n_samples = len(y)
    outer_cache = []
    for i in range(n_samples):
        tr_idx = np.delete(np.arange(n_samples), i)
        A_out, V_out = preprocess_m1res(B, C, tr_idx, np.array([i]))
        outer_cache.append((tr_idx, A_out, V_out))

    rng = np.random.default_rng(seed)
    perm_labels = [rng.permutation(y) for _ in range(n_perm)]

    t0 = time.time()
    null_aucs = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_one_m1res_loocv)(B, C, y_p, outer_cache) for y_p in perm_labels
    )
    elapsed = time.time() - t0
    null_aucs = np.array(null_aucs, dtype=float)

    p_perm = float((1 + np.sum(null_aucs >= obs_auc)) / (1 + n_perm))
    pd.DataFrame({"perm_id": np.arange(1, n_perm + 1), "auc": null_aucs}).to_csv(
        OUT_DIR / "permutation_m1res_lr.csv", index=False
    )
    summary = pd.DataFrame([{
        "block": "M1-res",
        "model": "LR",
        "obs_auc": obs_auc,
        "n_perm": n_perm,
        "null_mean": float(null_aucs.mean()),
        "null_sd": float(null_aucs.std(ddof=1)),
        "null_q95": float(np.quantile(null_aucs, 0.95)),
        "p_perm": p_perm,
        "elapsed_sec": round(elapsed, 1),
    }])
    summary.to_csv(OUT_DIR / "permutation_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    n_perm = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    df, y, _ = split_hc_chrp_and_fep(load_full_dataset())
    B = df[SENSITIVITY_32_COLS].to_numpy(float)
    C = df[CONFOUND_COLS].to_numpy(float)

    oof_df = pd.read_csv(OUT_DIR / "oof_all.csv")
    assert np.array_equal(oof_df["y"].to_numpy(int), y)

    if mode in ("all", "paired"):
        print("\n=== 1. AUC 95% Bootstrap CIs & Paired Delta-AUC (M1-res - M1) ===")
        ci_df, paired_df = run_paired_and_ci(oof_df)
        print(ci_df.round(4).to_string(index=False))
        print(paired_df[["comparison", "model", "delta_auc", "delong_p", "boot_ci_lo", "boot_ci_hi", "boot_p"]].round(4).to_string(index=False))

    if mode in ("all", "sips"):
        print("\n=== 2. Within-CHR-P Partial Spearman Correlations (SIPS) ===")
        sips_df = run_sips_correlations(df, oof_df)
        print(sips_df.round(4).to_string(index=False))

    if mode in ("all", "haufe"):
        print("\n=== 3. Bootstrap Refit Haufe Patterns (M1-res L2 LR, 1,000 resamples) ===")
        haufe_df = run_bootstrap_haufe(B, C, y, n_boot=1000)
        n_sig = int(haufe_df["ci_excludes_zero"].sum())
        print(f"Features with 95% bootstrap CI excluding zero: {n_sig} / {len(haufe_df)}")
        print(haufe_df[haufe_df["ci_excludes_zero"]].sort_values("full_r")[
            ["feature", "full_r", "ci_lo", "ci_hi", "sign_agree_boot"]
        ].round(3).to_string(index=False))

    if mode in ("all", "perm"):
        obs_auc = float(roc_auc_score(y, oof_df["M1-res_LR"].to_numpy(float)))
        print(f"\n=== 4. Permutation Test (M1-res L2 LR, obs AUC={obs_auc:.4f}, n_perm={n_perm}) ===")
        perm_summary = run_permutation_test(B, C, y, obs_auc, n_perm=n_perm)
        print(perm_summary.to_string(index=False))
