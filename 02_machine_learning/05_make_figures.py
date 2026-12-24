"""05_make_figures.py — Generate Figures 5 & 6 and figure legends from ML CSVs.

Reads the Repeated 10x10 CV outputs from `<repo_root>/analysis_results/ml`
(override via `ML_OUTPUT` or `--input-dir`) and saves:
- Figure5_Repeated10x10_Classification.{png,pdf}
- Figure6_Repeated10x10_Haufe_Clinical.{png,pdf}
- Legends_Repeated10x10.md
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from ml_config import CONFOUND_COLS, SEED_MAIN, SENSITIVITY_32_COLS, resolve_output_dir
from ml_core import compute_partial_spearman, preprocess_fold, select_best_c
from ml_data_loader import extract_finite_matrix, load_full_dataset, split_hc_chrp_and_fep

# ---------------------------------------------------------------------------
# Palette & Style Configuration
# ---------------------------------------------------------------------------
# Single-feature expected AUC benchmark Phi(|d| / sqrt(2)) from Lv3 d = 0.3154..0.4151
BENCHMARK_AUC_LOW = float(norm.cdf(0.3154 / np.sqrt(2.0)))
BENCHMARK_AUC_HIGH = float(norm.cdf(0.4151 / np.sqrt(2.0)))

NAVY = "#1B4F72"
ORANGE = "#C4540A"
TEAL = "#118569"
SLATE = "#6C7A89"
LIGHT_GRAY = "#D5DBDB"
INK = "#172F40"

PLOT_RC = {
    "font.family": "Arial",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#7F8C8D",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titlesize": 10.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "axes.axisbelow": True,
}


@dataclass(frozen=True)
class PlotInputs:
    lr_summary: pd.DataFrame
    svm_xgb_summary: pd.DataFrame
    label_perm_df: pd.DataFrame
    label_perm_summary: pd.Series
    hamdan_perm_df: pd.DataFrame
    haufe_df: pd.DataFrame
    oof_lr_df: pd.DataFrame
    chrp_clinical_df: pd.DataFrame
    chrp_confounds: np.ndarray


# ---------------------------------------------------------------------------
# 1. Data Loading & Full-Sample Raw Weight Extraction (for Figure 6A)
# ---------------------------------------------------------------------------

def _read_required_csv(input_dir: Path, filename: str) -> pd.DataFrame:
    path = input_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Required ML result CSV not found: {path}")
    return pd.read_csv(path)


def load_plot_inputs(input_dir: Path) -> PlotInputs:
    """Load all precomputed ML CSV outputs plus CHR-P clinical variables."""
    full_df = load_full_dataset()
    main_df, y_binary, _ = split_hc_chrp_and_fep(full_df)
    chrp_mask = y_binary == 1

    return PlotInputs(
        lr_summary=_read_required_csv(input_dir, "comparison_summary.csv"),
        svm_xgb_summary=_read_required_csv(input_dir, "comparison_32_svm_xgb.csv"),
        label_perm_df=_read_required_csv(input_dir, "permutation_32_m1res.csv"),
        label_perm_summary=_read_required_csv(input_dir, "permutation_summary_32_m1res.csv").iloc[0],
        hamdan_perm_df=_read_required_csv(input_dir, "hamdan_feature_perm_32_m1res.csv"),
        haufe_df=_read_required_csv(input_dir, "haufe_32_m1res_bootstrap.csv"),
        oof_lr_df=_read_required_csv(input_dir, "mean_oof_probabilities.csv"),
        chrp_clinical_df=main_df.loc[chrp_mask].reset_index(drop=True),
        chrp_confounds=extract_finite_matrix(main_df.loc[chrp_mask], CONFOUND_COLS, "chrp_confounds"),
    )


def compute_full_sample_raw_weights() -> pd.DataFrame:
    """Fit full-sample M1-res L2 LR (matching 03_run_model.py) to extract raw weights."""
    full_df = load_full_dataset()
    main_df, y_binary, _ = split_hc_chrp_and_fep(full_df)
    brain = extract_finite_matrix(main_df, SENSITIVITY_32_COLS, "32_AllNonDup")
    confounds = extract_finite_matrix(main_df, CONFOUND_COLS, "confounds")
    all_idx = np.arange(len(y_binary))

    best_c = select_best_c("M1-res", brain, confounds, y_binary, all_idx, split_seed=SEED_MAIN)
    X_full, _ = preprocess_fold("M1-res", brain, confounds, all_idx, all_idx[:1])
    clf_full = LogisticRegression(
        C=best_c, solver="lbfgs", class_weight="balanced", max_iter=5000, tol=1e-7
    )
    clf_full.fit(X_full, y_binary)
    raw_weights = clf_full.coef_.ravel()
    raw_norm = raw_weights / np.max(np.abs(raw_weights))
    return pd.DataFrame({
        "feature": SENSITIVITY_32_COLS,
        "raw_weight": raw_weights,
        "raw_weight_norm": raw_norm,
    })


# ---------------------------------------------------------------------------
# 2. Figure 5 Panel Builders
# ---------------------------------------------------------------------------

def plot_panel_5a_models(ax, inputs: PlotInputs) -> None:
    """Panel A: Paired M1 vs M1-res ROC-AUC across three classifier families."""
    lr32 = inputs.lr_summary[inputs.lr_summary["feature_set"] == "32_AllNonDup"]
    svm_xgb = inputs.svm_xgb_summary

    models = [
        ("L2 LR\n(Primary)", lr32, NAVY, "o"),
        ("RBF SVM", svm_xgb[svm_xgb["model"] == "RBF_SVM"], ORANGE, "s"),
        ("XGBoost", svm_xgb[svm_xgb["model"] == "XGBoost"], TEAL, "^"),
    ]

    ax.axvspan(BENCHMARK_AUC_LOW, BENCHMARK_AUC_HIGH, color=LIGHT_GRAY, alpha=0.45, zorder=0)
    ax.axvline(0.50, color="#95A5A6", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(
        0.5 * (BENCHMARK_AUC_LOW + BENCHMARK_AUC_HIGH),
        2.52,
        "Lv3 single-feature\nbenchmark",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=SLATE,
    )

    y_positions = [2, 1, 0]
    for y_pos, (_, subset, color, marker) in zip(y_positions, models):
        row_m1 = subset[subset["block"] == "M1"].iloc[0]
        row_res = subset[subset["block"] == "M1-res"].iloc[0]
        auc_m1, sd_m1 = float(row_m1["repeat_auc_mean"]), float(row_m1["repeat_auc_sd"])
        auc_res, sd_res = float(row_res["repeat_auc_mean"]), float(row_res["repeat_auc_sd"])

        ax.plot([auc_m1, auc_res], [y_pos, y_pos], color=color, linewidth=1.8, alpha=0.7, zorder=2)
        ax.errorbar(
            auc_m1, y_pos - 0.11, xerr=sd_m1, fmt=marker, color=color,
            markerfacecolor="white", markeredgewidth=1.5, markersize=6.5,
            elinewidth=1.1, capsize=2.5, zorder=3,
            label="M1 (non-residualized)" if y_pos == 2 else None,
        )
        ax.errorbar(
            auc_res, y_pos + 0.11, xerr=sd_res, fmt=marker, color=color,
            markerfacecolor=color, markeredgewidth=1.2, markersize=7.0,
            elinewidth=1.3, capsize=2.5, zorder=4,
            label="M1-res (in-fold CVCR)" if y_pos == 2 else None,
        )
        ax.text(auc_res + sd_res + 0.005, y_pos + 0.11, f"{auc_res:.3f}", va="center", fontsize=8.5, fontweight="bold", color=color)
        ax.text(auc_m1 - sd_m1 - 0.005, y_pos - 0.11, f"{auc_m1:.3f}", va="center", ha="right", fontsize=8, color=SLATE)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([m[0] for m in models], fontweight="bold")
    ax.set_xlim(0.47, 0.675)
    ax.set_ylim(-0.55, 2.85)
    ax.set_xlabel("Repeated 10x10 CV ROC-AUC (Mean ± SD across 10 repeats)")
    ax.set_title("A  Three Classifiers: Non-Residualized vs. Residualized", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8)


def plot_panel_5bc_permutation(
    ax,
    null_values: np.ndarray,
    obs_value: float,
    p_value: float,
    title: str,
    accent_color: str,
    annotation_note: str,
) -> None:
    """Shared panel builder for Label Permutation (5B) and Hamdan Feature Shuffling (5C)."""
    null_mean = float(null_values.mean())
    null_sd = float(null_values.std(ddof=1))
    null_q95 = float(np.quantile(null_values, 0.95))

    bins = np.linspace(0.32, 0.68, 25)
    ax.hist(null_values, bins=bins, color=LIGHT_GRAY, edgecolor="white", linewidth=0.7, density=True, zorder=1)
    ax.axvline(null_mean, color=SLATE, linestyle="--", linewidth=1.2, label=f"Null mean = {null_mean:.3f} (SD {null_sd:.3f})")
    ax.axvline(null_q95, color=SLATE, linestyle=":", linewidth=1.2, label=f"Null 95th pct = {null_q95:.3f}")
    ax.axvline(obs_value, color=accent_color, linestyle="-", linewidth=2.2, label=f"Observed = {obs_value:.3f} (p = {p_value:.3f})")

    ax.set_xlim(0.32, 0.68)
    ax.set_xlabel("Repeated 10x10 CV ROC-AUC (L2 LR, M1-res)")
    ax.set_ylabel("Density")
    ax.set_title(title, loc="left", fontweight="bold", pad=10)
    ax.text(0.03, 0.94, annotation_note, transform=ax.transAxes, va="top", fontsize=7.8, color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=7.6)


def build_figure5(inputs: PlotInputs) -> plt.Figure:
    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), layout="constrained")
        plot_panel_5a_models(axes[0], inputs)
        plot_panel_5bc_permutation(
            axes[1],
            inputs.label_perm_df["repeat_auc"].to_numpy(dtype=float),
            float(inputs.label_perm_summary["obs_repeat_auc"]),
            float(inputs.label_perm_summary["p_perm_repeat"]),
            title="B  Label Permutation Test (1,000 Refits)",
            accent_color=NAVY,
            annotation_note="Tests above-chance discrimination",
        )
        obs_rep = float(inputs.label_perm_summary["obs_repeat_auc"])
        hamdan_vals = inputs.hamdan_perm_df["repeat_auc"].to_numpy(dtype=float)
        p_hamdan = float((1 + np.sum(hamdan_vals >= obs_rep)) / (1 + len(hamdan_vals)))
        plot_panel_5bc_permutation(
            axes[2],
            hamdan_vals,
            obs_rep,
            p_hamdan,
            title="C  Hamdan-Inspired Feature Shuffling (100 Refits)",
            accent_color=ORANGE,
            annotation_note="Preserves covariate–group link; shuffles brain rows",
        )
    return fig


# ---------------------------------------------------------------------------
# 3. Figure 6 Panel Builders
# ---------------------------------------------------------------------------

def plot_panel_6a_weights_vs_haufe(ax, merged: pd.DataFrame) -> None:
    """Panel A: Unit-scaled raw L2 LR weights vs Haufe forward patterns."""
    y_idx = np.arange(len(merged))
    short_labels = [lbl.replace(" (L-R)", "") for lbl in merged["label"].tolist()]

    ax.axvline(0.0, color="#95A5A6", linestyle="--", linewidth=0.9)
    ax.scatter(
        merged["raw_weight_norm"], y_idx - 0.16,
        color=ORANGE, marker="s", s=26, alpha=0.85, label="Raw L2 LR weight (scaled)",
    )
    ax.scatter(
        merged["full_r"], y_idx + 0.16,
        color=NAVY, marker="o", s=30, alpha=0.95, label="Haufe forward pattern (r)",
    )
    for idx_row in range(len(merged)):
        ax.plot(
            [merged.loc[idx_row, "raw_weight_norm"], merged.loc[idx_row, "full_r"]],
            [idx_row - 0.16, idx_row + 0.16],
            color=LIGHT_GRAY, linewidth=0.8, zorder=0,
        )

    ax.set_yticks(y_idx)
    ax.set_yticklabels(short_labels, fontsize=7.6)
    ax.set_ylim(len(merged) + 1.2, -0.8)
    ax.set_xlim(-1.08, 1.08)
    ax.set_xlabel("Standardized magnitude (unit-scaled w vs. Haufe r)")
    ax.set_title("A  Raw Weights vs. Haufe Patterns", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.6)


def plot_panel_6b_bootstrap_stability(ax, merged: pd.DataFrame) -> None:
    """Panel B: Bootstrap 95% CIs of Haufe forward patterns across 1,000 refits."""
    ax.axvline(0.0, color="#95A5A6", linestyle="--", linewidth=0.9)
    excl_mask = merged["excludes_zero"].to_numpy(dtype=bool)

    for idx_row in range(len(merged)):
        r_val = float(merged.loc[idx_row, "full_r"])
        ci_lo = float(merged.loc[idx_row, "ci_lo"])
        ci_hi = float(merged.loc[idx_row, "ci_hi"])
        is_excl = bool(excl_mask[idx_row])
        color = NAVY if is_excl else SLATE
        face = NAVY if is_excl else "white"
        ax.plot([ci_lo, ci_hi], [idx_row, idx_row], color=color, linewidth=1.3 if is_excl else 0.9, alpha=0.9)
        ax.scatter(r_val, idx_row, color=color, facecolor=face, marker="o", s=30 if is_excl else 22, zorder=3)

    ax.scatter([], [], color=NAVY, facecolor=NAVY, marker="o", s=30, label=f"95% boot CI excludes 0 ({int(excl_mask.sum())}/32)")
    ax.scatter([], [], color=SLATE, facecolor="white", marker="o", s=24, label=f"95% boot CI includes 0 ({int((~excl_mask).sum())}/32)")
    ax.tick_params(axis="y", labelleft=False)
    ax.set_xlim(-0.98, 0.65)
    ax.set_xlabel("Haufe Forward Pattern r (Full-sample + 95% Bootstrap CI)")
    ax.set_title("B  Bootstrap Stability (1,000 Stratified Refits)", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=7.8)


def plot_panel_6cd_sips_scatter(
    ax,
    inputs: PlotInputs,
    sips_col: str,
    panel_title: str,
    xlabel: str,
    accent_color: str,
) -> tuple[int, float, float]:
    """Panel C/D: Mean-OOF CHR-P probability vs SIPS symptom severity."""
    chrp_mask = (inputs.oof_lr_df["y"] == 1).to_numpy()
    chrp_prob = inputs.oof_lr_df.loc[chrp_mask, "32_AllNonDup__M1-res"].to_numpy(dtype=float)

    valid = inputs.chrp_clinical_df[sips_col].notna().to_numpy()
    sips_vals = inputs.chrp_clinical_df.loc[valid, sips_col].to_numpy(dtype=float)
    prob_vals = chrp_prob[valid]
    rho, p_val = compute_partial_spearman(prob_vals, sips_vals, inputs.chrp_confounds[valid])

    ax.axhline(0.50, color="#95A5A6", linestyle="--", linewidth=0.9, zorder=0)
    ax.scatter(sips_vals, prob_vals, color=accent_color, alpha=0.65, s=26, edgecolors="white", linewidth=0.4)
    slope, intercept = np.polyfit(sips_vals, prob_vals, 1)
    x_line = np.linspace(sips_vals.min(), sips_vals.max(), 50)
    ax.plot(x_line, slope * x_line + intercept, color=INK, linestyle="-", linewidth=1.3, alpha=0.75)

    ax.set_ylim(0.28, 0.72)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean OOF P(CHR-P)")
    ax.set_title(panel_title, loc="left", fontweight="bold", pad=10)
    ax.text(
        0.04, 0.94,
        f"n = {int(valid.sum())}\nPartial ρ = {rho:+.3f}\np = {p_val:.3f}",
        transform=ax.transAxes, va="top", fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": LIGHT_GRAY, "alpha": 0.9},
    )
    return int(valid.sum()), rho, p_val


def build_figure6(inputs: PlotInputs, raw_weights_df: pd.DataFrame) -> plt.Figure:
    merged = (
        inputs.haufe_df.merge(raw_weights_df, on="feature", how="left")
        .sort_values("full_r", ascending=True)
        .reset_index(drop=True)
    )

    with mpl.rc_context(PLOT_RC):
        fig = plt.figure(figsize=(12.5, 9.2), layout="constrained")
        gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.35, 1.15], height_ratios=[1, 1])

        ax_a = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[:, 1], sharey=ax_a)
        ax_c = fig.add_subplot(gs[0, 2])
        ax_d = fig.add_subplot(gs[1, 2])

        plot_panel_6a_weights_vs_haufe(ax_a, merged)
        plot_panel_6b_bootstrap_stability(ax_b, merged)
        plot_panel_6cd_sips_scatter(
            ax_c, inputs, "SIPS_P_total",
            "C  CHR-P Mean-OOF Prob. vs. SIPS-P", "SIPS Positive Total Score", NAVY,
        )
        plot_panel_6cd_sips_scatter(
            ax_d, inputs, "SIPS_N_total",
            "D  CHR-P Mean-OOF Prob. vs. SIPS-N", "SIPS Negative Total Score", TEAL,
        )
    return fig


# ---------------------------------------------------------------------------
# 4. Save Figures and Legends
# ---------------------------------------------------------------------------

def save_figure_bundle(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Export 300 DPI PNG and vector PDF."""
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def write_legends(inputs: PlotInputs, out_dir: Path) -> None:
    """Write AMA/neuroimaging-style legends dynamically formatted from verified CSVs."""
    lr_res = inputs.lr_summary[(inputs.lr_summary["feature_set"] == "32_AllNonDup") & (inputs.lr_summary["block"] == "M1-res")].iloc[0]
    svm_res = inputs.svm_xgb_summary[(inputs.svm_xgb_summary["model"] == "RBF_SVM") & (inputs.svm_xgb_summary["block"] == "M1-res")].iloc[0]
    xgb_res = inputs.svm_xgb_summary[(inputs.svm_xgb_summary["model"] == "XGBoost") & (inputs.svm_xgb_summary["block"] == "M1-res")].iloc[0]

    perm = inputs.label_perm_summary
    hamdan = inputs.hamdan_perm_df["repeat_auc"].to_numpy(dtype=float)

    haufe_sorted = inputs.haufe_df.sort_values("full_r", ascending=True).reset_index(drop=True)
    n_excl = int(haufe_sorted["excludes_zero"].sum())
    top1 = haufe_sorted.iloc[0]
    top2 = haufe_sorted.iloc[1]

    sips_p_rho, sips_p_p = float(lr_res["sips_p_partial_rho"]), float(lr_res["sips_p_partial_p"])
    sips_n_rho, sips_n_p = float(lr_res["sips_n_partial_rho"]), float(lr_res["sips_n_partial_p"])
    n_sips_p = int(inputs.chrp_clinical_df["SIPS_P_total"].notna().sum())
    n_sips_n = int(inputs.chrp_clinical_df["SIPS_N_total"].notna().sum())

    def fmt_minus(val: float) -> str:
        return f"{val:.3f}".replace("-", "−")

    text = f"""# Figure Legends (Repeated Stratified 10-Fold × 10 Repeats · 32_AllNonDup)

## Figure 5. Classification performance and robustness to covariate adjustment
**(A)** Out-of-fold classification performance (ROC-AUC) across three classifier families (L2-regularized logistic regression [primary], RBF SVM, and regularized XGBoost) using all 32 non-duplicate hierarchical language-network asymmetry (`L − R`) features in CHR-P (*n* = 96) vs. HC (*n* = 91; total *N* = 187). Hollow markers denote non-residualized brain features (`M1`) and filled markers denote features residualized strictly within each training fold for age, sex, mean FD, and site (`M1-res`, cross-validated confound regression). Error bars indicate ± 1 SD across 10 repeated stratified 10-fold CV splits (reflecting split variability rather than population confidence intervals). The shaded band marks the single-feature expected AUC benchmark $\\Phi(|d|/\\sqrt{{2}}) = {BENCHMARK_AUC_LOW:.3f}\\text{{–}}{BENCHMARK_AUC_HIGH:.3f}$ implied by the Lv3 univariate effects under equal-variance normality. Classification performance was consistently higher after covariate adjustment across all three classifiers (`M1-res`: L2 LR {lr_res['repeat_auc_mean']:.3f} ± {lr_res['repeat_auc_sd']:.3f}, RBF SVM {svm_res['repeat_auc_mean']:.3f} ± {svm_res['repeat_auc_sd']:.3f}, XGBoost {xgb_res['repeat_auc_mean']:.3f} ± {xgb_res['repeat_auc_sd']:.3f}).
**(B)** Label permutation test ({int(perm['n_perm']):,} full nested repeated 10×10 CV refits) for primary `M1-res` L2 LR (null mean = {perm['null_repeat_mean']:.3f}, SD = {perm['null_repeat_sd']:.3f}; 95th percentile = {perm['null_repeat_q95']:.3f}; observed Repeat-Mean AUC = {perm['obs_repeat_auc']:.3f}, *p* = {perm['p_perm_repeat']:.3f}; Mean-OOF AUC = {perm['obs_mean_oof_auc']:.3f}, *p* = {perm['p_perm_oof']:.3f}).
**(C)** Hamdan-inspired diagnostic feature-shuffling check ({len(hamdan)} full nested repeated 10×10 CV refits) permuting brain feature rows while preserving the empirical association between covariates and group labels (null mean = {hamdan.mean():.3f}, SD = {hamdan.std(ddof=1):.3f}; 95th percentile = {np.quantile(hamdan, 0.95):.3f}), providing no clear evidence of residualization-induced confound leakage.

## Figure 6. Interpretation of predictive patterns and clinical associations
**(A)** Comparison of full-sample standardized raw L2 logistic regression weights (unit-max-scaled, orange squares) and Haufe forward activation patterns (*r*, navy circles) across all 32 `M1-res` features, illustrating how forward transformation accounts for inter-feature covariance among hierarchical graph metrics.
**(B)** Bootstrap stability of Haufe forward patterns across 1,000 stratified bootstrap refits (full-sample point estimate with 95% percentile bootstrap CI). {n_excl} of {len(haufe_sorted)} features exhibited bootstrap 95% CIs excluding zero (filled navy circles, all negative—indicating reduced leftward asymmetry associated with CHR-P classification), led by {top1['label']} (*r* = {fmt_minus(top1['full_r'])}, 95% CI [{fmt_minus(top1['ci_lo'])}, {fmt_minus(top1['ci_hi'])}]) and {top2['label']} (*r* = {fmt_minus(top2['full_r'])}, 95% CI [{fmt_minus(top2['ci_lo'])}, {fmt_minus(top2['ci_hi'])}]).
**(C–D)** Within-CHR-P associations between individual mean OOF probability from primary `M1-res` L2 LR and SIPS positive (*n* = {n_sips_p}, partial Spearman $\\rho$ = {fmt_minus(sips_p_rho)}, *p* = {sips_p_p:.3f}) and negative (*n* = {n_sips_n}, partial Spearman $\\rho$ = {fmt_minus(sips_n_rho)}, *p* = {sips_n_p:.3f}) symptom severity controlling for age, sex, mean FD, and site. Individual classification scores were not significantly associated with current symptom severity.
"""
    (out_dir / "Legends_Repeated10x10.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Figures 5 & 6 for Repeated 10x10 CV.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory with precomputed ML CSVs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write figures & legends.")
    args = parser.parse_args()

    out_dir = resolve_output_dir(args.output_dir)
    input_dir = args.input_dir if args.input_dir is not None else out_dir

    inputs = load_plot_inputs(input_dir)
    raw_weights_df = compute_full_sample_raw_weights()

    fig5 = build_figure5(inputs)
    save_figure_bundle(fig5, out_dir, "Figure5_Repeated10x10_Classification")

    fig6 = build_figure6(inputs, raw_weights_df)
    save_figure_bundle(fig6, out_dir, "Figure6_Repeated10x10_Haufe_Clinical")

    write_legends(inputs, out_dir)
    print(f"Generated Figure 5, Figure 6, and Legends_Repeated10x10.md in {out_dir}")


if __name__ == "__main__":
    main()
