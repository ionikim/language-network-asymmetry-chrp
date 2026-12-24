"""Shared configuration, feature definitions, and path helpers for the ML pipeline.

Data root defaults to `<repo_root>/data` (override via `THESIS_DATA`).
Output directory defaults to `<repo_root>/analysis_results/ml` (override via `ML_OUTPUT`).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("THESIS_DATA", "").strip() or (PROJECT_ROOT / "data"))
GRAPH_CSV = DATA_ROOT / "graph_GSfix" / "combat_graph_dataset_3group_Th03.csv"
CLINICAL_DIR = DATA_ROOT / "clinical"
COCO_XLSX = CLINICAL_DIR / "demographics_first_cohort.xlsx"
FETZ_XLSX = CLINICAL_DIR / "Demographic_FETZ_open.xlsx"
XGB_COMPAT_DIR = PROJECT_ROOT / "analysis_results" / "xgb_compat"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "analysis_results" / "ml"
REFERENCE_OUTPUT_DIR = PROJECT_ROOT / "analysis_results" / "ml_reference"

# Experiment & CV constants
SEED_MAIN = 42
SEED_HAMDAN = 2026
N_REPEATS = 10
N_OUTER_FOLDS = 10
N_INNER_FOLDS = 5
N_LABEL_PERMUTATIONS = 1000
N_BOOTSTRAP_REFITS = 1000
N_HAMDAN_SHUFFLES = 100
DEFAULT_N_JOBS = 7

C_GRID: list[float] = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]

# Expected sample sizes for basic data checks
EXPECTED_N_ALL = 200
EXPECTED_N_PRIMARY = 187
EXPECTED_N_CHRP = 96
EXPECTED_N_HC = 91
EXPECTED_N_FEP = 13

# Primary 4 graph metrics
LOCAL_METRICS = ["L_density", "L_clustering_coef_b"]
GLOBAL_METRICS = ["G_nodal_efficiency_b", "G_eigen_centrality_b"]
PRIMARY4_METRICS = LOCAL_METRICS + GLOBAL_METRICS

METRIC_SHORT = {
    "L_density": "L-Dens",
    "L_clustering_coef_b": "L-Clust",
    "G_nodal_efficiency_b": "G-NodalEff",
    "G_eigen_centrality_b": "G-Eigen",
}

# Module names matching combat_graph_dataset_3group_Th03.csv columns
LV1_MODULES = [
    "Lv1_WordRecognition",
    "Lv1_SemanticProcessing",
    "Lv1_SyntaticProcessing",
    "Lv1_AcousticLanguage",
    "Lv1_MotoricLanguage",
]
LV2_MODULES_NON_DUP = [
    "Lv2_Wordprocessing",
    "Lv2_LanguageSensory",
]  # Lv2_LanguageMotor == Lv1_MotoricLanguage (exact duplicate, r = 1.0)
LV3_MODULES = ["Lv3_Language"]
ALL_NON_DUP_MODULES = LV1_MODULES + LV2_MODULES_NON_DUP + LV3_MODULES

MODULE_LABELS = {
    "Lv1_WordRecognition": "Lv1 Word Rec.",
    "Lv1_SemanticProcessing": "Lv1 Semantic",
    "Lv1_SyntaticProcessing": "Lv1 Syntactic",
    "Lv1_AcousticLanguage": "Lv1 Acoustic",
    "Lv1_MotoricLanguage": "Lv1 Motoric",
    "Lv2_Wordprocessing": "Lv2 Word Proc.",
    "Lv2_LanguageSensory": "Lv2 Lang. Sensory",
    "Lv3_Language": "Lv3 Hemisphere",
}

PRIMARY_26_PAIRS = (
    [(m, mod) for m in LOCAL_METRICS for mod in ALL_NON_DUP_MODULES]
    + [(m, mod) for m in GLOBAL_METRICS for mod in LV1_MODULES]
)
SENSITIVITY_32_PAIRS = [
    (m, mod) for m in PRIMARY4_METRICS for mod in ALL_NON_DUP_MODULES
]


def lr_col_name(metric: str, module: str) -> str:
    return f"{metric}__{module}__LR"


def hemi_col_name(metric: str, module: str, hemi: str) -> str:
    return f"{metric}__{module}_{hemi}"


def pretty_feature_name(col: str) -> str:
    """Return human-readable label for a feature column."""
    static_labels = {
        "age": "Age",
        "sex": "Sex (Female)",
        "mean_FD": "Mean FD",
        "site_FETZ": "Site (FETZ)",
    }
    if col in static_labels:
        return static_labels[col]

    parts = col.split("__")
    if len(parts) == 3 and parts[2] == "LR":
        metric, module = parts[0], parts[1]
        return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(module, module)} (L-R)"
    if len(parts) == 2:
        metric, mod_hemi = parts
        if mod_hemi.endswith("_Left"):
            module = mod_hemi[:-5]
            return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(module, module)} (L)"
        if mod_hemi.endswith("_Right"):
            module = mod_hemi[:-6]
            return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(module, module)} (R)"
    return col


PRIMARY_26_COLS = [lr_col_name(m, mod) for m, mod in PRIMARY_26_PAIRS]
SENSITIVITY_32_COLS = [lr_col_name(m, mod) for m, mod in SENSITIVITY_32_PAIRS]
LV1_20_COLS = [lr_col_name(m, mod) for m in PRIMARY4_METRICS for mod in LV1_MODULES]
SEPARATE_LR_52_COLS = [
    hemi_col_name(m, mod, hemi)
    for m, mod in PRIMARY_26_PAIRS
    for hemi in ("Left", "Right")
]
CONFOUND_COLS = ["age", "sex", "mean_FD", "site_FETZ"]

FEATURE_SET_SPECS: list[tuple[str, list[str]]] = [
    ("32_AllNonDup", SENSITIVITY_32_COLS),
    ("26_MultiScale", PRIMARY_26_COLS),
    ("20_Lv1_Only", LV1_20_COLS),
]


def pin_blas_threads() -> None:
    """Limit BLAS/OpenMP threads to 1 when running parallel joblib workers."""
    for var_name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var_name] = "1"


def resolve_output_dir(override: str | Path | None = None) -> Path:
    """Resolve and create the ML output directory (respecting ML_OUTPUT env var)."""
    if override is not None:
        out_dir = Path(override)
    else:
        env_val = os.environ.get("ML_OUTPUT", "").strip()
        out_dir = Path(env_val) if env_val else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir
