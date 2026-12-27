"""Shared ML configuration: feature sets, confound names, display labels, and pre-specified grids."""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

# Ensure final/ is importable so utils.paths works from any working directory.
_FINAL_DIR = Path(__file__).resolve().parents[1]
if str(_FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_FINAL_DIR))

from utils.paths import (  # noqa: E402
    COCO_XLSX,
    FETZ_COV_XLSX,
    FETZ_XLSX,
    FIGURES_DIR,
    GRAPH_CSV,
    ML_OUT_DIR,
    THESIS_ROOT,
    XGB_COMPAT_DIR,
)

# --- Reproducibility & CV Constants ---
SEED = 42
INNER_CV_SPLITS = 5
N_BOOT = 2000

# --- Primary Graph Metrics & Hierarchical Modules ---
LOCAL_METRICS = ["L_density", "L_clustering_coef_b"]
GLOBAL_METRICS = ["G_nodal_efficiency_b", "G_eigen_centrality_b"]
PRIMARY4_METRICS = LOCAL_METRICS + GLOBAL_METRICS

METRIC_LABELS = {
    "L_density": "Local Density",
    "L_clustering_coef_b": "Local Clustering",
    "G_nodal_efficiency_b": "Global Nodal Eff.",
    "G_eigen_centrality_b": "Global Eigenvector",
}

METRIC_SHORT = {
    "L_density": "L-Dens",
    "L_clustering_coef_b": "L-Clust",
    "G_nodal_efficiency_b": "G-NodalEff",
    "G_eigen_centrality_b": "G-Eigen",
}

# Exact module suffixes as stored in combat_graph_dataset_3group_Th03.csv
LV1_MODULES = [
    "Lv1_WordRecognition",
    "Lv1_SemanticProcessing",
    "Lv1_SyntaticProcessing",
    "Lv1_AcousticLanguage",
    "Lv1_MotoricLanguage",
]
# Lv2_LanguageMotor == Lv1_MotoricLanguage (r = 1.0 exact duplicate) -> excluded.
LV2_MODULES_NON_DUP = [
    "Lv2_Wordprocessing",
    "Lv2_LanguageSensory",
]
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


def lr_col_name(metric: str, module: str) -> str:
    return f"{metric}__{module}__LR"


def hemi_col_name(metric: str, module: str, hemi: str) -> str:
    return f"{metric}__{module}_{hemi}"


def pretty_feature_name(col: str) -> str:
    """Return a human-readable display label for a feature or confound column."""
    confound_labels = {
        "age": "Age",
        "sex": "Sex (Female)",
        "mean_FD": "Mean FD",
        "site_FETZ": "Site (FETZ)",
    }
    if col in confound_labels:
        return confound_labels[col]
    parts = col.split("__")
    if len(parts) == 3 and parts[2] == "LR":
        metric, module = parts[0], parts[1]
        return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(module, module)} (L-R)"
    if len(parts) == 2:
        metric, mod_hemi = parts
        if mod_hemi.endswith("_Left"):
            return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(mod_hemi[:-5], mod_hemi[:-5])} (L)"
        if mod_hemi.endswith("_Right"):
            return f"{METRIC_SHORT.get(metric, metric)}: {MODULE_LABELS.get(mod_hemi[:-6], mod_hemi[:-6])} (R)"
    return col


# --- Feature Sets & Confounds ---
PRIMARY_26_PAIRS = (
    [(m, mod) for m in LOCAL_METRICS for mod in ALL_NON_DUP_MODULES]
    + [(m, mod) for m in GLOBAL_METRICS for mod in LV1_MODULES]
)
SENSITIVITY_32_PAIRS = [
    (m, mod) for m in PRIMARY4_METRICS for mod in ALL_NON_DUP_MODULES
]

PRIMARY_26_COLS = [lr_col_name(m, mod) for m, mod in PRIMARY_26_PAIRS]
SENSITIVITY_32_COLS = [lr_col_name(m, mod) for m, mod in SENSITIVITY_32_PAIRS]
SEPARATE_LR_52_COLS = [
    hemi_col_name(m, mod, h)
    for m, mod in PRIMARY_26_PAIRS
    for h in ("Left", "Right")
]
CONFOUND_COLS = ["age", "sex", "mean_FD", "site_FETZ"]

# --- Pre-Specified Nested LOOCV Models & Hyperparameter Grids ---
INPUT_BLOCKS = ["M1", "M1-res"]
MODEL_NAMES = ["LR", "RBF_SVM", "XGBoost"]

HYPERPARAM_GRIDS: dict[str, list] = {
    # L2 Logistic Regression (7 candidates): log-scale strong-to-weak L2 shrinkage
    "LR": [0.01, 0.05, 0.1, 0.5, 1, 5, 10],
    # RBF SVM (16 candidates): C < 1 excluded because all-bounded SVs trigger libsvm LOOCV intercept bug
    "RBF_SVM": list(product([1, 5, 10, 50], ["scale", 0.01, 0.05, 0.1])),
    # XGBoost (12 candidates): shallow depth (1 vs 2) + log-scale L2 leaf penalty + conservative rounds
    "XGBoost": list(product([1, 2], [1, 10, 50], [25, 50])),
}

XGB_FIXED_PARAMS: dict[str, object] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "eta": 0.10,
    "seed": SEED,
    "nthread": 1,
}

__all__ = [
    "ALL_NON_DUP_MODULES",
    "COCO_XLSX",
    "CONFOUND_COLS",
    "FETZ_COV_XLSX",
    "FETZ_XLSX",
    "FIGURES_DIR",
    "GLOBAL_METRICS",
    "GRAPH_CSV",
    "HYPERPARAM_GRIDS",
    "INNER_CV_SPLITS",
    "INPUT_BLOCKS",
    "LOCAL_METRICS",
    "LV1_MODULES",
    "LV2_MODULES_NON_DUP",
    "LV3_MODULES",
    "METRIC_LABELS",
    "METRIC_SHORT",
    "ML_OUT_DIR",
    "MODEL_NAMES",
    "MODULE_LABELS",
    "N_BOOT",
    "PRIMARY4_METRICS",
    "PRIMARY_26_COLS",
    "SEED",
    "SENSITIVITY_32_COLS",
    "SEPARATE_LR_52_COLS",
    "THESIS_ROOT",
    "XGB_COMPAT_DIR",
    "XGB_FIXED_PARAMS",
    "hemi_col_name",
    "lr_col_name",
    "pretty_feature_name",
]
