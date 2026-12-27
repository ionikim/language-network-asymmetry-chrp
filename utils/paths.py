"""Centralized path definitions for the Final Thesis Package (Olivia Lecomte style)."""
from __future__ import annotations

from pathlib import Path

# --- Base Directories ---
FINAL_DIR = Path(__file__).resolve().parents[1]
THESIS_ROOT = FINAL_DIR.parent

# --- Input Data (Prefer repo-local data/ when cloned from GitHub; fallback to parent thesis/data/) ---
DATA_DIR = (FINAL_DIR / "data") if (FINAL_DIR / "data" / "graph_GSfix").exists() else (THESIS_ROOT / "data")
GRAPH_CSV = DATA_DIR / "graph_GSfix" / "combat_graph_dataset_3group_Th03.csv"
CLINICAL_DIR = DATA_DIR / "clinical"
COCO_XLSX = CLINICAL_DIR / "demographics_first_cohort.xlsx"
FETZ_XLSX = CLINICAL_DIR / "Demographic_FETZ_open.xlsx"
FETZ_COV_XLSX = CLINICAL_DIR / "FEPZ_covariates.xlsx"

# Optional project-local XGBoost compatibility package
XGB_COMPAT_DIR = THESIS_ROOT / "auc_review" / "xgb_compat"

# --- Final Outputs (All Written Inside final/) ---
TABLES_DIR = FINAL_DIR / "tables"
DEMOGRAPHICS_DIR = TABLES_DIR / "demographics"
ASYMMETRY_DIR = TABLES_DIR / "asymmetry_4cov"
ML_OUT_DIR = TABLES_DIR / "ml_loocv32"
FIGURES_DIR = FINAL_DIR / "figures"


def ensure_dirs() -> None:
    """Create all required output directories under final/."""
    for path in (DEMOGRAPHICS_DIR, ASYMMETRY_DIR, ML_OUT_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
