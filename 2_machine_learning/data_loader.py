"""Data loading, L-R asymmetry computation, clinical merge, and integrity assertions."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from config import (
    ALL_NON_DUP_MODULES,
    COCO_XLSX,
    CONFOUND_COLS,
    FETZ_COV_XLSX,
    FETZ_XLSX,
    GRAPH_CSV,
    PRIMARY4_METRICS,
    PRIMARY_26_COLS,
    SENSITIVITY_32_COLS,
    SEPARATE_LR_52_COLS,
    hemi_col_name,
    lr_col_name,
)


def _clean_subject_id(series: pd.Series) -> pd.Series:
    """Normalize numeric/string IDs (e.g., '1003.0' -> '1003') to match table1_clinical.R."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _load_graph_with_asymmetry() -> pd.DataFrame:
    """Load Th03 ComBat graph CSV, verify duplicates, and compute L - R asymmetry features."""
    graph_df = pd.read_csv(GRAPH_CSV)
    graph_df["site"] = graph_df["site"].astype(str).str.strip()
    graph_df["id_clean"] = graph_df["subject"].astype(str).str.split("_").str[0].str.strip()
    graph_df["site_FETZ"] = (graph_df["site"] == "FETZ").astype(float)

    # Integrity beacons: verify expected cohort size and exact Lv2_LanguageMotor duplicate.
    assert len(graph_df) == 200, f"Expected 200 subjects, got {len(graph_df)}"
    group_counts = graph_df["group_label"].value_counts().to_dict()
    assert group_counts == {"CHR-P": 96, "HC": 91, "FEP": 13}, f"Unexpected counts: {group_counts}"

    for metric in PRIMARY4_METRICS:
        for hemi in ("Left", "Right"):
            dup_diff = (
                graph_df[f"{metric}__Lv2_LanguageMotor_{hemi}"]
                - graph_df[f"{metric}__Lv1_MotoricLanguage_{hemi}"]
            ).abs().max()
            assert dup_diff < 1e-12, f"Expected exact duplicate for {metric} {hemi}, got diff={dup_diff}"

    # Compute L - R asymmetry columns for all 8 non-duplicate modules x 4 primary metrics.
    asymmetry_cols = {}
    for metric in PRIMARY4_METRICS:
        for module in ALL_NON_DUP_MODULES:
            left_col = hemi_col_name(metric, module, "Left")
            right_col = hemi_col_name(metric, module, "Right")
            asymmetry_cols[lr_col_name(metric, module)] = graph_df[left_col] - graph_df[right_col]

    graph_df = pd.concat([graph_df, pd.DataFrame(asymmetry_cols, index=graph_df.index)], axis=1)

    required_cols = CONFOUND_COLS + PRIMARY_26_COLS + SENSITIVITY_32_COLS + SEPARATE_LR_52_COLS
    missing_total = int(graph_df[required_cols].isna().sum().sum())
    assert missing_total == 0, f"Found {missing_total} missing values in required ML feature columns"
    return graph_df


def _extract_site_clinical(
    raw_df: pd.DataFrame,
    site_name: str,
    p_cols: list[str],
    n_cols: list[str],
    lang_map: dict[str, str],
) -> pd.DataFrame:
    """Extract standardized SIPS (P1-P5, N1-N6) and language (RWT, PPVT raw & PR) scores for one site."""
    out = pd.DataFrame({"id_clean": _clean_subject_id(raw_df["id"]), "site": site_name})

    p_frame = pd.DataFrame({f"P{i}": _to_numeric(raw_df[col]) for i, col in enumerate(p_cols, start=1)})
    n_frame = pd.DataFrame({f"N{i}": _to_numeric(raw_df[col]) for i, col in enumerate(n_cols, start=1)})

    # Require all items present for total score (matches rowSums() default na.rm=FALSE in R scripts).
    out["SIPS_P_total"] = p_frame.sum(axis=1, min_count=len(p_cols))
    out["SIPS_N_total"] = n_frame.sum(axis=1, min_count=len(n_cols))
    max_p = p_frame.max(axis=1, skipna=False)
    out["chrp_entry"] = np.where(
        max_p.isna(),
        None,
        np.where(max_p >= 6, "BLIPS", np.where(max_p >= 3, "APS", "non-APS")),
    )

    for target_col, source_col in lang_map.items():
        out[target_col] = _to_numeric(raw_df[source_col])

    return out


def _load_clinical_table() -> pd.DataFrame:
    """Load site-common SIPS, RWT, and PPVT scores matching table1_clinical.R & h3_language.R."""
    coco_raw = pd.read_excel(COCO_XLSX)
    fetz_raw = pd.read_excel(FETZ_XLSX, sheet_name="behavior")

    coco_lang = {
        "rwt_swords_raw": "rwt_swoerter_t",
        "rwt_animals_raw": "rwt_tierwoerter_t",
        "ppvt_raw": "ppvt_rohw_t",
        "rwt_swords_pr": "rwt_pr_swoerter_t",
        "rwt_animals_pr": "rwt_pr_tiere_t",
        "ppvt_pr": "ppvt_pr_t",
    }
    fetz_lang = {
        "rwt_swords_raw": "rwt_swords_t",
        "rwt_animals_raw": "rwt_animals_t",
        "ppvt_raw": "ppvt_rohw_t",
        "rwt_swords_pr": "rwt_pr_swords_t",
        "rwt_animals_pr": "rwt_pr_animals_t",
        "ppvt_pr": "ppvt_pr_t",
    }

    coco_clin = _extract_site_clinical(
        coco_raw,
        site_name="CocoPsy",
        p_cols=[f"sisop{i}_t" for i in range(1, 6)],
        n_cols=[f"sison{i}_t" for i in range(1, 7)],
        lang_map=coco_lang,
    )
    fetz_clin = _extract_site_clinical(
        fetz_raw,
        site_name="FETZ",
        p_cols=[f"sisop{i}" for i in range(1, 6)],
        n_cols=[f"sison{i}_t" for i in range(1, 7)],
        lang_map=fetz_lang,
    )
    clinical_df = pd.concat([coco_clin, fetz_clin], ignore_index=True)
    assert not clinical_df.duplicated(subset=["id_clean", "site"]).any(), "Duplicate clinical (id, site) keys"
    return clinical_df


def load_full_dataset() -> pd.DataFrame:
    """Return merged 200-subject DataFrame (graph + L-R asymmetry + confounds + clinical/language)."""
    graph_df = _load_graph_with_asymmetry()
    clinical_df = _load_clinical_table()
    merged = graph_df.merge(clinical_df, on=["id_clean", "site"], how="left", validate="one_to_one")
    assert len(merged) == 200, f"Merge altered row count: {len(merged)}"
    return merged


def split_hc_chrp_and_fep(full_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Split into primary binary classification cohort (HC=0, CHR-P=1; N=187) and FEP (n=13)."""
    main_df = full_df[full_df["group_label"].isin(["HC", "CHR-P"])].reset_index(drop=True)
    fep_df = full_df[full_df["group_label"] == "FEP"].reset_index(drop=True)
    y_chrp = (main_df["group_label"] == "CHR-P").astype(int).to_numpy()

    assert len(main_df) == 187 and int(y_chrp.sum()) == 96, "Unexpected HC/CHR-P split"
    assert len(fep_df) == 13, "Unexpected FEP count"
    return main_df, y_chrp, fep_df
