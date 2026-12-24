# Statistical Analyses (R)

This folder contains the modular R workflow for sample characteristics, hierarchical language network asymmetry (Lv3 → Lv1), within-CHR-P symptom associations, sensitivity analyses, and publication figures.

## Script Guide

| Script | Role |
| --- | --- |
| `00_config_and_utils.R` | Shared constants, relative path resolution (`THESIS_DATA`), BH-FDR, and I/O helpers |
| `01_data_loader.R` | Cohort loader (*N* = 200) and primary CHR-P vs. HC subsetting (*N* = 187) |
| `02_table1.R` | Sample demographics and clinical summaries (Table 1) |
| `03_language_asymmetry.R` | Hierarchical Lv3/Lv2/Lv1 asymmetry and Lv3 hemisphere follow-up models |
| `04_symptoms_and_ancova.R` | Within-CHR-P symptom associations and 4-group ANCOVA |
| `05_sensitivity_models.R` | Subject-clustered HC1 sandwich SEs and joint Lv3 linear mixed models |
| `06_figures.R` | Publication figures (`ggplot2` + `patchwork`) |
| `run_all.R` | Main entry point (reproduces primary tables and figures at `Th03`) |
| `run_threshold_sensitivity.R` | Proportional threshold sensitivity across `Th02`, `Th03`, and `Th04` |

## Usage

```bash
Rscript 01_statistics/run_all.R
Rscript 01_statistics/run_threshold_sensitivity.R
```

See [`data/README.md`](../data/README.md) for expected input files and `THESIS_DATA` configuration.
