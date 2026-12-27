# Graph-Theoretical Language Network Asymmetry and Machine Learning Classification in Clinical High Risk for Psychosis

| Field | Details |
| --- | --- |
| **Degree** | Specialized Master in Digital Neuroscience |
| **Institution** | University of Fribourg |
| **Supervision** | Yosuke Morishima (University of Bern), Petra Vetter (University of Fribourg) |
| **Status** | Final Thesis Package |

This repository accompanies a Master's thesis combining hierarchical graph-theoretical analysis and nested leave-one-out cross-validation (Nested LOOCV) machine learning to investigate resting-state fMRI language network asymmetry (`L − R`) in individuals at clinical high risk for psychosis (CHR-P; *n* = 96) compared with healthy controls (HC; *n* = 91; *N* = 187) across two acquisition sites (`CocoPsy`, `FETZ`).

---

## Research Questions

1. **Group-Level Hierarchical Asymmetry (Lv3 → Lv1).** How does hierarchical resting-state language network asymmetry (`L − R`) differ between CHR-P (*n* = 96) and HC (*n* = 91) under unified covariate adjustment (`age + sex + mean FD + site`), and can whole-network differences be localized to a single hemisphere?
2. **Individual-Level Classification & SHAP Explainability.** Do the 32 non-duplicate hierarchical `L − R` features distinguish CHR-P from HC above chance after in-fold linear covariate residualization under Nested LOOCV (`L2 LR` primary; `RBF SVM` & `XGBoost` comparators), and which local/global network features drive primary `L2 LR` predictions under exact out-of-fold interventional LinearSHAP?
3. **Clinical Symptom Coupling.** Within CHR-P, are held-out classification scores associated with continuous SIPS positive and negative symptom severity?

---

## Analysis Pipeline

```mermaid
flowchart TD
    A["Multi-Site Resting-State fMRI (N = 187: 91 HC, 96 CHR-P)"] --> B["MATLAB Preprocessing (SPM12)<br/>ComBat Harmonization & ModuleGraphTB (Th03)"]
    B --> C["Hemispheric Asymmetry (Left − Right)<br/>Local: Density, Clustering Coefficient<br/>Global: Nodal Global Efficiency, Eigenvector Centrality"]
    C --> D["Stage 1: Statistics (R · 1_statistics/)<br/>Table 1, 4-Covariate Lv3–Lv1 Models, Figures 2–3"]
    C --> E["Stage 2: Machine Learning (Python · 2_machine_learning/)<br/>32-Feature Nested LOOCV (LR, RBF SVM, XGBoost)<br/>1,000-Perm Test & Exact OOF LinearSHAP (Figures 4–5)"]
    D --> F["Summary Tables & Publication Figures"]
    E --> F
```

---

## Key Figures

### Figure 4 · Classification Performance & Validation (32-Feature Nested LOOCV)
![Figure 4 Classification](figures/Figure4_Classification.png)

### Figure 5 · Primary L2 LR Out-of-Fold LinearSHAP (Local & Global Metrics)
![Figure 5 SHAP Explainability](figures/Figure5_SHAP_Explainability.png)

*(Full publication legends are provided in [`figures/Legends_Final_Figures_4_5.md`](figures/Legends_Final_Figures_4_5.md).)*

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── utils/
│   └── paths.py                    # Single source of truth for relative input/output paths
├── 1_statistics/                   # Stage 1 (R): Table 1, 4-covariate asymmetry, Figures 2–3
│   ├── 00_data_loader.R
│   ├── inputs.R
│   ├── 1.1_table1.R
│   ├── 1.2_asymmetry_4cov.R
│   └── 1.3_figures_2_3.R
├── 2_machine_learning/             # Stage 2 (Python): 32-feature Nested LOOCV, inference, SHAP
│   ├── colormaps.py                # Unified muted academic palette & colormaps
│   ├── config.py                   # Feature sets, confounds, pre-specified hyperparameter grids
│   ├── data_loader.py              # Dataset loader with structural integrity assertions
│   ├── ml_core.py                  # Shared leakage-free CVCR preprocessing & model scoring
│   ├── 2.1_train_nested_loocv.py   # 187-fold Nested LOOCV (L2 LR, RBF SVM, XGBoost)
│   ├── 2.2_inference.py            # Bootstrap CIs, Paired DeLong, SIPS, 1,000-refit permutation
│   ├── 2.3_shap_lr.py              # Exact analytical OOF LinearSHAP (Primary L2 LR)
│   └── 2.4_figures_4_5.py          # Figure 4 (Classification) & Figure 5 (SHAP) + Legends
├── figures/                        # Finalized Figures 2–5 (PNG/PDF) and figure legends
├── data/README.md                  # Expected input schema for authorized researchers
└── docs/third-party.md             # Third-party MATLAB tools & local adaptations
```

---

## Reproducing the Analyses

Once authorized study data are placed according to [`data/README.md`](data/README.md):

```bash
# Stage 1: Statistical analyses & Figures 2–3 (R)
Rscript 1_statistics/1.1_table1.R
Rscript 1_statistics/1.2_asymmetry_4cov.R
Rscript 1_statistics/1.3_figures_2_3.R

# Stage 2: 32-feature Nested LOOCV, inference, SHAP & Figures 4–5 (Python)
pip install -r requirements.txt
python 2_machine_learning/2.1_train_nested_loocv.py all
python 2_machine_learning/2.2_inference.py all 1000
python 2_machine_learning/2.3_shap_lr.py
python 2_machine_learning/2.4_figures_4_5.py
```

---

## Data Availability & Credits

- **Data availability:** Participant-level clinical, neuroimaging, and out-of-fold prediction files are excluded from this repository via strict allow-list [`.gitignore`](.gitignore) in accordance with institutional ethics and data-protection requirements. See [`data/README.md`](data/README.md) for the expected file schema.
- **Software credits:** MATLAB preprocessing, site harmonization, and graph-theory computations rely on **SPM12**, **ComBat** (Johnson et al., 2007), **Brain Connectivity Toolbox** (Rubinov & Sporns, 2010), and **ModuleGraphTB** (Morishima et al., 2025, *Network Neuroscience*). See [`docs/third-party.md`](docs/third-party.md) for details.
