# Graph-Theoretical Language Network Asymmetry and Machine Learning Classification in Clinical High Risk for Psychosis

| Field | Details |
| --- | --- |
| **Degree** | Specialized Master in Digital Neuroscience |
| **Institution** | University of Fribourg |
| **Supervision** | Yosuke Morishima (University of Bern), Petra Vetter (University of Fribourg) |
| **Status** | In progress |

This repository accompanies a Master's thesis combining hierarchical graph-theoretical analysis and machine learning classification to investigate resting-state fMRI language network asymmetry and symptom severity in individuals at clinical high risk for psychosis (CHR-P) across two acquisition sites.

---

## Research Questions

1. **Group Differences (Lv3 → Lv1).** How does hierarchical resting-state language network asymmetry differ between CHR-P (*n* = 96) and healthy controls (HC, *n* = 91)?
2. **Symptom Coupling.** Within the CHR-P group, how does language network asymmetry relate to positive and negative symptom severity?
3. **Multivariate Classification & Interpretation.** How well do multivariate asymmetry patterns distinguish CHR-P from HC within this harmonized sample, and which features drive classification (Haufe activation patterns)?

---

## Analysis Pipeline

```mermaid
flowchart TD
    A["Multi-Site Resting-State fMRI (N = 200)"] --> B["MATLAB Preprocessing (SPM12)<br/>ComBat Harmonization & ModuleGraphTB"]
    B --> C["Hemispheric Asymmetry (Left - Right)<br/>Local: Density, Clustering Coefficient<br/>Global: Nodal Efficiency, Eigenvector Centrality"]
    C --> D["Track A: Statistical Analyses (R)<br/>Group Differences (Lv3-Lv1), Symptom Associations,<br/>& Sensitivity Checks (Th02-Th04)"]
    C --> E["Track B: Machine Learning (Python)<br/>Repeated Nested CV (LR, RBF-SVM, XGBoost)<br/>& Haufe Activation Patterns"]
    D --> F["Summary Tables & Figures"]
    E --> F
```

---

## Study Details

> [!NOTE]
> - **Analytical framework:** Follows the hierarchical modular graph-theory framework of Morishima et al. (2025, *Network Neuroscience*), evaluating language network asymmetry across three nested scales (whole-network Lv3, subnetwork Lv2, and module Lv1).
> - **Cohort composition:** The harmonized dataset comprises *N* = 200 participants (96 CHR-P, 91 HC, and 13 with first-episode psychosis who contributed to ComBat site harmonization and were excluded from CHR-P vs. HC classification).
> - **Asymmetry convention:** Computed as Left minus Right hemisphere across four graph measures — **local metrics** (density, clustering coefficient) and **global metrics** (nodal efficiency, eigenvector centrality); positive values indicate leftward asymmetry.
> - **Thresholding:** Primary analyses use a proportional threshold of 0.30 (`Th03`), with sensitivity checks across `Th02` and `Th04`.

---

## Repository Guide

| Path | Contents |
| --- | --- |
| [`01_statistics/`](01_statistics/) | R scripts for sample characteristics, hierarchical group differences in asymmetry, symptom associations, sensitivity checks, and figures |
| [`02_machine_learning/`](02_machine_learning/) | Python scripts for repeated nested-CV classification (32 features at `Th03`), model comparisons, and Haufe interpretation |
| [`data/README.md`](data/README.md) | Expected input layout for researchers with authorized access to the study dataset |
| [`docs/third-party.md`](docs/third-party.md) | MATLAB preprocessing & graph-analysis tools (SPM12, ComBat, Brain Connectivity Toolbox, ModuleGraphTB) and local adaptations |
| [`requirements.txt`](requirements.txt) | Python package dependencies |

### Reproducing the Analyses

Once authorized study data are placed according to [`data/README.md`](data/README.md):

```bash
# 1. Statistical analyses & main figures (R)
Rscript 01_statistics/run_all.R
Rscript 01_statistics/run_threshold_sensitivity.R

# 2. Classification & interpretability (Python)
pip install -r requirements.txt
python 02_machine_learning/01_run_repeated_lr.py
python 02_machine_learning/02_run_repeated_svm_xgb.py
python 02_machine_learning/03_run_model.py
```

---

## Data Availability & Credits

- **Data availability:** Participant-level clinical and neuroimaging data are excluded from this repository in accordance with institutional ethics and data-protection requirements. See [`data/README.md`](data/README.md) for the expected file schema.
- **Software credits:** MATLAB preprocessing, site harmonization, and graph-theory computations rely on the following tools (see [`docs/third-party.md`](docs/third-party.md) for local adaptations):
  - **SPM12** — resting-state fMRI preprocessing
  - **ComBat** (Johnson et al., 2007) — multi-site functional connectivity harmonization
  - **Brain Connectivity Toolbox (BCT)** (Rubinov & Sporns, 2010) — graph-theoretical network metrics
  - **ModuleGraphTB** (Yosuke Morishima; Morishima et al., 2025, *Network Neuroscience*) — hierarchical modular graph construction and analysis
