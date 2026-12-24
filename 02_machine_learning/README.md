# Machine Learning Classification (Python)

This folder contains the Python pipeline for repeated nested cross-validation classification (32 asymmetry features at proportional threshold `Th03`), model comparisons (L2 logistic regression, RBF-SVM, XGBoost), and Haufe activation pattern interpretation.

## Script Guide

| Script | Role |
| --- | --- |
| `ml_config.py` | Feature definitions, CV constants, and relative path resolution (`THESIS_DATA`) |
| `ml_core.py` | Nested CV pipelines, residualization, permutation/bootstrap inference, and Haufe patterns |
| `ml_data_loader.py` | Cohort and 32-feature asymmetry dataset loader |
| `01_run_repeated_lr.py` | Repeated 10x10 nested CV for L2 logistic regression across feature sets |
| `02_run_repeated_svm_xgb.py` | Repeated 10x10 nested CV for RBF-SVM and XGBoost |
| `03_run_model.py` | Label permutation tests, bootstrap CIs, and Haufe activation patterns |
| `04_run_hamdan_check.py` | Confound-preserving feature-shuffling check (following Hamdan et al., 2023) |
| `05_make_figures.py` | Classification and Haufe interpretation figures |

## Usage

```bash
pip install -r requirements.txt
python 02_machine_learning/01_run_repeated_lr.py
python 02_machine_learning/02_run_repeated_svm_xgb.py
python 02_machine_learning/03_run_model.py
```

See [`data/README.md`](../data/README.md) for expected input files and `THESIS_DATA` configuration.
