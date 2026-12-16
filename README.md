# Language network asymmetry and symptom severity in individuals at clinical high risk for psychosis

This master's thesis used resting-state functional MRI from two sites to examine whether language network asymmetry differed between groups and whether it varied with symptom severity within the clinical high-risk group.

**Repository status.** This initial version documents the study design, analysis workflow and [Python dependencies](requirements.txt). Analysis scripts and a synthetic demo are pending review. Participant-level data are excluded.

## Research questions

1. **Group differences.** How does language network asymmetry differ between individuals at clinical high risk for psychosis (CHR-P, n = 96) and healthy controls (HC, n = 91)? We also compared the group effect across the language and default mode networks.
2. **Symptoms.** Within the CHR-P group, how does asymmetry relate to positive and negative symptom severity?
3. **Classification.** How well do multivariate asymmetry patterns distinguish CHR-P from HC within this harmonized sample?

## From connectivity to asymmetry

The study included 200 participants, including 13 with first-episode psychosis who contributed to harmonization and were excluded from the CHR-P versus HC classification.

1. **Upstream MATLAB processing.** We used ComBat to adjust functional connectivity for site effects and ModuleGraphTB to compute graph measures. See [software credits and adaptations](docs/third-party.md).
2. **Asymmetry.** We subtracted right-hemisphere values from left-hemisphere values for density, clustering coefficient, nodal efficiency and eigenvector centrality. Positive values indicate higher values on the left.
3. **Statistical analysis.** We tested group differences and examined symptom associations within CHR-P separately.
4. **Classification.** At a proportional threshold of 0.30, four measures across eight modules yielded 32 features. We compared logistic regression, an RBF support vector machine and XGBoost using nested cross-validation.

**Interpretation.** ComBat used group information from all 200 participants before cross-validation. The classification results describe discrimination within these harmonized data. They cannot establish performance in new participants or predict transition to psychosis.

## Repository guide

| Path | Contents |
| --- | --- |
| [01_statistics](01_statistics/) | Statistical analysis overview |
| [02_machine_learning](02_machine_learning/) | Classification and feature analysis overview |
| [data guide](data/README.md) | Expected inputs for researchers with access to the study data |
| [software credits](docs/third-party.md) | Upstream MATLAB tools and study-specific changes |

## Data availability

The study analyses require access to the clinical and graph data described in the [data guide](data/README.md).
