# Machine Learning-Based Cybersecurity Threat Detection Using Data Analytics for Strategic Decision-Making

## Purpose
Reproducible experimental pipeline for the DBA research topic. It connects cybersecurity threat detection with data analytics, explainable AI, risk scoring, and strategic decision support.

## Dataset
UNSW-NB15 official predefined partitions. Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the UNSW research page and place them in `data/raw/`.

## Models
- Logistic Regression baseline
- Random Forest
- XGBoost

## Outputs
The single command `python run_experiment.py` creates model metrics, bootstrap confidence intervals, confusion matrices, ROC/PR curves, SHAP explanations, feature importance, attack-category analysis, risk distribution, and decision-intelligence tables.

## Decision layer
Predicted attack probability is mapped to a 0-100 risk score and policy-defined Low/Medium/High/Critical bands. The resulting recommendation is intended as decision support and requires human validation for high-impact actions.

## Reproducibility
Random seed is 42. Package versions and execution metadata are stored in `results/run_metadata.json`.
