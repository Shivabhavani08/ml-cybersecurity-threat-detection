# Methodology

The experiment uses the official UNSW-NB15 predefined train/test partitions for binary classification of normal versus attack traffic. The target is `label`. The fields `attack_cat` and `id` are excluded from predictors to prevent target leakage and spurious identifier effects. Numerical variables receive median imputation and standardization. Categorical variables receive most-frequent imputation and one-hot encoding. The preprocessing transformer is fit only on the training set.

Three models are evaluated: Logistic Regression, Random Forest, and XGBoost. F1 is the primary model-selection metric because intrusion detection must balance false negatives and false positives. Accuracy, precision, recall, ROC-AUC, and PR-AUC are secondary metrics. Bootstrap confidence intervals are generated for all metrics.

SHAP is used for tree-model explanations on a reproducible test-set sample. The best model by F1 generates attack probabilities. Those probabilities are converted to a 0-100 risk score and four policy-defined risk levels. Recommended actions are decision-support labels, not autonomous security actions.
