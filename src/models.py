from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def build_models(seed=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=24, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, min_child_weight=2, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=seed)
    }
