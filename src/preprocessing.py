import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DROP_COLUMNS = ["label", "attack_cat", "id"]

def prepare_features(train, test):
    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)
    X_train = train.drop(columns=[c for c in DROP_COLUMNS if c in train.columns])
    X_test = test.drop(columns=[c for c in DROP_COLUMNS if c in test.columns])
    categorical = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical = [c for c in X_train.columns if c not in categorical]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformer = ColumnTransformer([("num", num_pipe, numerical), ("cat", cat_pipe, categorical)], verbose_feature_names_out=False)
    X_train = transformer.fit_transform(X_train)
    X_test = transformer.transform(X_test)
    names = transformer.get_feature_names_out()
    return (pd.DataFrame(np.asarray(X_train, dtype=np.float32), columns=names),
            pd.DataFrame(np.asarray(X_test, dtype=np.float32), columns=names),
            y_train, y_test, transformer)
