from pathlib import Path
import pandas as pd

TRAIN_NAME = "UNSW_NB15_training-set.csv"
TEST_NAME = "UNSW_NB15_testing-set.csv"

def load_unsw_nb15(data_dir="data/raw"):
    data_path = Path(data_dir)
    train_path = data_path / TRAIN_NAME
    test_path = data_path / TEST_NAME
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing UNSW-NB15 files. Expected {train_path} and {test_path}. "
            "Download them from https://research.unsw.edu.au/projects/unsw-nb15-dataset"
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)

def validate_dataset(train, test):
    for name, df in [("training", train), ("testing", test)]:
        missing = {"label", "attack_cat"} - set(df.columns)
        if missing:
            raise ValueError(f"{name} dataset missing columns: {sorted(missing)}")
        if not set(df["label"].dropna().unique()).issubset({0, 1}):
            raise ValueError(f"{name} label must contain only 0/1")
