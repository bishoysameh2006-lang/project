"""Data loading with validation — fixes TotalCharges blank issue."""

import pandas as pd
from src.config import DATA_PATH, ID_COL, TARGET_COL


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Validate core columns exist
    expected = {ID_COL, TARGET_COL}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # Drop customerID if present (copy_of_project_2.py:28)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Fix TotalCharges: blank strings -> NaN -> numeric
    # copy_of_project_2.py:112 had .fillna(0) which biases tenure=0; we keep NaN for imputer
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # SeniorCitizen should be int
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    # Basic sanity checks
    assert df.shape[0] == 7043, f"Expected 7043 rows, got {df.shape[0]}"
    assert df["Churn"].nunique() == 2

    return df


def get_churn_distribution(df: pd.DataFrame) -> dict:
    counts = df[TARGET_COL].value_counts().to_dict()
    props = df[TARGET_COL].value_counts(normalize=True).to_dict()
    return {"counts": counts, "proportion": props}


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded: {df.shape}")
    print(df.dtypes.to_string())
    print(f"Missing TotalCharges (NaN): {df['TotalCharges'].isna().sum()}")
    print(f"Duplicated rows: {df.duplicated().sum()}")
    print(get_churn_distribution(df))
