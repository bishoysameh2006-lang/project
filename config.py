from pathlib import Path

# Project root = one level above src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "rf_churn_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

# Features — single source of truth (unifies notebook Path A & Path B)
TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
ORDINAL_COL = ["Contract"]
ORDINAL_CATEGORIES = [["Month-to-month", "One year", "Two year"]]

NOMINAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
    "PaymentMethod",
]

# All feature columns expected in inference (order does not matter, pipeline handles it)
ALL_FEATURE_COLS = NUMERIC_COLS + ORDINAL_COL + NOMINAL_COLS

RANDOM_STATE = 42
TEST_SIZE = 0.2

# GridSearch hyperparams from notebook copy_of_project_2.py:209-214
PARAM_GRID = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [3, 5, 7],
    "rf__min_samples_split": [2, 4, 6],
    "rf__min_samples_leaf": [1, 2, 3],
}
