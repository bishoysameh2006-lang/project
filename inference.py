import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from src.config import MODEL_PATH, ALL_FEATURE_COLS
from src.schemas import CustomerInput

_model = None


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        if not Path(str(path)).exists():
            raise FileNotFoundError(f"Model not found at {path}. Run src/train.py first.")
        _model = joblib.load(str(path))
    return _model


def _risk(prob: float) -> str:
    if prob >= 0.7:
        return "high"
    if prob >= 0.4:
        return "medium"
    return "low"


def predict_one(data: CustomerInput) -> dict:
    model = load_model()
    # Build single-row DataFrame in expected column order
    row = data.model_dump()
    # TotalCharges None -> np.nan for imputer
    if row["TotalCharges"] is None:
        row["TotalCharges"] = np.nan
    df = pd.DataFrame([row], columns=ALL_FEATURE_COLS)

    proba = float(model.predict_proba(df)[0, 1])
    # model was trained on Yes/No strings, but predict returns same strings
    pred_label = model.predict(df)[0]
    # Normalize to 1/0
    churn_label = 1 if pred_label == "Yes" else 0
    return {
        "churn": "Yes" if churn_label == 1 else "No",
        "churn_label": churn_label,
        "probability": round(proba, 4),
        "risk": _risk(proba),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    model = load_model()
    # Validate required columns
    missing = set(ALL_FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in batch CSV: {missing}")

    # Ensure correct dtypes for numeric; handle blank TotalCharges strings
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Keep only feature cols in correct order
    df_features = df[ALL_FEATURE_COLS]

    probas = model.predict_proba(df_features)[:, 1]
    preds = model.predict(df_features)

    result = df.copy()
    result["Churn"] = preds
    result["ChurnLabel"] = (preds == "Yes").astype(int)
    result["Probability"] = np.round(probas, 4)
    result["Risk"] = [_risk(p) for p in probas]
    return result
