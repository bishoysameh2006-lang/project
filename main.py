import io
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "rf_churn_pipeline.joblib")


class CustomerInput(BaseModel):
    gender: str = Field(..., description="Male/Female")
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: Optional[float] = Field(None, ge=0)


FEATURES = list(CustomerInput.model_fields)

app = FastAPI(title="Telco Churn API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def risk(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


def predict_frame(df: pd.DataFrame):
    df = df[FEATURES].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return model.predict(df), model.predict_proba(df)[:, 1]


@app.get("/")
def root():
    return {"message": "Telco Churn API - see /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))


@app.post("/predict")
def predict(data: CustomerInput):
    try:
        preds, probas = predict_frame(pd.DataFrame([data.model_dump()]))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    p = float(probas[0])
    return {
        "churn": str(preds[0]),
        "churn_label": int(preds[0] == "Yes"),
        "probability": round(p, 4),
        "risk": risk(p),
    }


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
        missing = set(FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        preds, probas = predict_frame(df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    df["Churn"] = preds
    df["Probability"] = np.round(probas, 4)
    df["Risk"] = [risk(p) for p in probas]
    return StreamingResponse(
        iter([df.to_csv(index=False)]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )
