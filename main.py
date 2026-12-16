from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import pandas as pd
import io
import json
from pathlib import Path

from src.schemas import CustomerInput, PredictionOut
from src.inference import predict_one, predict_batch, load_model
from src.config import METADATA_PATH

app = FastAPI(
    title="Telco Churn API",
    description="RF pipeline (GridSearch) — single & batch CSV prediction",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    try:
        load_model()
        status = "ok"
    except Exception as e:
        status = f"error: {e}"
    return {"status": status}


@app.get("/model-info")
def model_info():
    path = Path(str(METADATA_PATH))
    if not path.exists():
        raise HTTPException(status_code=404, detail="metadata.json not found — train model first")
    with open(str(path), encoding="utf-8") as f:
        data = json.load(f)
    return data


@app.post("/predict", response_model=PredictionOut)
def predict(data: CustomerInput):
    try:
        return predict_one(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch")
async def predict_batch_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        # Drop customerID if present
        if "customerID" in df.columns:
            df = df.drop(columns=["customerID"])
        # Also drop Churn if present (we predict it)
        if "Churn" in df.columns:
            df = df.drop(columns=["Churn"])

        result = predict_batch(df)

        # Return as CSV download
        stream = io.StringIO()
        result.to_csv(stream, index=False)
        stream.seek(0)
        return StreamingResponse(
            iter([stream.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=predictions_{file.filename}"},
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")


@app.get("/")
def root():
    return {
        "message": "Telco Churn API — see /docs",
        "endpoints": ["/health", "/model-info", "/predict", "/predict/batch"],
    }
