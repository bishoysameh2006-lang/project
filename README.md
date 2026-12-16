# Telco Customer Churn API

FastAPI + Random Forest pipeline, deployed on Vercel.

## Endpoints
- `GET /docs` — interactive UI
- `GET /health`
- `GET /model-info`
- `POST /predict` — JSON body, see `example.json`
- `POST /predict/batch` — CSV upload

## Run locally
    pip install -r requirements.txt uvicorn
    uvicorn app.main:app --reload

## Retrain
    python -m src.train
