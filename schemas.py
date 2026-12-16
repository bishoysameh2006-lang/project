from typing import Optional
from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    gender: str = Field(..., description="Male/Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="0=No, 1=Yes")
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
    TotalCharges: Optional[float] = Field(None, ge=0, description="If missing, will be imputed as median")


class PredictionOut(BaseModel):
    churn: str = Field(..., description="Yes or No")
    churn_label: int = Field(..., description="1=Yes, 0=No")
    probability: float = Field(..., ge=0, le=1)
    risk: str
