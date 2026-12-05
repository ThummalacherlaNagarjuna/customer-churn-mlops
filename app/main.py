from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.predict import predict_one, load_model

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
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
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

@app.get("/health")
def health():
    try:
        load_model()
        return {"status": "healthy", "model_loaded": True}
    except FileNotFoundError:
        return {"status": "waiting_for_model", "model_loaded": False}

@app.post("/predict")
def predict(customer: Customer):
    try:
        return predict_one(customer.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
