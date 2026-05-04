import pandas as pd
import numpy as np
import joblib
import json
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

# ── Load model once when API starts ────────────────────
model = joblib.load("models/Random_Forest.pkl")
log.info("Model loaded successfully")

# ── Setup scaler ───────────────────────────────────────
df = pd.read_csv("data/processed/credit_data_clean.csv")
X = df.drop(columns=["target", "customer_id"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
scaler.fit(X_train)
log.info("Scaler ready")

# ── Create FastAPI app ─────────────────────────────────
app = FastAPI(
    title="AI Governance Platform",
    description="Credit Default Prediction API with Governance",
    version="1.0.0"
)

# ── Define input schema ────────────────────────────────
class CustomerData(BaseModel):
    age: int
    gender: int
    credit_limit: float
    education: int
    marriage: int
    pay_status: int
    bill_amount: float
    pay_amount: float

# ── Health check endpoint ──────────────────────────────
@app.get("/")
def health_check():
    return {"status": "running", "model": "Random Forest"}

# ── Prediction endpoint ────────────────────────────────
@app.post("/predict")
def predict(customer: CustomerData):
    input_data = pd.DataFrame([customer.dict()])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    return {
        "prediction": int(prediction),
        "default_probability": round(float(probability), 4),
        "risk_level": "HIGH" if probability > 0.5 else "LOW",
        "explanation": {
            "pay_status":    customer.pay_status,
            "credit_limit":  customer.credit_limit,
            "bill_amount":   customer.bill_amount
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)