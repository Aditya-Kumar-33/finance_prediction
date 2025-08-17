# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import tensorflow as tf
from config import MODEL_PATH

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

# ---------------------- FEATURES ----------------------
# Numerical features
NUMERIC_COLS = [
    "age",
    "monthly_income_usd",
    "monthly_expenses_usd",
    "savings_usd",
    "loan_amount_usd",
    "loan_term_months",
    "monthly_emi_usd",
    "loan_interest_rate_pct",
    "credit_score",
    "savings_to_income_ratio",
    "spend_ratio",
    "dti_norm"
]

# Categorical features
CATEGORICAL_COLS = [
    "education_level",
    "employment_status",
    "has_loan",
    "loan_type",
    "region"
]

# Short free-text feature (optional)
TEXT_COL = "job_title"


# ---------------------- SCHEMA ----------------------
class HealthInput(BaseModel):
    # Numerical
    age: float
    monthly_income_usd: float
    monthly_expenses_usd: float
    savings_usd: float
    loan_amount_usd: float
    loan_term_months: float
    monthly_emi_usd: float
    loan_interest_rate_pct: float
    credit_score: float
    savings_to_income_ratio: float
    spend_ratio: float
    dti_norm: float
    
    # Categorical
    education_level: str
    employment_status: str
    has_loan: str
    loan_type: str
    region: str
    
    # Optional text
    job_title: Optional[str] = None


app = FastAPI(title="Health Prediction API")


# ---------------------- ENDPOINT ----------------------
@app.post("/api/health/predict")
def predict_health(payload: HealthInput):
    # Convert Pydantic object to dict
    data = payload.dict()

    # Prepare model input as dict of tensors
    model_input = {k: tf.constant([v]) for k, v in data.items() if v is not None}

    # Run prediction
    probs = model.predict(model_input, verbose=0)[0]
    classes = ["at_risk", "ok", "good"]
    top = int(probs.argmax())

    return {
        "label": classes[top],
        "probabilities": {cls: float(p) for cls, p in zip(classes, probs)}
    }
