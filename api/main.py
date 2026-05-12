from fastapi import FastAPI
import joblib
import pandas as pd
from pathlib import Path

# ============================================
# FASTAPI APP
# ============================================

app = FastAPI()

# ============================================
# LOAD MODEL
# ============================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model.pkl"

model = joblib.load(MODEL_PATH)

# ============================================
# HOME ROUTE
# ============================================

@app.get("/")
def home():
    return {"message": "Retail Forecast API Running"}

# ============================================
# PREDICT ROUTE
# ============================================

@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([{
        "Category_enc": data["category"],
        "Region_enc": data["region"],
        "Day": data["day"],
        "Month": data["month"]
    }])

    prediction = model.predict(df)[0]

    return {
        "prediction": round(float(prediction), 2)
    }