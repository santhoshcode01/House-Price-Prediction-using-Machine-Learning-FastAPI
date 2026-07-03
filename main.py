import pickle
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any

# -----------------------------
# Load Model
# -----------------------------
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/preprocess.pkl", "rb") as f:
    preprocess = pickle.load(f)

app = FastAPI(
    title="House Price Prediction API",
    version="1.0"
)

class HouseFeatures(BaseModel):
    features: Dict[str, Any]

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API",
        "docs": "/docs"
    }

@app.post("/predict")
def predict(data: HouseFeatures):

    try:

        # Convert JSON to DataFrame
        input_df = pd.DataFrame([data.features])

        # Remove Id if user sends it
        if "Id" in input_df.columns:
            input_df = input_df.drop("Id", axis=1)

        # Expected columns from training
        expected_columns = preprocess.feature_names_in_

        # Add missing columns
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = None

        # Remove extra columns
        input_df = input_df[expected_columns]

        # Transform
        processed = preprocess.transform(input_df)

        # Predict
        prediction = model.predict(processed)

        return {
            "Predicted House Price": round(float(prediction[0]), 2)
        }

    except Exception as e:
        return {
            "error": str(e)
        }