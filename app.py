from fastapi import FastAPI
from pydantic import BaseModel, conlist
import joblib
import os

app = FastAPI(title="Iris Model API")

# Load model
MODEL_PATH = os.getenv("MODEL_PATH", "/app/model/model.joblib")
model = joblib.load(MODEL_PATH)

class PredictRequest(BaseModel):
    # 4 iris features in order: sepal_len, sepal_wid, petal_len, petal_wid
    features: conlist(float, min_items=4, max_items=4)

@app.get("/")
def root():
    return {"status": "ok", "message": "Iris API is running"}

@app.post("/predict")
def predict(payload: PredictRequest):
    pred = model.predict([payload.features])[0]
    return {"prediction": int(pred)}
