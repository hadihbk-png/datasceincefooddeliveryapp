"""HTTP API for the delivery-time model.

Local:   uvicorn api:app --reload
Render:  see render.yaml (start command: uvicorn api:app --host 0.0.0.0 --port $PORT)

Endpoints
  GET  /health    -> {"status": "ok", ...}
  GET  /options   -> allowed values for each dropdown
  POST /predict   -> {"predicted_minutes": 41.3}
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from delivery_pipeline import LABEL_MAP
from predict import load_model, predict_minutes

app = FastAPI(title="Dubai delivery-time predictor", version="1.0")

# The Netlify site proxies /api/* to this service, so CORS is only needed when the
# page calls the API directly. Restrict with ALLOWED_ORIGINS="https://your-site.netlify.app".
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


class Order(BaseModel):
    area: str
    food_type: str
    time_of_day: str
    distance_km: float = Field(gt=0, le=100)
    items_in_order: int = Field(ge=1, le=50)
    vehicle_type: str
    traffic_level: Optional[str] = None   # optional: model handles unknown traffic
    weather: Optional[str] = None         # optional: model handles unknown weather


@app.on_event("startup")
def _warm():
    load_model()


@app.get("/health")
def health():
    m = load_model()
    return {"status": "ok", "model": "stacked ensemble (CatBoost + LightGBM + Ridge)", "cv_rmse_min": round(m["cv_rmse"], 2)}


@app.get("/options")
def options():
    return {col: sorted(set(mapping.values())) for col, mapping in LABEL_MAP.items()}


@app.post("/predict")
def predict(order: Order):
    try:
        minutes = predict_minutes(order.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"predicted_minutes": minutes, "typical_error_min": round(load_model()["cv_rmse"], 1)}
