"""FastAPI app for churn prediction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_prediction.serving import DEFAULT_MODEL_PATH, load_model_bundle, predict_churn


class ChurnPredictionRequest(BaseModel):
    gender: str
    senior_citizen: int = Field(ge=0, le=1)
    partner: str
    dependents: str
    tenure: int = Field(ge=0)
    phone_service: str
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    contract: str
    paperless_billing: str
    payment_method: str
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)


class ChurnPredictionResponse(BaseModel):
    churn_probability: float
    threshold: float
    prediction: int
    risk_label: str
    model_name: str
    model_version: str


def create_app(model_path: Optional[Path] = None) -> FastAPI:
    """Create the churn prediction API app."""
    resolved_model_path = model_path or DEFAULT_MODEL_PATH
    app = FastAPI(
        title="Customer Churn Prediction API",
        version="0.1.0",
        description="Predict telecom customer churn risk using the selected Iteration 2.1 model.",
    )

    @lru_cache(maxsize=1)
    def get_model_bundle():
        return load_model_bundle(resolved_model_path)

    @app.get("/health")
    def health():
        model_loaded = resolved_model_path.exists()
        response = {
            "status": "ok",
            "model_loaded": model_loaded,
            "model_path": str(resolved_model_path),
        }
        if model_loaded:
            bundle = get_model_bundle()
            response["model_name"] = str(bundle.get("model_name"))
            response["model_version"] = str(bundle.get("model_version"))
        return response

    @app.post("/predict", response_model=ChurnPredictionResponse)
    def predict(request: ChurnPredictionRequest):
        if not resolved_model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Run `PYTHONPATH=src python3 scripts/train_model.py` first.",
            )
        return predict_churn(get_model_bundle(), request.model_dump())

    return app


app = create_app()
