"""FastAPI entrypoint for Vercel Python Functions (and ASGI servers)."""

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api_server import load_artifacts, predict_single_url

_MODEL, _METRICS = load_artifacts()
_RAW_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").strip()
_ORIGINS = (
    ["*"]
    if _RAW_ORIGINS == "*"
    else [origin.strip() for origin in _RAW_ORIGINS.split(",") if origin.strip()]
)

app = FastAPI(title="PhishTrap ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    url: str


@app.get("/")
@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "service": "PhishTrap ML API",
        "status": "ok",
        "model_loaded": _MODEL is not None,
        "dataset_samples": _METRICS.get("totalSamples", 0),
    }


@app.get("/performance")
@app.get("/api/performance")
def performance():
    return _METRICS


@app.post("/predict")
@app.post("/api/predict")
def predict(payload: PredictRequest):
    cleaned = payload.url.strip()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Field 'url' must be a non-empty string.",
        )
    return predict_single_url(_MODEL, cleaned)
