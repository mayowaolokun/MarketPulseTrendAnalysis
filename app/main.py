from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# =========================
# Project paths and loading
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "xgboost_model.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "xgboost_label_encoder.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not LABEL_ENCODER_PATH.exists():
    raise FileNotFoundError(f"Label encoder file not found: {LABEL_ENCODER_PATH}")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)


# =========================
# FastAPI app
# =========================
app = FastAPI(
    title="Stock Trend Prediction API",
    description="FastAPI service for tuned XGBoost stock trend classification.",
    version="1.0.0",
)

# CORS for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later you can restrict this to your Render dashboard URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Expected input schema
# =========================
SectorType = Literal["Technology", "Healthcare", "Finance", "Consumer", "Energy"]


class PredictionRequest(BaseModel):
    rsi_14: float = Field(..., description="14-day RSI")
    macd: float = Field(..., description="MACD value")
    bb_width: float = Field(..., description="Bollinger Band width")
    atr_14: float = Field(..., description="14-day Average True Range")
    momentum_10: float = Field(..., description="10-day momentum")
    momentum_20: float = Field(..., description="20-day momentum")
    volatility_20: float = Field(..., description="20-day rolling volatility")
    price_to_sma_50: float = Field(..., description="Price divided by SMA 50")
    volume_ratio: float = Field(..., description="Volume divided by volume SMA")
    sma_20: float = Field(..., description="20-day simple moving average")
    sma_50: float = Field(..., description="50-day simple moving average")
    ema_12: float = Field(..., description="12-day exponential moving average")
    ema_26: float = Field(..., description="26-day exponential moving average")
    macd_signal: float = Field(..., description="MACD signal line")
    macd_histogram: float = Field(..., description="MACD histogram")
    sector: SectorType = Field(..., description="Stock sector")


class PredictionResponse(BaseModel):
    predicted_trend: str
    prediction_confidence: float
    class_probabilities: dict[str, float]
    model_name: str
    model_version: str


FEATURE_COLUMNS = [
    "rsi_14",
    "macd",
    "bb_width",
    "atr_14",
    "momentum_10",
    "momentum_20",
    "volatility_20",
    "price_to_sma_50",
    "volume_ratio",
    "sma_20",
    "sma_50",
    "ema_12",
    "ema_26",
    "macd_signal",
    "macd_histogram",
    "sector",
]


def prepare_input(payload: PredictionRequest) -> pd.DataFrame:
    row = {
        "rsi_14": payload.rsi_14,
        "macd": payload.macd,
        "bb_width": payload.bb_width,
        "atr_14": payload.atr_14,
        "momentum_10": payload.momentum_10,
        "momentum_20": payload.momentum_20,
        "volatility_20": payload.volatility_20,
        "price_to_sma_50": payload.price_to_sma_50,
        "volume_ratio": payload.volume_ratio,
        "sma_20": payload.sma_20,
        "sma_50": payload.sma_50,
        "ema_12": payload.ema_12,
        "ema_26": payload.ema_26,
        "macd_signal": payload.macd_signal,
        "macd_histogram": payload.macd_histogram,
        "sector": payload.sector,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


@app.get("/")
def root():
    return {
        "message": "Stock Trend Prediction API is running.",
        "available_endpoints": ["/health", "/model-info", "/predict"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": str(MODEL_PATH.name),
        "label_encoder_path": str(LABEL_ENCODER_PATH.name),
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "Tuned XGBoost",
        "task": "3-class stock trend classification",
        "target_classes": list(label_encoder.classes_),
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "version": "1.0.0",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        X_input = prepare_input(payload)

        pred_encoded = model.predict(X_input)[0]
        pred_label = label_encoder.inverse_transform([pred_encoded])[0]

        pred_proba = model.predict_proba(X_input)[0]
        class_labels = list(label_encoder.classes_)

        class_probabilities = {
            class_labels[i]: float(np.round(pred_proba[i], 6))
            for i in range(len(class_labels))
        }

        prediction_confidence = float(np.round(np.max(pred_proba), 6))

        return PredictionResponse(
            predicted_trend=pred_label,
            prediction_confidence=prediction_confidence,
            class_probabilities=class_probabilities,
            model_name="Tuned XGBoost",
            model_version="1.0.0",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")