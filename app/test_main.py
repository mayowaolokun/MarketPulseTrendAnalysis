from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "available_endpoints" in data


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "Tuned XGBoost"
    assert "target_classes" in data
    assert "features" in data


def test_predict():
    payload = {
        "rsi_14": 52.4,
        "macd": 0.18,
        "bb_width": 15.7,
        "atr_14": 3.61,
        "momentum_10": 0.006,
        "momentum_20": 0.004,
        "volatility_20": 0.022,
        "price_to_sma_50": 1.01,
        "volume_ratio": 1.05,
        "sma_20": 145.2,
        "sma_50": 143.8,
        "ema_12": 146.0,
        "ema_26": 144.9,
        "macd_signal": 0.12,
        "macd_histogram": 0.06,
        "sector": "Technology"
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "predicted_trend" in data
    assert "prediction_confidence" in data
    assert "class_probabilities" in data
    assert data["model_name"] == "Tuned XGBoost"