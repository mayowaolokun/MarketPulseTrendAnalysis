from pathlib import Path
import os

import pandas as pd
import requests
import streamlit as st


# =========================
# App config
# =========================
st.set_page_config(
    page_title="Stock Trend Dashboard",
    page_icon="📈",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_REPORTS = PROJECT_ROOT / "outputs" / "reports"

DEFAULT_API_URL = "http://127.0.0.1:8000"

# Render/local-safe API URL loading
try:
    API_BASE_URL = st.secrets["API_BASE_URL"]
except Exception:
    API_BASE_URL = os.getenv("API_BASE_URL", DEFAULT_API_URL)


# =========================
# Helpers
# =========================
@st.cache_data
def load_csv_if_exists(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def call_api_predict(api_url: str, payload: dict) -> dict:
    response = requests.post(f"{api_url}/predict", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def call_api_model_info(api_url: str) -> dict:
    response = requests.get(f"{api_url}/model-info", timeout=30)
    response.raise_for_status()
    return response.json()


def call_api_health(api_url: str) -> dict:
    response = requests.get(f"{api_url}/health", timeout=30)
    response.raise_for_status()
    return response.json()


# =========================
# Load optional report files
# =========================
comparison_summary = load_csv_if_exists(OUTPUTS_REPORTS / "final_model_comparison_summary.csv")
xgb_feature_importance = load_csv_if_exists(OUTPUTS_REPORTS / "xgboost_feature_importance.csv")
backtest_summary = load_csv_if_exists(OUTPUTS_REPORTS / "backtest_summary_metrics_corrected.csv")
backtest_conf_summary = load_csv_if_exists(OUTPUTS_REPORTS / "backtest_confidence_filtered_summary.csv")


# =========================
# Title
# =========================
st.title("📈 Stock Trend Prediction Dashboard")
st.caption("Phase 2 dashboard for the tuned XGBoost stock trend classifier.")


# =========================
# Sidebar
# =========================
st.sidebar.header("API Connection")
api_base_url = st.sidebar.text_input("FastAPI Base URL", value=API_BASE_URL)

if st.sidebar.button("Check API Health"):
    try:
        health = call_api_health(api_base_url)
        st.sidebar.success(f"API status: {health['status']}")
    except Exception as e:
        st.sidebar.error(f"API health check failed: {e}")

st.sidebar.markdown("---")
st.sidebar.header("Prediction Inputs")

sector = st.sidebar.selectbox(
    "Sector",
    ["Technology", "Healthcare", "Finance", "Consumer", "Energy"],
    index=0
)

rsi_14 = st.sidebar.number_input("RSI 14", value=52.4)
macd = st.sidebar.number_input("MACD", value=0.18)
bb_width = st.sidebar.number_input("BB Width", value=15.7)
atr_14 = st.sidebar.number_input("ATR 14", value=3.61)
momentum_10 = st.sidebar.number_input("Momentum 10", value=0.006, format="%.6f")
momentum_20 = st.sidebar.number_input("Momentum 20", value=0.004, format="%.6f")
volatility_20 = st.sidebar.number_input("Volatility 20", value=0.022, format="%.6f")
price_to_sma_50 = st.sidebar.number_input("Price to SMA 50", value=1.01, format="%.6f")
volume_ratio = st.sidebar.number_input("Volume Ratio", value=1.05, format="%.6f")
sma_20 = st.sidebar.number_input("SMA 20", value=145.2)
sma_50 = st.sidebar.number_input("SMA 50", value=143.8)
ema_12 = st.sidebar.number_input("EMA 12", value=146.0)
ema_26 = st.sidebar.number_input("EMA 26", value=144.9)
macd_signal = st.sidebar.number_input("MACD Signal", value=0.12)
macd_histogram = st.sidebar.number_input("MACD Histogram", value=0.06)

predict_button = st.sidebar.button("Predict Trend", use_container_width=True)


# =========================
# Tabs
# =========================
tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction",
    "Model Info",
    "Backtest Summary",
    "Model Comparison"
])


# =========================
# Tab 1 - Prediction
# =========================
with tab1:
    st.subheader("Prediction Result")

    payload = {
        "rsi_14": rsi_14,
        "macd": macd,
        "bb_width": bb_width,
        "atr_14": atr_14,
        "momentum_10": momentum_10,
        "momentum_20": momentum_20,
        "volatility_20": volatility_20,
        "price_to_sma_50": price_to_sma_50,
        "volume_ratio": volume_ratio,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "ema_12": ema_12,
        "ema_26": ema_26,
        "macd_signal": macd_signal,
        "macd_histogram": macd_histogram,
        "sector": sector
    }

    st.write("Input payload")
    st.json(payload)

    if predict_button:
        try:
            result = call_api_predict(api_base_url, payload)

            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted Trend", result["predicted_trend"])
            col2.metric("Prediction Confidence", f"{result['prediction_confidence']:.4f}")
            col3.metric("Model", result["model_name"])

            probs_df = pd.DataFrame(
                list(result["class_probabilities"].items()),
                columns=["Class", "Probability"]
            ).sort_values("Probability", ascending=False)

            st.subheader("Class Probabilities")
            st.dataframe(probs_df, use_container_width=True)
            st.bar_chart(probs_df.set_index("Class"))

        except Exception as e:
            st.error(f"Prediction request failed: {e}")
    else:
        st.info("Set input values in the sidebar and click Predict Trend.")


# =========================
# Tab 2 - Model Info
# =========================
with tab2:
    st.subheader("Model Metadata")

    try:
        model_info = call_api_model_info(api_base_url)
        st.json(model_info)
    except Exception as e:
        st.warning(f"Could not fetch live model info from API: {e}")

    if xgb_feature_importance is not None:
        st.subheader("Top Feature Importances")
        top_features = xgb_feature_importance.head(15).sort_values("importance", ascending=True)
        st.dataframe(xgb_feature_importance.head(15), use_container_width=True)
        st.bar_chart(top_features.set_index("feature"))
    else:
        st.info("Feature importance file not found yet.")


# =========================
# Tab 3 - Backtest Summary
# =========================
with tab3:
    st.subheader("Backtest Summary")

    if backtest_summary is not None:
        st.markdown("### Corrected Portfolio Backtest")
        st.dataframe(backtest_summary, use_container_width=True)
    else:
        st.info("Corrected backtest summary file not found.")

    if backtest_conf_summary is not None:
        st.markdown("### Confidence-Filtered Backtest")
        st.dataframe(backtest_conf_summary, use_container_width=True)
    else:
        st.info("Confidence-filtered backtest summary file not found.")


# =========================
# Tab 4 - Model Comparison
# =========================
with tab4:
    st.subheader("Phase 1 Model Comparison")

    if comparison_summary is not None:
        st.dataframe(comparison_summary, use_container_width=True)
        chart_df = comparison_summary.sort_values("test_accuracy", ascending=True).set_index("model")
        st.bar_chart(chart_df)
    else:
        st.info("Final model comparison summary file not found.")