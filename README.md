# Stock Market Trend Analysis

An end-to-end machine learning project for **3-class stock trend classification**, **backtesting**, **model tracking**, **API deployment**, and **dashboard delivery**.

The project predicts whether a stock is likely to move into an **Uptrend**, **Downtrend**, or **Sideways** regime over the next 5 trading days using technical indicators and sector context. The final selected model is a **Tuned XGBoost classifier**, chosen after comparing classical ML, tree-based models, and deep learning.

---

## Project Objective

The goal of this project is to build a practical stock trend prediction system that can:

- classify short-term market trend direction
- compare multiple modeling approaches
- validate predictions through backtesting
- expose predictions through a FastAPI service
- provide a user-facing Streamlit dashboard
- support reproducibility through MLflow tracking

---

## Business Problem

Investment and trading decisions are often affected by:

- delayed manual analysis
- inconsistent signal quality
- weak risk control
- lack of reproducible model governance

This project addresses those issues by building a data-driven trend classification engine that turns historical market features into consistent predictions and deployable decision support tools.

---

## Target Definition

The target variable is:

- `trend_label`

Built from:

- `future_return_5d`

Class rules:

- **Uptrend**: future 5-day return > +2%
- **Downtrend**: future 5-day return < -2%
- **Sideways**: future 5-day return between -2% and +2%

This makes the problem a **3-class classification task**.

---

## Datasets Used

The project uses 4 datasets:

1. **`company_info.csv`**
   - ticker
   - company name
   - sector
   - IPO date

2. **`stock_prices.csv`**
   - daily OHLCV data
   - adjusted close

3. **`stock_prices_with_indicators.csv`**
   - stock price data
   - 40+ technical indicators
   - target columns (`future_return_5d`, `trend_label`)

4. **`market_indices.csv`**
   - S&P 500
   - NASDAQ
   - VIX
   - Treasury yield
   - Dollar index
   - market regime labels

---

## Project Workflow

The project was implemented in two major phases.

### Phase 1 — Data, EDA, and Modeling
- data loading and quality checks
- exploratory data analysis
- baseline Logistic Regression
- Random Forest improvement attempts
- LSTM experiment
- XGBoost training and tuning
- final model comparison and feature importance analysis

### Phase 2 — MLOps and Delivery
- MLflow experiment tracking
- model registration
- strategy backtesting
- FastAPI prediction service
- Streamlit dashboard
- deployment preparation for Render

---

## Models Evaluated

The following models were tested:

- Logistic Regression
- Random Forest v1
- Random Forest v2
- Tuned Random Forest
- LSTM v2
- Baseline XGBoost
- Tuned XGBoost

### Final Model Ranking

| Model | Test Accuracy |
|---|---:|
| Tuned XGBoost | 0.3743 |
| Baseline XGBoost | 0.3737 |
| Logistic Regression | 0.3730 |
| Tuned Random Forest | 0.3726 |
| Random Forest v2 | 0.3670 |
| Random Forest v1 | 0.3601 |
| LSTM v2 | 0.3245 |

### Final Selected Model
**Tuned XGBoost** was selected as the final Phase 1 model.

---

## Key Findings

- Tuned XGBoost achieved the best overall test accuracy.
- Sector information significantly improved predictive performance.
- Volatility, moving averages, and trend indicators were among the strongest features.
- Across nearly all models, **Uptrend** was easier to predict than **Downtrend**.
- LSTM did not outperform tree-based models for this engineered tabular dataset.
- Backtesting showed the strategy could generate positive returns, but it did not beat buy-and-hold on raw return.
- The model was more useful as a **risk-managed signal engine** or **selective decision support tool** than as a pure return-maximizing strategy.

---

## Backtesting Summary

Two backtest views were evaluated using the tuned XGBoost model.

### Corrected Portfolio-Level Backtest
- profitable strategy
- lower return than buy-and-hold
- much lower maximum drawdown than buy-and-hold

### Confidence-Filtered Strategy
- closer return performance relative to buy-and-hold
- average win larger than average loss
- drawdown advantage became smaller

### Interpretation
The model appears more suitable for:
- selective signal generation
- drawdown-aware decision support
- risk-managed trading assistance

---

## Project Structure

```text
MarketPulseTrendAnalysis/
├── app/
│   ├── main.py
│   └── test_main.py
├── dashboard/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── random_forest_best_params.json
│   ├── xgboost_model.pkl
│   ├── xgboost_label_encoder.pkl
│   └── xgboost_best_params.json
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_improved_model.ipynb
│   ├── 05_lstm_model.ipynb
│   ├── 06_xgboost_model.ipynb
│   ├── 07_mlflow_tracking.ipynb
│   └── 08_backtesting.ipynb
├── outputs/
│   ├── figures/
│   └── reports/
├── tests/
├── requirements.txt
├── render.yaml
└── README.md