# Day-Ahead Electricity Load Forecasting for DE-LU

Forecasting hourly electricity load 24 hours ahead for the German bidding zone (DE-LU), comparing classical, tree-based, and deep-learning approaches with systematic ablation.

## Problem

Day-ahead hourly load forecasting is the standard task in power-system operations. Grid operators use it for unit commitment, reserve sizing, and market bidding. This project implements a three-model comparison — SARIMA, XGBoost, and LSTM — evaluated with walk-forward methodology and skill score against a persistence baseline.

## Data

- **Source:** ENTSO-E Transparency Platform (load), Open-Meteo archive API (weather)
- **Region:** DE-LU bidding zone; weather at lat=51.5, lon=10.5
- **Resolution:** Hourly
- **Period:** 2019-01-01 to 2026-03-31
- **Split:** Train 2019–2023 | Val 2024 | Test 2025-01–2026-03 (no shuffling)

## Methods

| Model | Description |
|-------|-------------|
| **Persistence** | ŷ(t+h) = y(t+h − 168h). Same hour, previous week. The floor baseline. |
| **SARIMA** | SARIMAX(2,0,2)(1,1,1)₂₄ with order-5 Fourier exogenous terms (period=168) for weekly seasonality. Refit weekly during walk-forward. |
| **XGBoost** | Gradient-boosted trees on engineered features: lag values (1h, 2h, 24h, 48h, 168h, 336h), rolling mean/std, calendar features. SHAP analysis for interpretability. |
| **LSTM** | 2-layer LSTM (hidden=128), 168h lookback, direct multi-step decoder producing all 24 forecast hours jointly. Calendar features as input channels. |

## Results

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Skill Score |
|-------|----------|-----------|----------|-------------|
| Persistence (floor) | — | — | — | 0.000 |
| SARIMA | 2,094 | 2,891 | 3.87% | 0.246 |
| LSTM 168h direct | 1,608 | 2,235 | 2.98% | 0.398 |
| XGBoost | 473 | 618 | 0.87% | 0.823 |
| **XGBoost + weather** | **454** | **595** | **0.84%** | **0.830** |

Skill score measures improvement over the persistence baseline (same hour, previous week). XGBoost with weather covariates achieves sub-1% MAPE — roughly 3.5× lower error than the best LSTM on this dataset.

## Ablation Study

Systematic sweep over:
- **Lookback window:** 24h / 168h / 336h
- **Decoder architecture:** direct / recursive / seq2seq
- **Weather covariates:** with / without (temperature + solar irradiance)

Results in `notebooks/05_ablations.ipynb`.

## Interpretability

SHAP analysis on the XGBoost model reveals which features drive the forecast. Key plots: feature importance summary, dependence plots for lag_168h and lag_24h, waterfall for individual predictions.

## Error Analysis

Model performance broken down by:
- Forecast horizon (h=1..24)
- Weekday vs weekend
- Holidays and DST transitions

## Caveats

- This forecasts **zonal** load (DE-LU), not distribution-grid load. The methodology transfers to finer-grained forecasting, but MV/LV data would require different data sources.
- Weather uses **historical actuals** from Open-Meteo, not weather forecasts. In production, NWP forecasts would be used — actual weather overstates the benefit of weather covariates.

## Project Structure

```
energy-forecast-de/
├── config.py                      # Central path configuration
├── data/
│   ├── fetch_entsoe.py            # Download ENTSO-E load data
│   ├── fetch_weather.py           # Download Open-Meteo weather data
│   └── prepare.py                 # Clean, merge, split into train/val/test
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_sarima_baseline.ipynb   # SARIMA fitting + walk-forward evaluation
│   ├── 03_lstm_train.ipynb        # LSTM training (interactive)
│   ├── 04_xgboost_shap.ipynb     # XGBoost + SHAP analysis
│   ├── 05_ablations.ipynb         # Ablation sweep results
│   └── 06_comparison.ipynb        # Final model comparison
├── src/
│   ├── metrics.py                 # MAE, RMSE, MAPE, skill score
│   ├── features.py                # Calendar, lag, Fourier feature engineering
│   ├── persistence.py             # Seasonal naive baseline
│   ├── sarima_model.py            # SARIMAX wrapper
│   ├── lstm_model.py              # PyTorch LSTM (direct/recursive/seq2seq)
│   ├── xgboost_model.py           # XGBoost + SHAP wrapper
│   └── plotting.py                # Visualization utilities
├── scripts/
│   ├── train_lstm.py              # CLI training with checkpoint resume
│   └── run_sweep.py               # Ablation experiment runner
├── requirements.txt
└── .gitignore
```

## Setup

```bash
# Create environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fetch data (ENTSO-E requires a free API token)
export ENTSOE_API_TOKEN=your_token_here
python data/fetch_entsoe.py
python data/fetch_weather.py
python data/prepare.py

# Train LSTM
python scripts/train_lstm.py --epochs 30

# Run ablation sweep
python scripts/run_sweep.py

# Evaluate in notebooks
jupyter notebook notebooks/
```

## Possible Next Steps

One avenue explored but ultimately not pursued is a **hybrid stacking model**:

1. XGBoost makes its 24h prediction
2. Compute the residual: `residual = actual − xgb_prediction`
3. Train an LSTM to predict that residual instead of raw load
4. Final prediction: `xgb_pred + lstm_residual_pred`

The hypothesis is that the LSTM could learn temporal patterns in XGBoost's systematic errors (e.g. around holidays or unusual demand events). This was discarded because XGBoost already achieves sub-1% MAPE, and the expected marginal gain did not justify the added complexity. Similar hybrid approaches (e.g. attention-based correction layers, ensemble weighting) could be explored if a further accuracy improvement is required.

## Stack

pandas, NumPy, statsmodels, PyTorch, XGBoost, SHAP, scikit-learn, entsoe-py, Open-Meteo
