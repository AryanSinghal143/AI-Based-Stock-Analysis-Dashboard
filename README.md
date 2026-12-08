# AI-Based Stock Analysis Dashboard

A web dashboard for analysing historical stock data and predicting short-term
price movements with Machine Learning. Built with Python, Streamlit,
scikit-learn and Plotly, using data from the Yahoo Finance API.

**Live demo:** https://aryan-stock-dashboard.streamlit.app

> Educational project. Predictions are statistical estimates, not investment advice.

## Features

| Module | What it does |
|---|---|
| **Overview** | Company fundamentals (market cap, P/E, forward P/E, EPS, price-to-book, dividend yield), candlestick chart with volume, key statistics (return, high/low, volatility, max drawdown), historical data table with CSV download |
| **Trend Analysis** | Classifies the trend as Uptrend / Downtrend / Sideways using a linear-regression slope plus moving-average alignment; RSI and MACD indicators |
| **Moving Averages** | 10/20/50/100/200-day SMAs with automatic Golden Cross / Death Cross detection |
| **AI Prediction** | Trains Linear Regression (and comparison models) on past data, tests on recent unseen data, reports RMSE, MAE, MAPE, R², direction accuracy, and forecasts up to 60 days ahead with a 95% range |
| **Stock Comparison** | Compares up to 8 stocks: rebased performance chart, return/volatility/drawdown table, return correlation heatmap |

Works with any Yahoo Finance symbol: US stocks (`AAPL`), NSE (`TCS.NS`),
BSE (`RELIANCE.BO`) and indices (`^NSEI`, `^GSPC`).

![AI Prediction tab](docs/screenshots/04_ai_prediction.png)

More screenshots are in [`docs/screenshots/`](docs/screenshots/). Step-by-step setup on
Windows, a demo script and viva questions are in
[`docs/HOW_TO_RUN_AND_PRESENT.md`](docs/HOW_TO_RUN_AND_PRESENT.md).

## Running locally

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

Run the tests (they use synthetic data, so no internet is needed):

```bash
pytest
```

Performance testing (timing tests run with `pytest`; the full benchmark also measures
page load and concurrent users in a browser, see [docs/PERFORMANCE_TESTING.md](docs/PERFORMANCE_TESTING.md)):

```bash
python perf/benchmark.py
```

Reproduce the experiments from the project report (writes tables to `experiments/results/`):

```bash
python -m experiments.run_experiments
```

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub.
3. Click **Create app**, choose the repository, branch `main` and main file `app.py`.
4. Click **Deploy**. Dependencies are installed from `requirements.txt`.

## Project structure

```
stock-analysis-dashboard/
├── app.py                  # Streamlit user interface
├── stockdash/
│   ├── data.py             # Fetch, validate and clean Yahoo Finance data
│   ├── indicators.py       # SMA, EMA, RSI, MACD, volatility, drawdown, crossovers
│   ├── trend.py            # Trend classification
│   ├── features.py         # Feature engineering for prediction
│   ├── models.py           # Linear Regression, Moving Average, baseline models + evaluation
│   ├── forecast.py         # Multi-day future forecasting with uncertainty band
│   ├── comparison.py       # Multi-stock comparison statistics
│   ├── fundamentals.py     # Company fundamentals (P/E, EPS, market cap) for display
│   └── charts.py           # Plotly charts
├── tests/                  # pytest unit and performance tests
├── perf/benchmark.py       # Performance benchmark (speed, page load, concurrent users)
├── experiments/            # Script + result tables used in the project report
├── docs/                   # Screenshots, run/present guide, performance results
├── requirements.txt
└── .streamlit/config.toml
```

## Methodology

### 1. Data collection and cleaning
Daily OHLCV data is downloaded with `yfinance` (prices adjusted for splits and
dividends). Cleaning removes duplicate dates, missing or non-positive closing
prices, and forward-fills small gaps in Open/High/Low.

### 2. Feature engineering (`features.py`)
For each trading day *t*, using **only prices up to day t**:

- `ret_1 … ret_5`: the last five daily returns
- `sma_ratio_5/10/20`: how far the price is above or below its 5/10/20-day average
- `volatility_10`: standard deviation of the last 10 daily returns

**Target:** the next day's return, `close[t+1] / close[t] − 1`.

Using returns and ratios instead of raw prices means one model works for a
stock at ₹50 or $3,000, and it doesn't break when prices move outside the
range seen in training.

### 3. Models (`models.py`)

| Model | Prediction for tomorrow |
|---|---|
| Naive baseline | Same as today's close |
| Moving Average (10 / 20-day) | The 10 or 20-day average price |
| **Linear Regression** | Learned weighted combination of the features (standardised) |
| Random Forest | Non-linear ensemble on the same features, for comparison |

### 4. Evaluation
- **Chronological train/test split**: the oldest 80% of days train the model,
  the most recent 20% test it. Data is never shuffled, because that would leak
  future information into training.
- The scaler is fitted on training data only (inside a scikit-learn `Pipeline`).
- Each test prediction is a genuine one-day-ahead forecast.
- Metrics: **RMSE**, **MAE**, **MAPE**, **R²**, and **direction accuracy**
  (how often the predicted up/down move was correct).
- Every model is compared against the naive baseline. On daily stock prices,
  even a good model beats it only slightly, because day-to-day price changes
  are close to random (the efficient market hypothesis). The R² looks high
  (~0.93) for every model, including the naive one, only because tomorrow's
  price is always close to today's, so the comparison with the baseline is the
  meaningful number.

### 5. Forecasting (`forecast.py`)
The model is retrained on the full history, then predicts recursively: each
predicted price is fed back in to build the next day's features. The 95% range
is based on the model's error on the test period and widens with √days,
because errors build up over time.

## Limitations and future scope

- Uses price history only; news, earnings and macroeconomic events are not modelled.
- Accuracy drops quickly beyond a few days ahead.
- Possible extensions: news sentiment analysis, LSTM/GRU models, portfolio
  tracking, price alerts, and fundamental data (P/E, EPS).
