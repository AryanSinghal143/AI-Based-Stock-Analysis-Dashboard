"""Reproduce the experiments reported in the project report.

Usage (from the project root):
    python -m experiments.run_experiments

Downloads data for a fixed date range so results are repeatable, then writes
CSV and Markdown tables to experiments/results/.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from stockdash.comparison import align_closes, summary_table
from stockdash.data import fetch_stock_data
from stockdash.models import MODEL_FACTORIES, compare_models, evaluate_model, linear_regression
from stockdash.trend import analyze_trend

END = date(2026, 12, 1)
START_3Y = date(2023, 12, 1)
STOCKS = ["AAPL", "MSFT", "GOOGL", "RELIANCE.NS", "TCS.NS", "INFY.NS"]
OUT = Path(__file__).parent / "results"


def save(df: pd.DataFrame, name: str, index: bool = True) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=index)
    (OUT / f"{name}.md").write_text(df.round(3).to_markdown(index=index) + "\n")
    print(f"\n=== {name} ===\n{df.round(3).to_string()}")


def main() -> None:
    data = {s: fetch_stock_data(s, START_3Y, END) for s in STOCKS}
    closes = {s: df["Close"] for s, df in data.items()}

    # Experiment 1: every model on every stock, 80/20 chronological split.
    rows = []
    for s, close in closes.items():
        table = compare_models(close, test_fraction=0.2)
        for model, metrics in table.iterrows():
            rows.append({"Stock": s, "Model": model, **metrics.to_dict()})
    exp1 = pd.DataFrame(rows)
    save(exp1, "exp1_model_comparison", index=False)

    # Summary: average error of each model across stocks, and how often it beat the baseline.
    naive = exp1[exp1["Model"] == "Naive (last price)"].set_index("Stock")["RMSE"]
    exp1["Beats naive"] = exp1.apply(lambda r: r["RMSE"] < naive[r["Stock"]], axis=1)
    summary = exp1.groupby("Model").agg(
        **{
            "Mean MAPE %": ("MAPE %", "mean"),
            "Mean Direction Accuracy %": ("Direction Accuracy %", "mean"),
            "Stocks where RMSE beats naive": ("Beats naive", "sum"),
        }
    ).loc[list(MODEL_FACTORIES)]
    save(summary, "exp1_summary")

    # Experiment 2: effect of test-set size on Linear Regression.
    rows = []
    for s in ["AAPL", "TCS.NS"]:
        for pct in (10, 20, 30, 40):
            r = evaluate_model(closes[s], linear_regression(), pct / 100)
            rows.append({"Stock": s, "Test %": pct, "Train days": r.train_size, "Test days": r.test_size, **r.metrics})
    save(pd.DataFrame(rows), "exp2_test_size", index=False)

    # Experiment 3: effect of the length of history (1, 2, 3, 5 years).
    rows = []
    for s in ["AAPL", "RELIANCE.NS"]:
        for years in (1, 2, 3, 5):
            start = date(END.year - years, END.month, END.day)
            close = fetch_stock_data(s, start, END)["Close"]
            r = evaluate_model(close, linear_regression(), 0.2)
            rows.append({"Stock": s, "Years": years, "Train days": r.train_size, "Test days": r.test_size, **r.metrics})
    save(pd.DataFrame(rows), "exp3_history_length", index=False)

    # Experiment 4: trend classification and risk statistics at the end date.
    rows = []
    for s, close in closes.items():
        t = analyze_trend(close, window=60)
        rows.append({"Stock": s, "Trend (60 days)": t.trend, "60-day change %": t.period_change_pct,
                     "Slope %/day": t.slope_pct_per_day, "RSI": t.rsi, "RSI state": t.rsi_state})
    save(pd.DataFrame(rows), "exp4_trend", index=False)

    us = align_closes({s: closes[s] for s in ["AAPL", "MSFT", "GOOGL"]})
    india = align_closes({s: closes[s] for s in ["RELIANCE.NS", "TCS.NS", "INFY.NS"]})
    save(pd.concat([summary_table(us), summary_table(india)]), "exp4_risk_return")


if __name__ == "__main__":
    main()
