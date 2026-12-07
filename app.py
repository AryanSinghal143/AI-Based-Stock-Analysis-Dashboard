"""AI-Based Stock Analysis Dashboard (Streamlit entry point).

Run with:  streamlit run app.py
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from stockdash import charts
from stockdash.comparison import align_closes, normalized_performance, return_correlation, summary_table
from stockdash.data import DataError, fetch_stock_data, normalize_symbol, parse_symbol_list, validate_dates
from stockdash.forecast import MAX_HORIZON, forecast_prices
from stockdash.indicators import annualized_volatility, max_drawdown
from stockdash.models import MODEL_FACTORIES, compare_models, evaluate_model, make_model
from stockdash.trend import analyze_trend

st.set_page_config(page_title="AI Stock Analysis Dashboard", page_icon="📈", layout="wide")

EXAMPLE_SYMBOLS = {
    "US": "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA",
    "India (NSE)": "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, SBIN.NS",
    "Indices": "^GSPC (S&P 500), ^NSEI (Nifty 50), ^BSESN (Sensex)",
}


@st.cache_data(ttl=3600, show_spinner=False)
def load(symbol: str, start: date, end: date) -> pd.DataFrame:
    return fetch_stock_data(symbol, start, end)


def fmt_price(value: float) -> str:
    return f"{value:,.2f}"


# ------------------------------------------------------------------ sidebar

st.sidebar.header("Settings")
symbol_input = st.sidebar.text_input("Stock symbol", value="AAPL", help="Yahoo Finance ticker, e.g. AAPL or TCS.NS")

today = date.today()
preset = st.sidebar.selectbox("Period", ["1 Year", "2 Years", "3 Years", "5 Years", "Custom"], index=2)
if preset == "Custom":
    start_date = st.sidebar.date_input("Start date", value=today - timedelta(days=3 * 365), max_value=today)
    end_date = st.sidebar.date_input("End date", value=today, max_value=today)
else:
    years = int(preset.split()[0])
    start_date, end_date = today - timedelta(days=365 * years), today

with st.sidebar.expander("Example symbols"):
    for market, symbols in EXAMPLE_SYMBOLS.items():
        st.markdown(f"**{market}:** {symbols}")

st.sidebar.caption(
    "Educational project. Predictions are statistical estimates, not investment advice."
)

# ------------------------------------------------------------------ header

st.title("📈 AI-Based Stock Analysis Dashboard")

try:
    symbol = normalize_symbol(symbol_input)
    validate_dates(start_date, end_date)
    with st.spinner(f"Fetching {symbol} data from Yahoo Finance..."):
        df = load(symbol, start_date, end_date)
except DataError as exc:
    st.error(str(exc))
    st.stop()

close = df["Close"]
last, prev = float(close.iloc[-1]), float(close.iloc[-2]) if len(close) > 1 else float(close.iloc[-1])

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Last Close", fmt_price(last), f"{(last / prev - 1) * 100:+.2f}%")
c2.metric("Period Return", f"{(last / float(close.iloc[0]) - 1) * 100:+.1f}%")
c3.metric("Period High", fmt_price(df["High"].max()))
c4.metric("Period Low", fmt_price(df["Low"].min()))
c5.metric("Annual Volatility", f"{annualized_volatility(close) * 100:.1f}%")
c6.metric("Max Drawdown", f"{max_drawdown(close) * 100:.1f}%")
st.caption(f"{symbol} · {len(df)} trading days · {df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y}")

tab_overview, tab_trend, tab_ma, tab_predict, tab_compare = st.tabs(
    ["Overview", "Trend Analysis", "Moving Averages", "AI Prediction", "Stock Comparison"]
)

# ------------------------------------------------------------------ overview

with tab_overview:
    st.plotly_chart(charts.price_chart(df, symbol), width="stretch")
    with st.expander("Historical data"):
        st.dataframe(df.sort_index(ascending=False).style.format(precision=2), width="stretch")
        st.download_button("Download CSV", df.to_csv().encode(), f"{symbol}_history.csv", "text/csv")

# ------------------------------------------------------------------ trend

with tab_trend:
    window = st.slider("Analysis window (trading days)", 20, 250, 60, step=10)
    try:
        t = analyze_trend(close, window=window)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        icon = {"Uptrend": "🟢", "Downtrend": "🔴", "Sideways": "🟡"}[t.trend]
        a, b, c, d = st.columns(4)
        a.metric("Trend", f"{icon} {t.trend}")
        b.metric(f"Change over {window} days", f"{t.period_change_pct:+.2f}%")
        c.metric("Slope", f"{t.slope_pct_per_day:+.3f}% / day", help="Linear regression slope as % of average price")
        d.metric(f"RSI (14): {t.rsi_state}", f"{t.rsi:.1f}", help="Above 70 = overbought, below 30 = oversold")
        st.markdown(
            f"- Price is **{t.price_vs_sma20}** its 20-day average, and the 20-day average is "
            f"**{t.sma20_vs_sma50}** the 50-day average.\n"
            f"- A straight line explains **{t.r_squared * 100:.0f}%** of the price movement in this window "
            f"({'a consistent' if t.r_squared > 0.6 else 'a noisy'} trend)."
        )
    st.plotly_chart(charts.momentum_chart(close, symbol), width="stretch")

# ------------------------------------------------------------------ moving averages

with tab_ma:
    windows = st.multiselect("Moving averages", [10, 20, 50, 100, 200], default=[50, 200])
    st.plotly_chart(charts.moving_average_chart(close, symbol, sorted(windows)), width="stretch")
    if 50 in windows and 200 in windows:
        if len(close) < 200:
            st.info("Select a period of at least one year to see the 200-day average.")
        else:
            state = "above" if close.rolling(50).mean().iloc[-1] > close.rolling(200).mean().iloc[-1] else "below"
            st.markdown(f"The 50-day average is currently **{state}** the 200-day average "
                        f"({'bullish' if state == 'above' else 'bearish'} long-term signal).")

# ------------------------------------------------------------------ prediction

with tab_predict:
    left, mid, right = st.columns([2, 1, 1])
    model_name = left.selectbox("Model", list(MODEL_FACTORIES), index=0)
    test_pct = mid.slider("Test data %", 10, 40, 20, step=5)
    horizon = right.slider("Forecast days", 1, MAX_HORIZON, 10)

    try:
        with st.spinner("Training and evaluating..."):
            result = evaluate_model(close, make_model(model_name), test_pct / 100)
            forecast = forecast_prices(close, make_model(model_name), horizon, result.test_returns_residual_std)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        st.plotly_chart(
            charts.prediction_chart(close, result.predictions, forecast, symbol, result.model_name),
            width="stretch",
        )
        st.caption(
            f"Trained on {result.train_size} days, tested on the most recent {result.test_size} days "
            f"(from {result.split_date:%d %b %Y}). Test predictions are one day ahead, using only prices known "
            "at the time. The forecast band widens because errors build up each day."
        )

        m = result.metrics
        cols = st.columns(5)
        cols[0].metric("RMSE", fmt_price(m["RMSE"]))
        cols[1].metric("MAE", fmt_price(m["MAE"]))
        cols[2].metric("MAPE", f"{m['MAPE %']:.2f}%")
        cols[3].metric("R²", f"{m['R²']:.3f}")
        direction = m["Direction Accuracy %"]
        cols[4].metric("Direction Accuracy", "n/a" if pd.isna(direction) else f"{direction:.1f}%",
                       help="How often the model predicted the correct up/down move")

        f_col, c_col = st.columns([1, 1])
        with f_col:
            st.subheader("Forecast")
            st.dataframe(forecast.style.format(precision=2), width="stretch")
        with c_col:
            st.subheader("Model comparison")
            st.caption("All models evaluated on the same test period. Lower RMSE is better.")
            with st.spinner("Comparing models..."):
                table = compare_models(close, test_fraction=test_pct / 100)
            st.dataframe(table.style.format(precision=2).highlight_min(subset=["RMSE", "MAE"], color="#c8e6c9"),
                         width="stretch")
            naive_rmse = table.loc["Naive (last price)", "RMSE"]
            if m["RMSE"] < naive_rmse:
                st.success(f"{result.model_name} beats the naive baseline by "
                           f"{(1 - m['RMSE'] / naive_rmse) * 100:.1f}% on RMSE.")
            elif result.model_name != "Naive (last price)":
                st.info(f"{result.model_name} does not beat the naive 'tomorrow = today' baseline here. "
                        "This is common: daily stock moves are close to random.")

        if "coefficients" in result.extra:
            with st.expander("What the Linear Regression learned"):
                st.bar_chart(result.extra["coefficients"])
                st.caption("Coefficients on standardised features. ret_i = return i days ago; "
                           "sma_ratio_k = distance of price from its k-day average.")

# ------------------------------------------------------------------ comparison

with tab_compare:
    compare_input = st.text_input("Symbols to compare (comma-separated)", value=f"{symbol}, MSFT, GOOGL")
    try:
        symbols = parse_symbol_list(compare_input)
        if len(symbols) < 2:
            raise DataError("Enter at least two symbols to compare.")
        if len(symbols) > 8:
            raise DataError("Compare at most 8 symbols at a time.")
        closes, failed = {}, []
        with st.spinner("Fetching comparison data..."):
            for s in symbols:
                try:
                    closes[s] = load(s, start_date, end_date)["Close"]
                except DataError:
                    failed.append(s)
        if failed:
            st.warning(f"Skipped (no data): {', '.join(failed)}")
        if len(closes) < 2:
            raise DataError("Need data for at least two symbols.")
        prices = align_closes(closes)
    except (DataError, ValueError) as exc:
        st.error(str(exc))
    else:
        st.plotly_chart(charts.comparison_chart(normalized_performance(prices)), width="stretch")
        st.dataframe(summary_table(prices).style.format(precision=2), width="stretch")
        st.plotly_chart(charts.correlation_heatmap(return_correlation(prices)), width="stretch")
        st.caption("Note: prices are in each stock's own currency; returns are comparable, prices are not.")
