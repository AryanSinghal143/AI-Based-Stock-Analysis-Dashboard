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
from stockdash.fundamentals import FundamentalsError, fetch_fundamentals, format_large_number, format_ratio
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


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _cached_fundamentals(symbol: str):
    # FundamentalsError is raised (not returned), so Streamlit does not cache a failed attempt.
    return fetch_fundamentals(symbol)


# Model training is the slowest step (comparing all models takes about a second).
# Cache results so clicking around the dashboard does not retrain unchanged models.
@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def cached_evaluation(close: pd.Series, model_name: str, test_fraction: float):
    return evaluate_model(close, make_model(model_name), test_fraction)


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def cached_forecast(close: pd.Series, model_name: str, horizon: int, residual_std: float):
    return forecast_prices(close, make_model(model_name), horizon, residual_std)


@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def cached_comparison(close: pd.Series, test_fraction: float):
    return compare_models(close, test_fraction=test_fraction)


def load_fundamentals(symbol: str):
    """Return (fundamentals or None, True if Yahoo could not be reached)."""
    try:
        return _cached_fundamentals(symbol), False
    except FundamentalsError:
        return None, True


def fmt_price(value: float) -> str:
    return f"{value:,.2f}"


GITHUB_URL = "https://github.com/AryanSinghal143/AI-Based-Stock-Analysis-Dashboard"
QUICK_PICKS = ["AAPL", "MSFT", "GOOGL", "TCS.NS", "RELIANCE.NS", "INFY.NS"]
PERIODS = {"1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5}

st.html(
    """
    <style>
    .hero {background: linear-gradient(120deg, #14213D 0%, #1E3A6B 100%); border-radius: 18px;
           padding: 26px 32px; margin-bottom: 8px; color: #F6F5F0;}
    .hero .eyebrow {font-size: 0.78rem; letter-spacing: 0.18em; font-weight: 600; color: #F3A35E;}
    .hero h1 {font-family: 'Space Grotesk', sans-serif; font-size: 2.1rem; font-weight: 700;
              color: #FFFFFF; margin: 4px 0 6px 0; padding: 0;}
    .hero p {margin: 0; color: #C9D3E3; font-size: 1rem;}
    .footer {color: #6B7280; font-size: 0.85rem;}
    </style>
    """
)


def pick_symbol() -> None:
    """Copy a quick-pick choice into the symbol box, then clear the pick."""
    if st.session_state.get("quick_pick"):
        st.session_state["symbol"] = st.session_state["quick_pick"]
        st.session_state["quick_pick"] = None


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown("## :material/monitoring: Stock Dashboard")
    st.caption("Trend analysis and ML price prediction")
    st.text_input("Stock symbol", value="AAPL", key="symbol", help="Yahoo Finance ticker, e.g. AAPL or TCS.NS")
    symbol_input = st.session_state["symbol"]
    st.pills("Quick pick", QUICK_PICKS, key="quick_pick", on_change=pick_symbol)

    today = date.today()
    preset = st.segmented_control("Period", [*PERIODS, "Custom"], default="3Y", required=True)
    if preset == "Custom":
        start_date = st.date_input("Start date", value=today - timedelta(days=3 * 365), max_value=today)
        end_date = st.date_input("End date", value=today, max_value=today)
    else:
        start_date, end_date = today - timedelta(days=365 * PERIODS[preset]), today

    with st.expander("Example symbols"):
        for market, symbols in EXAMPLE_SYMBOLS.items():
            st.markdown(f"**{market}:** {symbols}")

    st.divider()
    st.markdown(f"Made by **Aryan Singhal**  \n[:material/code: Source code on GitHub]({GITHUB_URL})")
    st.caption("Educational project. Predictions are statistical estimates, not investment advice.")

# ------------------------------------------------------------------ header

st.html(
    """
    <div class="hero">
      <div class="eyebrow">AI-BASED STOCK ANALYSIS</div>
      <h1>Stock Analysis Dashboard</h1>
      <p>Historical trends, technical indicators and Machine Learning price prediction, measured honestly.</p>
    </div>
    """
)

try:
    symbol = normalize_symbol(symbol_input)
    validate_dates(start_date, end_date)
    with st.spinner(f"Fetching {symbol} data from Yahoo Finance..."):
        df = load(symbol, start_date, end_date)
except DataError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

close = df["Close"]
last, prev = float(close.iloc[-1]), float(close.iloc[-2]) if len(close) > 1 else float(close.iloc[-1])
day_change = (last / prev - 1) * 100

title_col, badge_col = st.columns([3, 2], vertical_alignment="center")
with title_col:
    fundamentals, fundamentals_failed = load_fundamentals(symbol)
    company = fundamentals.name if fundamentals and fundamentals.name else None
    st.markdown(f"## {symbol}")
    if company and company.upper() != symbol:
        st.markdown(f"**{company}**")
    st.caption(f"{len(df)} trading days · {df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y} · Source: Yahoo Finance")
with badge_col:
    badges = st.container(horizontal=True, horizontal_alignment="right")
    with badges:
        st.badge(f"{day_change:+.2f}% today", icon=":material/arrow_upward:" if day_change >= 0 else
                 ":material/arrow_downward:", color="green" if day_change >= 0 else "red")
        try:
            header_trend = analyze_trend(close, window=60).trend
        except ValueError:
            header_trend = None
        if header_trend:
            st.badge(f"60-day {header_trend.lower()}",
                     color={"Uptrend": "green", "Downtrend": "red", "Sideways": "orange"}[header_trend],
                     icon=":material/timeline:")

spark = close.iloc[-120:].round(2).tolist()
row1 = st.columns(3)
row1[0].metric("Last Close", fmt_price(last), f"{day_change:+.2f}%", border=True, chart_data=spark,
               chart_type="area", height="stretch")
row1[1].metric("Period Return", f"{(last / float(close.iloc[0]) - 1) * 100:+.1f}%", border=True, height="stretch",
               help="Change from the first to the last close in the selected period")
row1[2].metric("Annual Volatility", f"{annualized_volatility(close) * 100:.1f}%", border=True, height="stretch",
               help="How much the price swings in a typical year")
row2 = st.columns(3)
row2[0].metric("Period High", fmt_price(df["High"].max()), border=True)
row2[1].metric("Period Low", fmt_price(df["Low"].min()), border=True)
row2[2].metric("Max Drawdown", f"{max_drawdown(close) * 100:.1f}%", border=True,
               help="Biggest fall from a peak during the period")

tab_overview, tab_trend, tab_ma, tab_predict, tab_compare = st.tabs([
    ":material/candlestick_chart: Overview",
    ":material/trending_up: Trend Analysis",
    ":material/stacked_line_chart: Moving Averages",
    ":material/smart_toy: AI Prediction",
    ":material/compare_arrows: Stock Comparison",
])

# ------------------------------------------------------------------ overview

with tab_overview:
    if fundamentals and fundamentals.has_ratios():
        with st.container(border=True):
            st.markdown("#### :material/account_balance: Company fundamentals")
            f = fundamentals
            cur = f.currency
            fc = st.columns(6)
            fc[0].metric("Market Cap", format_large_number(f.market_cap, cur),
                         help="Total value of all shares: share price × number of shares")
            fc[1].metric("P/E (trailing)", format_ratio(f.trailing_pe),
                         help="Price ÷ earnings per share over the last 12 months. "
                              "How many years of current profit the price represents.")
            fc[2].metric("Forward P/E", format_ratio(f.forward_pe),
                         help="Price ÷ analysts' expected earnings per share for the next 12 months")
            fc[3].metric("EPS (trailing)", format_ratio(f.trailing_eps, 2),
                         help=f"Earnings per share over the last 12 months{f' ({cur})' if cur else ''}")
            fc[4].metric("Price / Book", format_ratio(f.price_to_book),
                         help="Price ÷ book value (assets minus liabilities) per share")
            fc[5].metric("Dividend Yield", format_ratio(f.dividend_yield_pct, 2, "%"),
                         help="Yearly dividend as a % of the share price")
            details = " · ".join(x for x in (f.sector, f.industry) if x)
            source = ("Latest values from Yahoo Finance" if f.source == "Yahoo Finance"
                      else f.source + " (Yahoo's company profile was busy)")
            st.caption((details + " · " if details else "") + source +
                       ". Shown for context; the prediction models use prices only.")
    elif fundamentals_failed:
        warn, retry = st.columns([5, 1], vertical_alignment="center")
        warn.info("Company fundamentals (P/E, EPS) could not be loaded from Yahoo Finance right now. "
                  "Yahoo limits how often it answers; try again in a minute.", icon=":material/cloud_off:")
        if retry.button("Try again", icon=":material/refresh:"):
            st.rerun()
    else:
        st.caption(":material/info: Company fundamentals (P/E, EPS) are not available for this symbol "
                   "(indices and some symbols have none).")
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
        left, right = st.columns([3, 2])
        with left:
            a, b = st.columns(2)
            a.metric("Trend", f"{icon} {t.trend}", border=True)
            b.metric(f"Change over {window} days", f"{t.period_change_pct:+.2f}%", border=True)
            c, d = st.columns(2)
            c.metric("Slope (per day)", f"{t.slope_pct_per_day:+.3f}%", border=True,
                     help="Linear regression slope as % of average price")
            d.metric("RSI state", t.rsi_state, border=True, help="Above 70 = overbought, below 30 = oversold")
        with right, st.container(border=True):
            st.plotly_chart(charts.rsi_gauge(t.rsi), width="stretch", config={"displayModeBar": False})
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
            result = cached_evaluation(close, model_name, test_pct / 100)
            forecast = cached_forecast(close, model_name, horizon, result.test_returns_residual_std)
        with st.spinner("Comparing models..."):
            table = cached_comparison(close, test_pct / 100)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        m = result.metrics
        naive_rmse = table.loc["Naive (last price)", "RMSE"]
        next_price = float(forecast["Forecast"].iloc[0])
        k1, k2, k3 = st.columns(3)
        k1.metric(f"Forecast for {forecast.index[0]:%d %b %Y}", fmt_price(next_price),
                  f"{(next_price / last - 1) * 100:+.2f}% vs last close", border=True, height="stretch")
        k2.metric("Average test error (MAPE)", f"{m['MAPE %']:.2f}%", border=True, height="stretch",
                  help="Average % gap between predicted and actual prices on unseen test days")
        if result.model_name == "Naive (last price)":
            k3.metric("Beats the 'no change' guess?", "This is the baseline", border=True, height="stretch")
        elif m["RMSE"] < naive_rmse:
            k3.metric("Beats the 'no change' guess?", "Yes", f"{(1 - m['RMSE'] / naive_rmse) * 100:.1f}% lower RMSE",
                      border=True, height="stretch")
        else:
            k3.metric("Beats the 'no change' guess?", "No", f"{(m['RMSE'] / naive_rmse - 1) * 100:.1f}% higher RMSE",
                      delta_color="inverse", border=True, height="stretch")

        st.plotly_chart(
            charts.prediction_chart(close, result.predictions, forecast, symbol, result.model_name),
            width="stretch",
        )
        st.caption(
            f"Trained on {result.train_size} days, tested on the most recent {result.test_size} days "
            f"(from {result.split_date:%d %b %Y}). Test predictions are one day ahead, using only prices known "
            "at the time. The forecast band widens because errors build up each day."
        )

        cols = st.columns(5)
        cols[0].metric("RMSE", fmt_price(m["RMSE"]), border=True)
        cols[1].metric("MAE", fmt_price(m["MAE"]), border=True)
        cols[2].metric("MAPE", f"{m['MAPE %']:.2f}%", border=True)
        cols[3].metric("R²", f"{m['R²']:.3f}", border=True)
        direction = m["Direction Accuracy %"]
        cols[4].metric("Direction Accuracy", "n/a" if pd.isna(direction) else f"{direction:.1f}%", border=True,
                       help="How often the model predicted the correct up/down move")

        f_col, c_col = st.columns([1, 1])
        with f_col:
            st.subheader("Forecast")
            shown = forecast.set_axis(forecast.index.strftime("%a %d %b %Y")).rename_axis("Date")
            st.dataframe(shown.style.format(precision=2), width="stretch")
        with c_col:
            st.subheader("Model comparison")
            st.caption("All models evaluated on the same test period. Lower RMSE is better.")
            st.dataframe(table.style.format(precision=2).highlight_min(subset=["RMSE", "MAE"], color="#CDEBE6"),
                         width="stretch")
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
        st.error(str(exc), icon=":material/error:")
    else:
        st.plotly_chart(charts.comparison_chart(normalized_performance(prices)), width="stretch")
        st.dataframe(summary_table(prices).style.format(precision=2), width="stretch")
        st.plotly_chart(charts.correlation_heatmap(return_correlation(prices)), width="stretch")
        st.caption("Note: prices are in each stock's own currency; returns are comparable, prices are not.")

# ------------------------------------------------------------------ footer

st.divider()
f1, f2, f3 = st.columns(3)
f1.markdown("**About**  \nMCA Semester II project: stock trend analysis and short-term price prediction "
            "with Linear Regression, tested against a 'no change' baseline.")
f2.markdown("**Data**  \nDaily prices from Yahoo Finance via yfinance, cached for one hour.")
f3.markdown(f"**Author**  \nAryan Singhal · [GitHub repository]({GITHUB_URL})")
st.html('<p class="footer">Educational project. Predictions are statistical estimates, not investment advice.</p>')
