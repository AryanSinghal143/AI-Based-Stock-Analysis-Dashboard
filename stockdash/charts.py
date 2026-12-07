"""Interactive Plotly charts used by the dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .indicators import macd, moving_average_crossovers, rsi, sma

UP, DOWN = "#26a69a", "#ef5350"
ACTUAL, PREDICTED, FORECAST = "#1f77b4", "#ff7f0e", "#9467bd"


def _layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    fig.update_layout(
        title=title,
        height=height,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def price_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Candlestick chart with a volume panel underneath."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
        ),
        row=1, col=1,
    )
    colors = [UP if c >= o else DOWN for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=False)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return _layout(fig, f"{symbol} Price and Volume", height=600)


def moving_average_chart(close: pd.Series, symbol: str, windows: list[int]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Close", line=dict(color="#555", width=1.5)))
    for w in windows:
        fig.add_trace(go.Scatter(x=close.index, y=sma(close, w), name=f"SMA {w}", line=dict(width=2)))

    if 50 in windows and 200 in windows:
        crosses = moving_average_crossovers(close, 50, 200)
        for signal, color, marker in (("Golden Cross", UP, "triangle-up"), ("Death Cross", DOWN, "triangle-down")):
            pts = crosses[crosses["Signal"] == signal]
            if not pts.empty:
                fig.add_trace(
                    go.Scatter(
                        x=pts["Date"], y=pts["Close"], mode="markers", name=signal,
                        marker=dict(color=color, size=14, symbol=marker, line=dict(color="white", width=1)),
                    )
                )
    fig.update_yaxes(title_text="Price")
    return _layout(fig, f"{symbol} Moving Averages")


def momentum_chart(close: pd.Series, symbol: str) -> go.Figure:
    """RSI and MACD panels."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("RSI (14)", "MACD (12, 26, 9)"))
    fig.add_trace(go.Scatter(x=close.index, y=rsi(close), name="RSI", line=dict(color=FORECAST)), row=1, col=1)
    for level, color in ((70, DOWN), (30, UP)):
        fig.add_hline(y=level, line_dash="dash", line_color=color, row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=1)

    m = macd(close)
    fig.add_trace(go.Scatter(x=m.index, y=m["MACD"], name="MACD", line=dict(color=ACTUAL)), row=2, col=1)
    fig.add_trace(go.Scatter(x=m.index, y=m["Signal"], name="Signal", line=dict(color=PREDICTED)), row=2, col=1)
    fig.add_trace(
        go.Bar(x=m.index, y=m["Histogram"], name="Histogram",
               marker_color=[UP if v >= 0 else DOWN for v in m["Histogram"]]),
        row=2, col=1,
    )
    return _layout(fig, f"{symbol} Momentum Indicators", height=550)


def prediction_chart(close: pd.Series, predictions: pd.DataFrame, forecast: pd.DataFrame | None,
                     symbol: str, model_name: str) -> go.Figure:
    """Training history, test-period actual vs predicted, and the future forecast."""
    fig = go.Figure()
    train_part = close[close.index < predictions.index[0]]
    fig.add_trace(go.Scatter(x=train_part.index, y=train_part, name="Training period",
                             line=dict(color="#aaa", width=1)))
    fig.add_trace(go.Scatter(x=predictions.index, y=predictions["Actual"], name="Actual (test)",
                             line=dict(color=ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=predictions.index, y=predictions["Predicted"], name="Predicted (test)",
                             line=dict(color=PREDICTED, width=2, dash="dot")))

    if forecast is not None and not forecast.empty:
        if {"Lower", "Upper"} <= set(forecast.columns):
            fig.add_trace(go.Scatter(
                x=list(forecast.index) + list(forecast.index[::-1]),
                y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                fill="toself", fillcolor="rgba(148,103,189,0.18)", line=dict(width=0),
                name="95% range", hoverinfo="skip",
            ))
        # Connect the forecast line to the last real price.
        fx = [close.index[-1]] + list(forecast.index)
        fy = [close.iloc[-1]] + list(forecast["Forecast"])
        fig.add_trace(go.Scatter(x=fx, y=fy, name="Forecast", line=dict(color=FORECAST, width=2.5),
                                 mode="lines+markers", marker=dict(size=5)))

    fig.add_vline(x=predictions.index[0], line_dash="dash", line_color="#888")
    fig.update_yaxes(title_text="Price")
    return _layout(fig, f"{symbol}: {model_name}", height=550)


def comparison_chart(normalized: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for symbol in normalized.columns:
        fig.add_trace(go.Scatter(x=normalized.index, y=normalized[symbol], name=symbol, line=dict(width=2)))
    fig.add_hline(y=100, line_dash="dash", line_color="#888")
    fig.update_yaxes(title_text="Value of 100 invested")
    return _layout(fig, "Relative Performance (rebased to 100)")


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdBu",
        text=corr.round(2).values, texttemplate="%{text}", hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
    ))
    return _layout(fig, "Correlation of Daily Returns", height=420)
