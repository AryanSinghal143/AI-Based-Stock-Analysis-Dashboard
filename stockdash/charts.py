"""Interactive Plotly charts used by the dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .indicators import macd, moving_average_crossovers, rsi, sma

UP, DOWN = "#2E9E8F", "#D64545"
ACTUAL, PREDICTED, FORECAST = "#2A6FBF", "#E07A2F", "#7B4FB8"
INK, MUTED, GRID = "#14213D", "#8A93A6", "#E4E1D6"
COLORWAY = ["#2A6FBF", "#E07A2F", "#2E9E8F", "#7B4FB8", "#D64545", "#8A93A6", "#C9A227", INK]
FONT = "Inter, Arial, sans-serif"


def _layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    """Shared look for every chart: transparent background, light grid, theme colours."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, " + FONT, size=18, color=INK), x=0.01),
        height=height,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(family=FONT, color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FDFCF9",
        colorway=COLORWAY,
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False)
    return fig


RANGE_BUTTONS = dict(
    buttons=[
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=6, label="6M", step="month", stepmode="backward"),
        dict(count=1, label="1Y", step="year", stepmode="backward"),
        dict(step="all", label="All"),
    ],
    bgcolor="#ECEAE2", activecolor="#F3C9A8", font=dict(color=INK), x=0, y=1.0, yanchor="bottom",
)


def rsi_gauge(value: float) -> go.Figure:
    """Gauge from 0 to 100 with oversold (<30) and overbought (>70) zones shaded."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(font=dict(family="Space Grotesk, " + FONT, size=40, color=INK), valueformat=".1f"),
        title=dict(text="RSI (14)", font=dict(family=FONT, size=15, color=INK)),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 30, 70, 100], tickcolor=MUTED),
            bar=dict(color=INK, thickness=0.25),
            bgcolor="#FDFCF9",
            borderwidth=0,
            steps=[
                dict(range=[0, 30], color="#CDEBE6"),
                dict(range=[30, 70], color="#ECEAE2"),
                dict(range=[70, 100], color="#F6D3D3"),
            ],
        ),
    ))
    fig.update_layout(height=230, margin=dict(l=36, r=36, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=INK))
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
    fig.update_xaxes(rangeselector=RANGE_BUTTONS, row=1, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return _layout(fig, f"{symbol} Price and Volume", height=600)


def moving_average_chart(close: pd.Series, symbol: str, windows: list[int]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Close", line=dict(color=INK, width=1.5)))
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
                             line=dict(color=MUTED, width=1)))
    fig.add_trace(go.Scatter(x=predictions.index, y=predictions["Actual"], name="Actual (test)",
                             line=dict(color=ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=predictions.index, y=predictions["Predicted"], name="Predicted (test)",
                             line=dict(color=PREDICTED, width=2, dash="dot")))

    if forecast is not None and not forecast.empty:
        if {"Lower", "Upper"} <= set(forecast.columns):
            fig.add_trace(go.Scatter(
                x=list(forecast.index) + list(forecast.index[::-1]),
                y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                fill="toself", fillcolor="rgba(123,79,184,0.16)", line=dict(width=0),
                name="95% range", hoverinfo="skip",
            ))
        # Connect the forecast line to the last real price.
        fx = [close.index[-1]] + list(forecast.index)
        fy = [close.iloc[-1]] + list(forecast["Forecast"])
        fig.add_trace(go.Scatter(x=fx, y=fy, name="Forecast", line=dict(color=FORECAST, width=2.5),
                                 mode="lines+markers", marker=dict(size=5)))

    fig.add_vline(x=predictions.index[0], line_dash="dash", line_color=MUTED)
    fig.update_yaxes(title_text="Price")
    return _layout(fig, f"{symbol}: {model_name}", height=550)


def comparison_chart(normalized: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for symbol in normalized.columns:
        fig.add_trace(go.Scatter(x=normalized.index, y=normalized[symbol], name=symbol, line=dict(width=2)))
    fig.add_hline(y=100, line_dash="dash", line_color=MUTED)
    fig.update_yaxes(title_text="Value of 100 invested")
    return _layout(fig, "Relative Performance (rebased to 100)")


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale=[[0, "#D64545"], [0.5, "#FDFCF9"], [1, "#2A6FBF"]],
        text=corr.round(2).values, texttemplate="%{text}", hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
    ))
    return _layout(fig, "Correlation of Daily Returns", height=420)
