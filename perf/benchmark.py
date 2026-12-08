"""Performance tests for the AI-Based Stock Analysis Dashboard.

Measures four things and writes a Markdown report to docs/PERFORMANCE_RESULTS.md:

1. Computation speed: indicators, trend, model training and forecasting on
   1, 5 and 20 years of daily prices (offline, synthetic data).
2. Data download speed: real Yahoo Finance requests for a few symbols.
3. Page load speed: time until the dashboard is fully drawn in a browser,
   for the first (cold) load and a repeat (cached) load.
4. Concurrent users: several browsers opening the dashboard at the same time.

Usage:
    python perf/benchmark.py                  # all tests against a local app
    python perf/benchmark.py --url https://aryan-stock-dashboard.streamlit.app
    python perf/benchmark.py --skip-browser   # computation + data only
"""

from __future__ import annotations

import argparse
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stockdash import indicators  # noqa: E402
from stockdash.data import fetch_stock_data  # noqa: E402
from stockdash.forecast import forecast_prices  # noqa: E402
from stockdash.fundamentals import fetch_fundamentals  # noqa: E402
from stockdash.models import compare_models, evaluate_model, make_model  # noqa: E402
from stockdash.trend import analyze_trend  # noqa: E402

TRADING_DAYS = 252


def make_prices(n: int, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, n))
    return pd.Series(prices, index=pd.bdate_range("2000-01-03", periods=n), name="Close")


def timed(fn, repeats: int = 5) -> tuple[float, float]:
    """Run fn `repeats` times; return (median, max) in milliseconds."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), max(times)


# ------------------------------------------------------------ 1. computation


def computation_tests() -> list[dict]:
    rows = []
    for years in (1, 5, 20):
        close = make_prices(years * TRADING_DAYS)
        tasks = {
            "All indicators (SMA, EMA, RSI, MACD, volatility, drawdown, crossovers)": lambda c=close: (
                indicators.sma(c, 50), indicators.ema(c, 20), indicators.rsi(c), indicators.macd(c),
                indicators.annualized_volatility(c), indicators.max_drawdown(c),
                indicators.moving_average_crossovers(c)),
            "Trend analysis": lambda c=close: analyze_trend(c),
            "Train + test Linear Regression": lambda c=close: evaluate_model(c, make_model("Linear Regression")),
            "Train + test Random Forest": lambda c=close: evaluate_model(c, make_model("Random Forest")),
            "Compare all 5 models": lambda c=close: compare_models(c),
            "10-day forecast (Linear Regression)": lambda c=close: forecast_prices(c, make_model("Linear Regression"), 10, 0.01),
        }
        for name, fn in tasks.items():
            median, worst = timed(fn, 5)
            rows.append({"Task": name, "History": f"{years} yr ({len(close):,} days)",
                         "Median (ms)": median, "Worst (ms)": worst})
            print(f"  {name:<75} {years:>2} yr  {median:8.1f} ms")
    return rows


# ------------------------------------------------------------- 2. data fetch


def data_tests(symbols: list[str]) -> list[dict]:
    rows = []
    end = date.today()
    for symbol in symbols:
        for label, start in (("1 year", end - timedelta(days=365)), ("5 years", end - timedelta(days=5 * 365))):
            try:
                t0 = time.perf_counter()
                df = fetch_stock_data(symbol, start, end)
                ms = (time.perf_counter() - t0) * 1000
                rows.append({"Request": f"Price history {symbol}", "Range": label, "Rows": len(df), "Time (ms)": ms, "Result": "OK"})
            except Exception as exc:  # network problems are reported, not fatal
                rows.append({"Request": f"Price history {symbol}", "Range": label, "Rows": 0, "Time (ms)": float("nan"), "Result": type(exc).__name__})
            print(f"  {rows[-1]['Request']:<30} {label:<8} {rows[-1]['Time (ms)']:8.0f} ms  {rows[-1]['Result']}")
        try:
            t0 = time.perf_counter()
            f = fetch_fundamentals(symbol)
            ms = (time.perf_counter() - t0) * 1000
            rows.append({"Request": f"Fundamentals {symbol}", "Range": "-", "Rows": 1, "Time (ms)": ms, "Result": "OK" if f.source == "Yahoo Finance" else "OK (backup calculation)"})
        except Exception as exc:
            rows.append({"Request": f"Fundamentals {symbol}", "Range": "-", "Rows": 0, "Time (ms)": float("nan"), "Result": type(exc).__name__})
        print(f"  {rows[-1]['Request']:<30} {'-':<8} {rows[-1]['Time (ms)']:8.0f} ms  {rows[-1]['Result']}")
    return rows


# ------------------------------------------------------- 3 & 4. browser tests


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_local_app() -> tuple[subprocess.Popen, str]:
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return proc, url
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Streamlit did not start")


def page_ready_ms(page, url: str, timeout_ms: int = 120_000) -> float:
    """Open the dashboard and wait until the metric cards and a chart are drawn."""
    t0 = time.perf_counter()
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    frame = page
    # Streamlit Community Cloud serves the app inside an iframe.
    if "streamlit.app" in url:
        page.wait_for_selector("iframe", timeout=timeout_ms)
        frame = page.frame_locator("iframe").first
        frame.locator('[data-testid="stMetric"]').first.wait_for(timeout=timeout_ms)
        frame.locator(".js-plotly-plot").first.wait_for(timeout=timeout_ms)
    else:
        page.wait_for_selector('[data-testid="stMetric"]', timeout=timeout_ms)
        page.wait_for_selector(".js-plotly-plot", timeout=timeout_ms)
    # Wait until Streamlit has finished running the script.
    try:
        target = frame if frame is not page else page
        target.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    return (time.perf_counter() - t0) * 1000


def launch(p):
    """Launch Chromium; fall back to a system copy if Playwright's own is missing."""
    try:
        return p.chromium.launch()
    except Exception:
        path = os.environ.get("CHROMIUM_PATH", "/opt/pw-browsers/chromium")
        return p.chromium.launch(executable_path=path, args=["--headless", "--no-sandbox"])


def browser_tests(url: str, users: int) -> tuple[list[dict], list[dict]]:
    from playwright.sync_api import sync_playwright

    load_rows, concurrent_rows = [], []
    with sync_playwright() as p:
        browser = launch(p)
        for label in ("First load (cold, data downloaded)", "Repeat load 1 (cached)",
                      "Repeat load 2 (cached)", "Repeat load 3 (cached)"):
            ctx = browser.new_context(viewport={"width": 1400, "height": 900})
            page = ctx.new_page()
            try:
                ms = page_ready_ms(page, url)
                load_rows.append({"Load": label, "Time to fully drawn (s)": ms / 1000, "Result": "OK"})
            except Exception as exc:
                load_rows.append({"Load": label, "Time to fully drawn (s)": float("nan"), "Result": type(exc).__name__})
            print(f"  {label:<40} {load_rows[-1]['Time to fully drawn (s)']:6.2f} s")
            ctx.close()
        browser.close()

    # Concurrent users: separate browser processes in threads.
    import concurrent.futures as cf

    def one_user(_):
        with sync_playwright() as p:
            b = launch(p)
            page = b.new_page(viewport={"width": 1400, "height": 900})
            try:
                return page_ready_ms(page, url), None
            except Exception as exc:
                return float("nan"), type(exc).__name__
            finally:
                b.close()

    for n in sorted({1, max(1, users // 2), users}):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(one_user, range(n)))
        wall = time.perf_counter() - t0
        times = [r[0] / 1000 for r in results if r[1] is None]
        failures = sum(1 for r in results if r[1] is not None)
        concurrent_rows.append({
            "Users at once": n,
            "Average load (s)": statistics.mean(times) if times else float("nan"),
            "Slowest load (s)": max(times) if times else float("nan"),
            "Total wall time (s)": wall,
            "Failures": failures,
        })
        print(f"  {n} users: avg {concurrent_rows[-1]['Average load (s)']:.2f} s, "
              f"slowest {concurrent_rows[-1]['Slowest load (s)']:.2f} s, failures {failures}")
    return load_rows, concurrent_rows


# ------------------------------------------------------------------ report


def md_table(rows: list[dict], decimals: int = 1) -> str:
    if not rows:
        return "_Not run._\n"
    df = pd.DataFrame(rows)
    for col in df.select_dtypes("number").columns:
        if col not in ("Rows", "Users at once", "Failures"):
            df[col] = df[col].map(lambda v: "-" if pd.isna(v) else f"{v:,.{decimals}f}")
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="Test this running app instead of starting a local one")
    parser.add_argument("--users", type=int, default=5, help="Most users at once in the concurrency test")
    parser.add_argument("--symbols", default="AAPL,RELIANCE.NS,TCS.NS")
    parser.add_argument("--skip-browser", action="store_true")
    parser.add_argument("--skip-network", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "docs" / "PERFORMANCE_RESULTS.md"))
    args = parser.parse_args()

    print("1. Computation speed")
    comp = computation_tests()

    data = []
    if not args.skip_network:
        print("2. Data download speed")
        data = data_tests([s.strip() for s in args.symbols.split(",") if s.strip()])

    loads, conc, target = [], [], "-"
    if not args.skip_browser:
        proc = None
        url = args.url
        if not url:
            proc, url = start_local_app()
        target = url
        print(f"3-4. Page load and concurrent users ({url})")
        try:
            loads, conc = browser_tests(url, args.users)
        finally:
            if proc:
                proc.terminate()

    lines = [
        "# Performance Test Results",
        "",
        f"Run on {date.today():%d %B %Y}. Machine: {platform.system()} {platform.machine()}, "
        f"{os.cpu_count()} CPU cores, Python {platform.python_version()}. App tested: {target}.",
        "",
        "Generated by `python perf/benchmark.py`. Timings change from run to run and machine to machine;",
        "network times depend on Yahoo Finance and the internet connection.",
        "",
        "## 1. Computation speed (synthetic daily prices, no network)",
        "",
        md_table(comp),
        "## 2. Data download speed (live Yahoo Finance)",
        "",
        md_table(data, 0),
        "## 3. Page load speed (browser, until metric cards and charts are drawn)",
        "",
        md_table(loads, 2),
        "## 4. Concurrent users",
        "",
        md_table(conc, 2),
    ]
    Path(args.out).write_text("\n".join(lines))
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
