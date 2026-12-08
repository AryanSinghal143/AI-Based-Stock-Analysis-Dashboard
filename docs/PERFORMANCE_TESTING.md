# Performance Testing

This document describes how the dashboard's performance was tested, what was
found, the improvement made, and the final results. The raw numbers from the
latest run are in [PERFORMANCE_RESULTS.md](PERFORMANCE_RESULTS.md).

## 1. Objectives

1. Measure how long each analysis step takes as the amount of price history grows.
2. Measure how long data takes to arrive from Yahoo Finance.
3. Measure how long a user waits for the dashboard to appear in a browser.
4. Check that the app keeps working when several people use it at the same time.
5. Find the slowest part of the app and improve it.

## 2. Tools and method

| Test | Tool | How it works |
|---|---|---|
| Computation speed | `perf/benchmark.py` with Python `time.perf_counter` | Each step runs 5 times on 1, 5 and 20 years of synthetic daily prices; the median and worst times are recorded. |
| Data download | `perf/benchmark.py` | Real requests to Yahoo Finance for AAPL, RELIANCE.NS and TCS.NS (1-year and 5-year history, plus fundamentals). |
| Page load | Playwright (headless Chromium) | A fresh browser opens the app and the timer stops when the metric cards and charts are drawn and Streamlit has finished running. |
| Concurrent users | Playwright, one browser per user in parallel threads | 1, 2 and 5 users open the app at the same moment. |
| Profiling | Python `cProfile` with Streamlit's `AppTest` | Shows which functions take the most time in one run of the app. |
| Regression guard | `tests/test_performance.py` (pytest) | 7 automated tests fail if a step becomes much slower than its time budget. |

Test machine: Linux cloud container, 4 CPU cores, Python 3.13. In the
concurrent-user test the browsers and the app share the same 4 cores, so those
times are pessimistic.

## 3. Bottleneck found

Profiling one run of the app (after the data was already cached) showed:

| Part of the run | Time |
|---|---|
| Whole script | 2.36 s |
| `compare_models` (trains all 5 models for the comparison table) | 1.55 s |
| Random Forest training inside it | 1.38 s |
| Building all charts | about 0.5 s |
| Indicators and trend analysis | under 0.05 s |

Streamlit reruns the whole script after every click (changing a tab setting,
moving a slider, choosing moving averages). The price data was cached, but the
models were retrained from scratch every time, even when nothing about them
had changed.

## 4. Improvement

Model evaluation, the forecast and the model comparison are now cached with
`st.cache_data`. The cache key is the price series plus the model settings
(model, test %, forecast days), so results are recalculated only when one of
those changes, and they expire after an hour like the price data.

| Measurement | Before | After | Change |
|---|---|---|---|
| Script rerun after a click (AppTest) | 1.10 s | 0.45 s | 59% faster |
| Repeat page load in a browser | 4.5 s | 3.6 s | 20% faster |
| First page load (data downloaded) | 8.1 s | 6.8 s | 16% faster |
| 2 users at once, average load | 6.1 s | 5.9 s | about the same |
| 5 users at once, average load | 17.4 s | 12.9 s | 26% faster |
| Failures with 5 users | 0 | 0 | - |

## 5. Results summary (after the improvement)

- **Indicators and trend analysis** take about 2-11 ms even on 20 years of data, so they are effectively instant.
- **Linear Regression** trains and tests in about 15 ms; **Random Forest** in about 0.4 s on 5 years and 0.9 s on 20 years. Random Forest is the slowest step, which is why its results are cached.
- **Time grows roughly in proportion to the amount of data** (an automated test checks there is no hidden step that grows faster).
- **Yahoo Finance downloads** take 0.2-0.9 s for price history. Fundamentals take about 1.1-1.8 s because Yahoo often refuses the first request from cloud servers and the app retries or uses its backup calculation; they are cached for 6 hours.
- **Page load**: about 3.6 s for a repeat visit and about 7 s for the first visit to a symbol locally (most of the first-visit time is downloading data).
- **Concurrent users**: 5 people at once all got a working dashboard with no errors.

### Live app (Streamlit Community Cloud)

Measured with the app already awake, from a separate cloud machine
([PERFORMANCE_RESULTS_LIVE.md](PERFORMANCE_RESULTS_LIVE.md)):

| Measurement | Time |
|---|---|
| First load | 8.1 s |
| Repeat load (average of 3) | 7.7 s |
| 3 users at once, average load | 11.9 s |
| Failures with 3 users | 0 |

The live app is slower than the local test because the free Streamlit Cloud
server has less CPU, the page loads through Streamlit's sign-in redirect and
wrapper page, and data travels over the internet. Every load still completed
without errors.

## 6. Limitations

- Streamlit Community Cloud gives the free app limited CPU and memory and puts it to sleep when unused, so the first visit after a long idle period can take 30 seconds or more while it wakes up.
- Yahoo Finance speed and rate limits are outside the app's control.
- The concurrency test is small (5 users) because it runs from a single machine; it is a sanity check, not a full load test.

## 7. How to run the performance tests

```bash
pip install -r requirements-dev.txt
```

```bash
pytest tests/test_performance.py -v
```

```bash
python perf/benchmark.py
```

```bash
python perf/benchmark.py --url https://aryan-stock-dashboard.streamlit.app --users 3 --out docs/PERFORMANCE_RESULTS_LIVE.md
```

The benchmark starts the app itself unless `--url` is given, and writes its
results to `docs/PERFORMANCE_RESULTS.md` (or the file given with `--out`). If Playwright cannot find its own
browser, set `CHROMIUM_PATH` to a Chrome/Chromium executable.
