# How to Run and Present the Project

## Part 1: Run it on your laptop (Windows)

### One-time setup

1. Install **Python 3.11 or later** from https://www.python.org/downloads/.
   On the first installer screen, tick **"Add python.exe to PATH"**.
2. Install **Git** from https://git-scm.com/download/win.
3. Open **Command Prompt** and download the project:

   ```bat
   git clone https://github.com/AryanSinghal143/AI-Based-Stock-Analysis-Dashboard.git
   cd AI-Based-Stock-Analysis-Dashboard
   ```

4. Create a virtual environment and install the libraries (takes 2–5 minutes):

   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```

### Every time you run it

```bat
cd AI-Based-Stock-Analysis-Dashboard
.venv\Scripts\activate
streamlit run app.py
```

The dashboard opens in your browser at http://localhost:8501. Press `Ctrl + C` in the
Command Prompt to stop it.

On Linux or macOS, use `source .venv/bin/activate` instead of `.venv\Scripts\activate`.

### Run the tests

```bat
pytest
```

Expected output: `55 passed` (48 functional tests and 7 performance tests).

### Re-run the experiments in the report

```bat
python -m experiments.run_experiments
```

This downloads data for 1 Dec 2023 – 1 Dec 2026 and writes the result tables to
`experiments/results/`.

### Common problems

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python and tick "Add python.exe to PATH" |
| `No data returned for this symbol` | Check the symbol (Indian stocks need `.NS`, e.g. `TCS.NS`) and your internet connection |
| `ModuleNotFoundError` | You forgot `.venv\Scripts\activate`, or run `pip install -r requirements.txt` again |
| Page is slow the first time | Normal: it is downloading data. Later loads use a 1-hour cache |

## Part 2: Deploy it online (Streamlit Community Cloud, free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `AryanSinghal143/AI-Based-Stock-Analysis-Dashboard`, branch `main`,
   main file `app.py`.
4. Under **Advanced settings**, choose Python **3.13**.
5. Click **Deploy**. After 2–5 minutes you get a public link.

**Live app:** https://aryan-stock-dashboard.streamlit.app

Open it 5–10 minutes before presenting: free apps sleep after a few days without visitors.

Put that link in your report and slides. **Keep the laptop version ready as a backup**
in case the college internet is slow.

## Part 3: Demo script (about 8 minutes)

| Time | Tab | What to show and say |
|---|---|---|
| 0:00 | (slides) | Problem: stock data is large and hard for beginners to analyse; many student predictors report misleading accuracy |
| 1:00 | Sidebar | Click `AAPL` under Quick pick and choose `3Y`. "Data comes live from the Yahoo Finance API." Point out the trend badge and the six statistic cards at the top |
| 2:00 | Overview | Company fundamentals card: "P/E is price divided by yearly earnings per share; it is shown for context, the models use prices only." Candlestick chart: green = price closed higher, red = lower. Click the `1M` button to zoom into a month. Open "Historical data" and click Download CSV |
| 3:00 | Trend Analysis | Read out the trend and slope, then the RSI gauge. "RSI above 70 is overbought, below 30 oversold." Move the window slider from 60 to 200 days |
| 4:00 | Moving Averages | Show 50 and 200-day lines and a Golden Cross marker. "When the 50-day crosses above the 200-day, traders see a bullish signal" |
| 5:00 | AI Prediction | Start with the three cards: tomorrow's forecast, average error, and "Beats the 'no change' guess?". Explain the grey (training) and coloured (test) parts. Read RMSE, MAPE, direction accuracy. Show the forecast with the shaded 95% range |
| 6:00 | AI Prediction | Show the model comparison table: "Every model is compared with the naive baseline. Daily prices are close to random, so even the best model wins only slightly." |
| 7:00 | Stock Comparison | Change symbols to `RELIANCE.NS, TCS.NS, INFY.NS`. Show the rebased chart, summary table and correlation heatmap |
| 7:30 | Sidebar | Type `INVALID$$` to show input validation, then go back to `AAPL` |

## Part 4: Likely viva questions

**Why Linear Regression and not LSTM?**
Linear Regression is fast, explainable (you can show its coefficients) and, on daily
data, performs about as well as complex models. The experiments show Random Forest was
not better. LSTM is listed as future scope.

**What is your train/test split and why not shuffle?**
80% oldest days for training, 20% newest for testing. Shuffling would put future days
in training, so the model would "see the future" and accuracy would look better than it is.

**Why predict returns instead of prices?**
Returns are on the same scale for every stock (₹50 or $3,000), and they keep working
when prices move outside the range seen in training.

**R² is 0.93. Isn't that very accurate?**
No. The naive "tomorrow = today" baseline also gets about 0.93, because tomorrow's price
is always close to today's. That is why I compare against the baseline instead of
relying on R².

**Your model barely beats the baseline. Is the project a failure?**
No. It is the correct, honest result. The Efficient Market Hypothesis (Fama, 1970) says
past prices carry little information about tomorrow's price. A project that claims high
accuracy on daily prices is usually leaking test data into training.

**What do RMSE, MAE and MAPE mean?**
RMSE: average error in price units, punishing large errors more. MAE: average absolute
error in price units. MAPE: average error as a percentage of price, so it can be compared
across stocks.

**What is direction accuracy?**
The percentage of days where the model correctly predicted whether the price would go up
or down. 50% is a coin toss.

**How is the 95% forecast range calculated?**
From the spread of the model's errors on the test period, widened by the square root of
the number of days ahead, because errors build up each day.

**How does trend classification work?**
A straight line is fitted to the last N days. If its slope is above 0.05% of the price per
day and price > 20-day average > 50-day average, it is an Uptrend (the reverse for a
Downtrend); otherwise it is Sideways.

**What is a Golden Cross?**
The 50-day moving average crossing above the 200-day average; a Death Cross is the opposite.

**How did you test the code?**
55 automated tests with pytest (48 functional, 7 performance). One important test changes future prices and checks that
earlier features do not change, which proves there is no data leakage.

**Why do you cache data?**
To avoid downloading the same data again on every click; the cache lasts one hour.

**Did you do performance testing?**
Yes. A benchmark script times every step on 1, 5 and 20 years of data, measures page load in a
real browser, and opens the app with several users at once. Profiling showed model training was
the slowest part and it re-ran on every click, so model results are now cached: a rerun after a
click went from 1.1 s to 0.45 s, and 5 users at once went from 17.4 s to 12.9 s with no failures.

**What are the limitations?**
Only price history is used (no news or company results), accuracy drops after a few days,
and it depends on the free Yahoo Finance service.
