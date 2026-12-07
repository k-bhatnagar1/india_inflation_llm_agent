# Research brief: discover a better inflation forecasting model for India (hill climbing)

You are an autonomous research agent. Your job is to discover, by iterative hill climbing, a forecasting
program for India's headline CPI inflation (year-on-year, %) that beats standard econometric benchmarks.

## Data (the only data you may use)
`/home/claude/blind_data_2023/india_macro_to_2023-12.csv`, monthly, Jan 2011 .. Dec 2023. Columns:
- cpi_yoy: official headline CPI inflation, YoY % (All India, Combined). TARGET. Starts Jan 2014.
- cpi_yoy_imputed: 1 for Apr-May 2020 (official data imputed during COVID lockdown; these months are never scored as targets; the value shown is a linear bridge).
- food_yoy: official CPI food & beverages inflation, YoY %.
- cpi_index, food_index: price index levels (base 2012=100). cpi_mom, food_mom: month-on-month % change of those indices.
- brent_usd: Brent crude, USD/barrel, monthly average. usdinr: rupees per US dollar, monthly average.

## What you write
A Python file defining `forecast(data, h) -> float`: the forecast of `cpi_yoy` h months after the last row of `data`
(h in {1,3,6,12}). `data` is a pandas DataFrame (DatetimeIndex, monthly) containing ONLY rows up to and including
the forecast origin. Your program must work for any origin, including much later ones it has never seen; it will
eventually be run, unchanged, on later years (data you do not have). numpy, pandas, scipy, statsmodels, sklearn
(if installed) are available. It must not read files, use the network, or hard-code calendar years >= 2024.
Keep one evaluation under ~10 minutes (it makes ~200 forecast calls; refitting small models each call is fine).

## How you are scored (hill climbing)
    python /home/claude/blind_data_2023/evaluate.py --ws <YOUR_WORKSPACE> --prog <file.py> --note "<hypothesis: what you changed and why>"
Validation origins: Jan 2019 .. Dec 2023 (only targets <= Dec 2023). Score = geometric mean over h of
RMSE(yours)/RMSE(random walk). Lower is better. A candidate is KEPT into best.py only if it beats your current best.
Budget: 30 evaluations. Every evaluation, its note and its score are logged permanently (log.jsonl, history/).
Start file (random walk, score 1.0): /home/claude/blind_data_2023/start_rw.py

Reference validation scores of conventional benchmarks (same rule):
| model | h=1 | h=3 | h=6 | h=12 | score |
|---|---|---|---|---|---|
| random walk | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| AR(p), p by BIC, direct per horizon | 0.960 | 0.945 | 1.037 | 1.043 | 0.995 |
| ARIMA(1,0,1) | 0.919 | 0.912 | 0.821 | 0.690 | 0.830 |
| VAR(2) on cpi, food, brent, fx | 1.070 | 1.211 | 1.330 | 0.957 | 1.133 |
Your goal: beat ARIMA at every horizon, especially 12 months, in a way that will generalise.

## Rules of good science (important)
- Your final best.py will be tested ONCE on later, unseen years. Gains from fiddling small constants on 60 validation
  months usually vanish there. Prefer economically motivated, robust ideas; simpler wins ties.
- You may freely explore and analyse data up to Dec 2018 (the training era) with your own scripts. Do NOT run your
  own backtests on 2019-2023; that period is reserved for evaluate.py and its budget.
- Do not use any knowledge you may have of what happened to India's economy after Dec 2023. Reason only from the data
  and general economics.
- Only use /home/claude/blind_data and your own workspace. Do not open any other folder under /home/claude.
- Write a clear --note for every evaluation (hypothesis + expected effect). These notes are the research record.

## Domain knowledge (general, pre-2024)
- India's CPI basket (2012 base) is ~46% food & beverages; vegetables, pulses and fruit are volatile and strongly seasonal
  (vegetable prices typically rise in the summer/monsoon months and fall in winter arrivals). Monsoon quality matters.
- YoY inflation has a mechanical base effect: YoY at t+h depends on month-on-month changes from t+1..t+h AND on the
  month-on-month changes 12 months earlier that drop out of the window (known at the origin).
- Fuel: petrol/diesel retail prices are partly administered and taxed, so pass-through from crude and the rupee is
  partial and lagged. Fuel & light is ~7% of the basket.
- Monetary policy: the RBI adopted flexible inflation targeting in 2016, target 4% CPI with a 2-6% band; inflation
  expectations and policy pull inflation back toward the target over horizons of a year or more.
- Core (non-food, non-fuel) inflation is persistent and slow-moving; food shocks are large but often transient.

## When you finish (budget used, or you are confident you cannot improve)
Write <YOUR_WORKSPACE>/REPORT.md: what you tried in order, what worked and why (in your view), what failed,
a plain description of the final model, and per-horizon final validation scores. Then reply with a short summary.
