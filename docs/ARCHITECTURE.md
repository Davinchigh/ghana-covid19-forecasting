# Architecture

This note describes how the Ghana COVID-19 forecasting pipeline is organised, what each stage owns, and why the split is drawn where it is. The aim is that a reader can follow one 28-day forecast from the WHO daily file to the tables and figures without opening every source file at once.

## What the pipeline does

The project takes official WHO daily COVID-19 reports for Ghana, turns them into a weekly case series, checks whether that series is stationary, decomposes it with STL, and fits Holt-Winters and autoregressive models. Each model produces a 4-week (28-day) forecast with a 95% prediction interval. Accuracy is measured with rolling-origin cross-validation against a naive last-week baseline. The same models are then refit on the full weekly series to produce the published forecast.

The command that runs every stage in order is:

```
python -m src.run
```

Notebooks, if added later, should only import these modules and call the same functions. Analysis logic does not belong in a notebook cell.

## Stages

The work is split into stages. Each stage has one job, a clear input, and a clear output. Later stages never reload or reclean the raw file.

```
WHO daily CSV
    |
    v
1. Data loading     src/data.py
    |  daily Ghana rows
    v
2. Cleaning         src/cleaning.py
    |  weekly case series
    +------------------+
    |                  |
    v                  v
3. Diagnostics      4. Models
   src/diagnostics.py  src/models.py
    |  ADF/KPSS, STL    |  one forecast table per model
    |                  |
    |                  v
    |               5. Evaluation
    |                  src/evaluation.py
    |                  src/metrics.py
    |                  |  CV forecasts and error table
    |                  v
    |               6. Forecasting
    |                  src/forecasting.py
    |                  |  final 28-day forecasts
    +--------+---------+
             |
             v
          7. Reporting
             src/reporting.py
             src/plots.py
             |  results/*.csv and figures/*.png
             v
          src/run.py  (wires the stages; holds no analysis)
```

Reporting is listed with the stages because writing tables and figures is a separate concern from fitting models. Shared constants (horizon, first training window, file paths) live in `src/config.py` so the stages do not each invent their own numbers.

### 1. Data loading (`src/data.py`)

**Owns:** reading `data/who_ghana_daily.csv` (or another WHO-format CSV), keeping Ghana rows, parsing dates, sorting, and dropping duplicate dates.

**Does not own:** weekly aggregation, transforms, or modelling.

**Why separate:** the WHO file is a daily extract with several countries and a byte-order mark. Loading should fail or succeed on file shape alone. Cleaning decisions (blank days, incomplete weeks) are easier to review when they are not mixed with CSV parsing.

`data/download_who.py` is the optional refresh step. It downloads the global WHO file and writes the Ghana subset. The rest of the pipeline reads the saved CSV and does not need the network.

### 2. Cleaning (`src/cleaning.py`)

**Owns:** turning the daily Ghana table into one weekly series of new cases, with weeks ending Sunday.

**Does not own:** fitting models or scoring forecasts.

**Why weekly totals:** after the early pandemic, WHO often left most days blank and published a weekly lump. Daily values therefore mix true zeros with "no report". Summing to weeks removes that artefact. Blank days count as zero so the cumulative total is unchanged. A trailing incomplete week is dropped so the last point is a full Sunday-ending week.

The cleaned object is a pandas Series named `weekly_cases`, indexed by `week_ending`. Every later stage consumes that series.

### 3. Diagnostics (`src/diagnostics.py`)

**Owns:** ADF and KPSS tests on log(1 + weekly cases) and on its first difference, and the robust STL decomposition with period 52 weeks.

**Does not own:** model selection. The tests and STL plot inform the write-up; they do not switch models on or off.

**Why log(1 + cases):** weekly counts are right-skewed and include zeros. The log transform stabilises the variance and is the scale on which every model is fit. STL uses the same transform so the trend, seasonal, and residual panels match the modelling scale.

ADF and KPSS are reported together because they have opposite null hypotheses. On this series they disagree on the log level and agree that the first difference is stationary.

### 4. Models (`src/models.py`)

**Owns:** every forecaster. Each function takes the weekly training series and a horizon in weeks, and returns a table with columns `mean`, `lo`, and `hi` (the 95% prediction interval) in case counts.

**Does not own:** cross-validation folds, metric tables, or choosing which Holt-Winters variant to publish.

Models included:

- Naive last-week baseline
- Holt-Winters with level only (simple exponential smoothing)
- Holt-Winters with additive damped trend
- Holt-Winters with additive damped trend and annual seasonality
- AutoReg with lag order chosen by AIC (1 to 8)

**Shared statistical choices:**

- Fit on log(1 + cases), then back-transform with expm1 and floor at zero. Case counts cannot be negative.
- Holt-Winters intervals come from 500 simulated paths with a fixed random seed, so a rerun matches the saved tables. The point forecast is the model's own forecast, not the mean of the simulations. The interval is widened if needed so it still contains that point forecast.
- AutoReg intervals are the model's own 95% prediction intervals on the log scale, then back-transformed.
- The naive interval uses the standard deviation of in-sample one-step changes on the log scale, widened with the square root of the horizon, as a random-walk band.

The public registry `MODELS` maps the display names used in the result tables to these functions. Evaluation and forecasting both call that registry so a model is defined once.

### 5. Evaluation (`src/evaluation.py` and `src/metrics.py`)

**Owns:** rolling-origin splits, the cross-validation loop, MAE / RMSE / MAPE, 95% interval coverage, and the wave versus post-wave split of the error table.

**Does not own:** the final published forecast. Cross-validation scores models on past origins. The published forecast is a separate refit on all weeks.

**Why rolling origin:** a single hold-out window would depend too much on where the cut falls. Expanding-window evaluation starts after 104 weeks (two years, enough to see annual seasonality) and forecasts the next 4 weeks at each origin. Only complete 4-week windows are kept. Training data always ends before the test window, so later weeks never leak into the fit.

**Metric choices:**

- MAE and RMSE are in cases per week.
- MAPE skips weeks whose actual count is zero, because the percentage error is undefined there. If every actual is zero, MAPE is reported as missing.
- Coverage is the share of test weeks whose actual count lies inside the 95% interval.
- The wave split uses folds whose first test week is on or before 31 December 2022. Case counts after 2022 are near zero, so a single overall error is dominated by the large 2020-2022 waves.

`src/metrics.py` holds the three error formulas so they can be tested without running a model.

### 6. Forecasting (`src/forecasting.py`)

**Owns:** choosing the Holt-Winters variant with the lowest cross-validation RMSE on the full evaluation scope, then refitting that variant and AutoReg on the entire weekly series for the next 4 weeks.

**Does not own:** scoring those final forecasts. There is no future actual yet. The published comparison of models is the cross-validation table.

**Why refit on all weeks:** the operational forecast should use every week that has been observed. Cross-validation already estimated how those models behaved on earlier origins.

### 7. Reporting (`src/reporting.py` and `src/plots.py`)

**Owns:** writing `results/*.csv`, drawing `figures/*.png`, and printing the short console summary.

**Does not own:** any statistical calculation. If a number appears in a table or figure, an earlier stage computed it.

Figures:

- `01_series_stl.png`: weekly cases and the STL panels
- `02_forecast.png`: last 52 weeks, the 28-day forecasts with intervals, and the rolling-origin backtest
- `03_cv_errors.png`: MAE and RMSE by model

### Orchestration (`src/run.py`)

`run.py` parses `--download`, calls the stages in order, and stops. It does not load CSV columns, choose lags, or compute errors. That keeps the entry point readable and makes each stage usable from a test or a notebook.

## Data structures

| Object | Type | Produced by | Consumed by |
|---|---|---|---|
| Daily Ghana table | DataFrame with WHO columns | loading | cleaning |
| Weekly cases | Series, index `week_ending`, name `weekly_cases` | cleaning | diagnostics, models, evaluation, forecasting, plots |
| Stationarity table | DataFrame: series, ADF and KPSS stats and p-values | diagnostics | reporting |
| STL result | statsmodels STL fit on log(1 + cases) | diagnostics | plots |
| One forecast | DataFrame indexed by future week, columns `mean`, `lo`, `hi` | models | evaluation, forecasting, plots |
| CV forecasts | long DataFrame: model, fold, week_ending, actual, mean, lo, hi | evaluation | reporting, plots |
| Metrics table | DataFrame: model, scope, fold and point counts, MAE, RMSE, MAPE, coverage | evaluation | forecasting, reporting, plots |
| Final forecasts | dict of model name to forecast table | forecasting | reporting, plots |

These shapes are the contract between stages. A stage may add a column only if every consumer is updated with it.

## What must stay fixed

The refactor that introduced this layout is not allowed to change forecasts. The following choices are part of the numerical result and should be treated as frozen unless the analysis itself is being revised:

- Weekly frequency `W-SUN`, incomplete last week dropped
- log(1 + cases) fit, expm1 back-transform, floor at zero
- Horizon 4 weeks, first training window 104 weeks, expanding step of 4 weeks
- Holt-Winters simulation: 500 paths, additive errors, `random_state=0`
- AutoReg: AIC lag search from 1 to 8, intercept included
- Result CSV rounding (`stationarity` 4 d.p., CV and metrics 3 d.p., final forecast 1 d.p.)

## How to check a change

```
python -m pytest
python -m src.run
```

After a code-only cleanup, `results/metrics.csv` and `results/final_forecast_28d.csv` should match the committed tables on the same Python and library versions. Tiny drift can appear across platforms in the damped Holt-Winters simulations; compare against a rerun of the previous code on the same machine when that happens.
