# ✈️ Mauritius Airport Traffic Forecast

*Group project · Time series*

**Business problem.** Forecast monthly passenger traffic at Mauritius airport, a key input for aviation and tourism planning.

**Approach.** 111 monthly observations (Jan 2008 – Mar 2017). Log transform for growing variance, ACF/PACF analysis, seasonal differencing and SARIMA modelling in R.

**Tools.** R, SARIMA, ACF / PACF, Log transform

**Key findings**

- Clear upward trend with peaks every December/January
- Selected model: SARIMA(1,0,0)(0,1,1)[12]

**Original project:** [Time Series Group Work.pdf](<./Time Series Group Work.pdf>)

**▶ Try the model:** [live demo](https://ttna82.github.io/portfoliodetranthingocanh/projects/08-mauritius-airport-forecast/demo/), running in your browser. The exported model and the page are in [`demo/`](demo/).

## Code

> **✅ Dataset included** in this project's `data/` folder:
>
> - `data/Mauritius-Island-2008-2017.xlsx`


[`code/mauritius_sarima.R`](code/mauritius_sarima.R): Box-Jenkins workflow in R. Log transform, first and seasonal differencing, ACF/PACF identification, four candidate SARIMA models compared by AIC/BIC, t-tests on coefficients, residual checks (Ljung-Box, Shapiro-Wilk, Jarque-Bera, McLeod-Li), 80/20 out-of-sample validation (RMSE, MAE, MAPE) and a 3-month forecast.

The script is the exploration stage: its candidates all use (0,1,0) for the seasonal part. The model retained in the final report is SARIMA(1,0,0)(0,1,1)[12].

**How to run**

```r
# run from the project folder, with the data file in data/
source("code/mauritius_sarima.R")   # installs readxl, forecast, TSA, zoo, tseries if missing
```

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/#ts)
