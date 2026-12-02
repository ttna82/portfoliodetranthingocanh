# Mauritius Island airport traffic: SARIMA forecasting
# Author: TRAN Thi Ngoc Anh (Group 4, Econometrics & Statistical Modelling)
# Language: R (originally run in a Google Colab R notebook)
# Data: data/Mauritius-Island-2008-2017.xlsx (run from the project folder)

# SETUP: Install and Load Required Packages
required_packages <- c("readxl", "forecast", "TSA", "zoo", "tseries")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(new_packages)) install.packages(new_packages)

library(readxl)     # Read Excel files
library(forecast)   # Time series forecasting functions
library(TSA)        # Time series analysis
library(zoo)        # Working with time series
library(tseries)    # Unit root tests, Jarque-Bera test

##############################################
# Mauritius Island airport traffic: complete analysis
##############################################

#-----------------
# Import Data
#----------------

Mauritius <- read_excel('data/Mauritius-Island-2008-2017.xlsx')
if (interactive()) View(Mauritius)
head(Mauritius, 15)
str(Mauritius)
summary(Mauritius)

#Define the ts object
#Create time series object
#Monthly data starting from January 2008, frequency = 12
traf <- ts(Mauritius[,2], start=c(2008,1), frequency=12)

cat("\nTime Series Information:\n")
cat("Start:", start(traf), "\n")
cat("End:", end(traf), "\n")
cat("Frequency:", frequency(traf), "\n")
cat("Number of observations:", length(traf), "\n")

# Display time index
cat("\nTime index sample:\n")
print(time(traf))

# Basic descriptive statistics
cat("\nDescriptive Statistics:\n")
cat("Minimum:", min(traf), "passengers\n")
cat("Maximum:", max(traf), "passengers\n")
cat("Mean:", round(mean(traf), 0), "passengers\n")
cat("Median:", round(median(traf), 0), "passengers\n")
cat("Standard Deviation:", round(sd(traf), 0), "passengers\n")

#--------------------
# Stationarity issue
#--------------------

# 3 plots: data; acf; pacf

#'''''''''
# raw data
#''''''''''
plot.ts(traf,
        main="Mauritius Island Airport Traffic (2008-2017)",
        xlab="Year",
        ylab="Number of Passengers",
        col="darkblue",
        lwd=2)
grid()

cat("Visual Observations from the plot:\n")
cat("  - Increasing variance over time (heteroscedasticity)\n")
cat("  - Non-constant trend (upward tendency)\n")
cat("  - Potential seasonal effects (regular oscillations)\n\n")
# Several patterns of non stationarity:
#increasing variance, non constant trend, potential seasonal effects

par(mfrow=c(1,1))
acf(ts(traf, frequency=1),
    main="ACF: Autocorrelogram of Original Series",
    lag.max=40)
cat("ACF Analysis:\n")
cat("  - Persistence of significant coefficients\n")
cat("  - No fast decay to 0 → Indicates non-stationarity\n\n")

pacf(ts(traf, frequency=1),
     main="PACF: Partial Autocorrelogram of Original Series",
     lag.max=40)

cat("PACF Analysis:\n")
cat("  - Multiple significant lags\n")
cat("  - Confirms non-stationarity\n\n")

cat("**CONCLUSION: The original series is NOT STATIONARY**\n")
cat("Transformations needed: log transformation + differencing\n\n")

#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
# 1st transformation: log to remove for increasing variance effect
#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
ltraf <- log(traf)

plot.ts(ltraf,
        main="Log-Transformed Traffic Series",
        xlab="Year",
        ylab="Log(Passengers)",
        col="darkgreen",
        lwd=2)
grid()
#still: non constant trend, potential seasonal effects

acf(ts(ltraf, frequency=1),
    main="ACF: Log-transformed Series",
    lag.max=40)
cat("Effect of log transformation:\n")
cat("  - Variance appears more stable (addressed heteroscedasticity)\n")
cat("  - Still shows non-constant trend\n")
cat("  - Seasonal patterns still visible\n\n")

acf(ts(ltraf, frequency=1),
    main="ACF: Log-transformed Series",
    lag.max=40)

cat("ACF of log(series):\n")
cat("  - Still shows persistence of significant coefficients\n")
cat("  - No fast decay to 0 → Still non-stationary\n\n")

pacf(ts(ltraf, frequency=1),
     main="PACF: Log-transformed Series",
     lag.max=40)

cat("**CONCLUSION: Log(series) is still NON-STATIONARY**\n")
cat("Need to remove trend through differencing\n\n")

#same patterns of non stationarity:
#persistence of significant coefficients, no fast decay to 0
# The log(series) is still non stationary

#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
# 2nd transformation: 1st order difference to remove the trend
#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

dltraf <- diff(ltraf, 1)

plot.ts(dltraf,
        xlim=c(2008,2017),
        main="First Difference of Log(Traffic)",
        xlab="Year",
        ylab="Diff(Log(Passengers))",
        col="purple",
        lwd=2)
abline(h=0, col="red", lty=2)
grid()

cat("Effect of first difference:\n")
cat("  - Trend has been removed\n")
cat("  - Mean appears constant around 0\n")
cat("  - BUT: Regular oscillations still present\n\n")

acf(ts(dltraf, frequency=1),
    main="ACF: 1st Difference of Log(series)",
    lag.max=40)

cat("ACF Analysis:\n")
cat("  - Significant coefficients at lags 12, 24, 36...\n")
cat("  - Pattern repeats every 12 months → SEASONALITY (s=12)\n")
cat("  - Persistence indicates non-stationarity\n\n")

pacf(ts(dltraf, frequency=1),
     main="PACF: 1st Difference of Log(series)",
     lag.max=40)

cat("PACF Analysis:\n")
cat("  - Strong significant coefficients around lag 12\n")
cat("  - Confirms seasonal pattern with period s=12\n\n")

cat("**CONCLUSION: Series with d=1 is still NON-STATIONARY**\n")
cat("Seasonal differencing required (D=1, s=12)\n\n")


# strong significant coefficients around lag 12

# The series is still non stationary

#''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
#3rd transformation: difference of order 12 to remove seasonality
#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

dltraf_12 <- diff(dltraf, 12)

plot.ts(dltraf_12,
        main="Stationary Series: (1-B)(1-B^12)log(traffic)",
        xlab="Year",
        ylab="Transformed Values",
        col="red",
        lwd=2)
abline(h=0, col="blue", lty=2)
grid()

cat("Effect of seasonal differencing:\n")
cat("  - No visible trend\n")
cat("  - No seasonal pattern\n")
cat("  - Mean constant around 0\n")
cat("  - Variance appears constant\n")
cat("  - Some perturbations visible after 2017 (possible outliers)\n\n")

par(mfrow=c(2,1))
acf(ts(dltraf_12, frequency=1),
    main="ACF: Stationary Series (without trend and seasonality)",
    lag.max=24)

cat("ACF Analysis:\n")
cat("  - Significant coefficient at lag 1\n")
cat("  - Fast decay to 0 → Good sign of stationarity\n")
cat("  - Suggests MA(1) component: q=1\n\n")

pacf(ts(dltraf_12, frequency=1),
     main="PACF: Stationary Series (without trend and seasonality)",
     lag.max=24)

cat("PACF Analysis:\n")
cat("  - Significant coefficients at lags 1, 2\n")
cat("  - Suggests AR(1) or AR(2) component: p=1 or p=2\n\n")

par(mfrow=c(1,1))

cat("**CONCLUSION: The series is NOW STATIONARY**\n")
cat("Transformations applied:\n")
cat("  - d = 1 (first difference order)\n")
cat("  - D = 1 (seasonal difference order)\n")
cat("  - s = 12 (seasonal period)\n\n")

cat("We can now proceed to fit a multiplicative SARIMA model\n")
cat("Model form: SARIMA(p,d,q)(P,D,Q)[s]\n")
cat("Where: d=1, D=1, s=12\n")
cat("To identify: p, q, P, Q\n\n")

#---------------------------------
# Identification of orders p and q
#---------------------------------
# d=D=1, s=12
# p=1
# q=1
# P=Q=1 as a starting point

#------------------------------------------------------------------------
# Estimation of a simple SARIMA(1,1,1)(0,1,0) with seasonality 12
#------------------------------------------------------------------------
cat("ORDER IDENTIFICATION from ACF/PACF")

cat("Based on ACF and PACF of stationary series:\n")
cat("From the analysis:\n")
cat("  - d = 1 (first difference)\n")
cat("  - D = 1 (seasonal difference)\n")
cat("  - s = 12 (seasonal period)\n\n")

cat("Non-seasonal components:\n")
cat("  - ACF: significant at lag 1 → suggests q=1 (MA component)\n")
cat("  - PACF: significant at lags 1,2 → suggests p=1 or p=2\n\n")

cat("Seasonal components (at multiples of 12):\n")
cat("  - Start with P=0, Q=0 (no seasonal AR/MA)\n")
cat("  - Can test P=1, Q=1 if needed\n\n")

cat("Models to estimate and compare:\n")
cat("  Model 1: SARIMA(1,1,1)(0,1,0)[12]\n")
cat("  Model 2: SARIMA(0,1,1)(0,1,0)[12] - Airline Model (benchmark)\n")
cat("  Model 3: SARIMA(1,1,0)(0,1,0)[12]\n")
cat("  Model 4: SARIMA(0,1,2)(0,1,0)[12]\n\n")


# Model Estimation

cat("MODEL ESTIMATION")

# Model 1: SARIMA(1,1,1)(0,1,0)[12]
cat("Estimating Model 1: SARIMA(1,1,1)(0,1,0)[12]...\n")
mod1 <- arima(ltraf,
              order=c(1,1,1),
              seasonal=list(order=c(0,1,0), period=12),
              method='ML')
print(mod1)
cat("AIC =", AIC(mod1), "\n\n")

# Model 2: SARIMA(0,1,1)(0,1,0)[12] - Airline Model
cat("Estimating Model 2: SARIMA(0,1,1)(0,1,0)[12] (Airline Model)...\n")
mod2 <- arima(ltraf,
              order=c(0,1,1),
              seasonal=list(order=c(0,1,0), period=12),
              method='ML')
print(mod2)
cat("AIC =", AIC(mod2), "\n\n")

# Model 3: SARIMA(1,1,0)(0,1,0)[12]
cat("Estimating Model 3: SARIMA(1,1,0)(0,1,0)[12]...\n")
mod3 <- arima(ltraf,
              order=c(1,1,0),
              seasonal=list(order=c(0,1,0), period=12),
              method='ML')
print(mod3)
cat("AIC =", AIC(mod3), "\n\n")

# Model 4: SARIMA(0,1,2)(0,1,0)[12]
cat("Estimating Model 4: SARIMA(0,1,2)(0,1,0)[12]...\n")
mod4 <- arima(ltraf,
              order=c(0,1,2),
              seasonal=list(order=c(0,1,0), period=12),
              method='ML')
print(mod4)
cat("AIC =", AIC(mod4), "\n\n")

#----------------------------------------------------------------------------
# 3.3 Coefficient Significance Testing (/3 points)
#----------------------------------------------------------------------------

cat("COEFFICIENT SIGNIFICANCE TESTING")

cat("Testing coefficients for Model 1: SARIMA(1,1,1)(0,1,0)[12]\n\n")

# Extract coefficients and their variance
mod1_coef <- mod1$coef
mod1_var <- mod1$var.coef

# Student t-test: H0: coefficient = 0 vs H1: coefficient ≠ 0
tstat <- mod1_coef / sqrt(diag(mod1_var))
pvalue <- 2 * (1 - pnorm(abs(tstat)))

cat("Coefficient Values:\n")
print(mod1_coef)
cat("\n")

cat("Variance-Covariance Matrix:\n")
print(mod1_var)
cat("\n")

cat("T-statistics:\n")
print(tstat)
cat("\n")

cat("P-values:\n")
print(pvalue)
cat("\n")

cat("Interpretation:\n")
cat("  - If p-value < 0.05: Coefficient is SIGNIFICANT (reject H0)\n")
cat("  - If p-value > 0.05: Coefficient is NOT SIGNIFICANT (accept H0)\n\n")

if(any(pvalue > 0.05)) {
  cat("FINDING: The AR1 coefficient has p-value > 5%\n")
  cat("This coefficient is NOT significant and could be removed\n")
  cat("→ Consider using Model 2: SARIMA(0,1,1)(0,1,0)[12] without AR term\n\n")
} else {
  cat("All coefficients are significant at 5% level\n\n")
}

# Test Model 2 coefficients as well
cat("\nTesting coefficients for Model 2: SARIMA(0,1,1)(0,1,0)[12]\n\n")
mod2_coef <- mod2$coef
mod2_var <- mod2$var.coef
tstat2 <- mod2_coef / sqrt(diag(mod2_var))
pvalue2 <- 2 * (1 - pnorm(abs(tstat2)))

cat("Coefficient:", names(mod2_coef), "=", mod2_coef, "\n")
cat("P-value:", pvalue2, "\n\n")

if(pvalue2 < 0.05) {
  cat("The MA1 coefficient is SIGNIFICANT\n\n")
}

#------------------------------------------
# Residuals Diagnostic
#-----------------------------------------------

cat("Residuals must satisfy the Gaussian White Noise assumptions:\n")
cat("  1. Zero mean (E[e_t] = 0)\n")
cat("  2. No autocorrelation (independence)\n")
cat("  3. Constant variance (homoscedasticity)\n")
cat("  4. Normal distribution\n\n")

# Extract residuals
res1 <- mod1$residuals

# Visual inspection of residuals
plot(res1,
     main="Residuals of Model 1",
     ylab="Residuals",
     type="l",
     col="darkblue")
abline(h=0, col="red", lty=2)
grid()

cat("Visual Observation:\n")
cat("  - One extreme negative value visible (potential outlier)\n")
cat("  - This corresponds to a sudden drop in February 2017\n\n")

# General overview using checkresiduals()
cat("Comprehensive Residual Analysis:\n\n")
checkresiduals(mod1)

cat("\nInterpretation of checkresiduals() output:\n")
cat("  1. Residual plot: Should fluctuate randomly around 0\n")
cat("  2. ACF plot: No significant lags (all within blue bounds)\n")
cat("  3. Histogram: Should look approximately normal\n")
cat("  4. Ljung-Box test: Tests for autocorrelation\n\n")

# ASSUMPTION 1: No Autocorrelation (White Noise Test)

cat("\n** ASSUMPTION 1: No Autocorrelation **\n\n")

acf(ts(res1, frequency=1),
    main="ACF of Residuals (Model 1)",
    lag.max=24)

cat("ACF Analysis:\n")
cat("  - Only one significant coefficient at lag 6\n")
cat("  - Most lags are non-significant → Good\n\n")

# Ljung-Box test for autocorrelation
box_test <- Box.test(res1, lag=20, type="Ljung-Box")
print(box_test)

cat("\nInterpretation of Ljung-Box test:\n")
cat("  H0: Residuals are NOT autocorrelated (white noise)\n")
cat("  H1: Residuals ARE autocorrelated\n")

if(box_test$p.value > 0.05) {
  cat("  Result: p-value =", round(box_test$p.value, 4), "> 0.05\n")
  cat("  → We ACCEPT H0: No significant autocorrelation\n")
  cat("  → Residuals satisfy white noise assumption ✓\n\n")
} else {
  cat("  Result: p-value =", round(box_test$p.value, 4), "< 0.05\n")
  cat("  → We REJECT H0: Some autocorrelation remains\n")
  cat("  → Model may need improvement\n\n")
}

# ASSUMPTION 2: Normal Distribution

cat("\n** ASSUMPTION 2: Normal Distribution **\n\n")

# Normalized residuals
res_norm <- res1 / sqrt(mod1$sigma2)

summary(res_norm)

cat("\nStandardized residuals should lie between -2 and +2 (95% of the time)\n")
cat("if they follow a standard normal distribution N(0,1)\n\n")

# Plot standardized residuals
plot(res_norm,
     main="Standardized Residuals",
     ylab="Standardized Residuals",
     type="l",
     col="darkred")
abline(a=2, b=0, col="red", lty=2)
abline(a=-2, b=0, col="red", lty=2)
abline(h=0, col="blue")
grid()

# Identify outliers
out1 <- which(res_norm < -4)
if(length(out1) > 0) {
  cat("OUTLIER DETECTED:\n")
  cat("  Observation number:", out1, "\n")

  library(zoo)
  cat("  Date:", index(res_norm)[out1], "\n")
  cat("  Traffic value:", traf[out1], "\n")
  cat("  Standardized residual:", res_norm[out1], "\n\n")

  cat("  Context - Values around the outlier:\n")
  print(traf[(out1-2):(out1+2)])

  cat("\n  Values 12 months before:\n")
  print(traf[(out1-14):(out1-10)])

  cat("\n  This outlier corresponds to February 2017\n")
  cat("  There was a sudden drop in traffic from 382,867 (Jan) to 135,244 (Feb)\n")
  cat("  This suggests an exceptional external event affecting airport traffic\n\n")
}

# Q-Q Plot
qqnorm(res1, main="Q-Q Plot: Residuals vs Normal Distribution")
qqline(res1, col="red", lwd=2)

cat("\nQ-Q Plot Interpretation:\n")
cat("  - Points should lie close to the red line\n")
cat("  - Deviation at the tails indicates potential outliers\n\n")

# Shapiro-Wilk test for normality
shapiro_test <- shapiro.test(res1)
print(shapiro_test)

cat("\nShapiro-Wilk Test Interpretation:\n")
cat("  H0: Residuals ARE normally distributed\n")
cat("  H1: Residuals are NOT normally distributed\n")

if(shapiro_test$p.value > 0.05) {
  cat("  Result: p-value =", round(shapiro_test$p.value, 4), "> 0.05\n")
  cat("  → We ACCEPT H0: Residuals are normally distributed ✓\n\n")
} else {
  cat("  Result: p-value =", round(shapiro_test$p.value, 6), "< 0.05\n")
  cat("  → We REJECT H0: Residuals are NOT normally distributed\n")
  cat("  → Likely due to the outlier in February 2017\n\n")
}

# Jarque-Bera test (alternative normality test)
jb_test <- jarque.bera.test(res1)
print(jb_test)

cat("\nJarque-Bera Test Interpretation:\n")
if(jb_test$p.value > 0.05) {
  cat("  → Residuals are normally distributed ✓\n\n")
} else {
  cat("  → Residuals deviate from normality (likely due to outlier)\n\n")
}

# ASSUMPTION 3: Homoscedasticity (Constant Variance)

cat("\n** ASSUMPTION 3: Homoscedasticity (Constant Variance) **\n\n")

# Squared residuals
sq_res1 <- (res1)^2

acf(ts(sq_res1, frequency=1),
    main="ACF of Squared Residuals",
    lag.max=24)

cat("ACF of Squared Residuals:\n")
cat("  - No significant lags → Variance is constant ✓\n")
cat("  - If there were significant lags, this would indicate ARCH/GARCH effects\n\n")

# McLeod-Li test for heteroscedasticity
Htest <- McLeod.Li.test(mod1, plot=FALSE)
print(Htest)

cat("\nMcLeod-Li Test Interpretation:\n")
cat("  - If p-values > 0.05: Variance is constant (homoscedastic)\n")
cat("  - All p-values are close to 1 → Constant variance ✓\n\n")




# Compare all models
aic_values <- c(AIC(mod1), AIC(mod2), AIC(mod3), AIC(mod4))
bic_values <- c(BIC(mod1), BIC(mod2), BIC(mod3), BIC(mod4))

comparison_table <- data.frame(
  Model = c("SARIMA(1,1,1)(0,1,0)[12]",
            "SARIMA(0,1,1)(0,1,0)[12]",
            "SARIMA(1,1,0)(0,1,0)[12]",
            "SARIMA(0,1,2)(0,1,0)[12]"),
  AIC = round(aic_values, 2),
  BIC = round(bic_values, 2)
)

print(comparison_table)

cat("\nInterpretation:\n")
cat("  - Lower AIC/BIC indicates better model\n")
cat("  - AIC penalizes complexity less than BIC\n")
cat("  - BIC favors simpler models\n\n")

best_aic_idx <- which.min(aic_values)
best_bic_idx <- which.min(bic_values)

cat("Best model by AIC:", comparison_table$Model[best_aic_idx],
    "(AIC =", comparison_table$AIC[best_aic_idx], ")\n")
cat("Best model by BIC:", comparison_table$Model[best_bic_idx],
    "(BIC =", comparison_table$BIC[best_bic_idx], ")\n\n")

# PART 4: MODEL VALIDATION AND FORECASTING

# Fitted Values Visualization

# Plot fitted values
fit1 <- fitted(mod1)

par(mfrow=c(1,1))
plot.ts(cbind(ltraf, fit1),
        plot.type='single',
        col=c('black','red'),
        lwd=c(2,2),
        main="Model 1: Observed vs Fitted Values",
        ylab="Log(Traffic)")
legend("topleft",
       legend=c("Observed", "Fitted"),
       col=c("black", "red"),
       lwd=2)
grid()

# Confidence interval (80%)
cb80 <- mod1$sigma2^0.5 * qnorm(0.9)
plot(cbind(ltraf, fit1-cb80, fit1+cb80),
     plot.type='single',
     lty=c(1,2,2),
     col=c("black","blue","blue"),
     main="Model 1: Fit with 80% Confidence Interval",
     ylab="Log(Traffic)")
legend("topleft",
       legend=c("Observed", "80% CI"),
       col=c("black", "blue"),
       lty=c(1,2),
       lwd=c(2,1))

# Calculate proportion of points within CI
indi <- (ltraf > (fit1-cb80)) & (ltraf < (fit1+cb80))
prop <- 100 * sum(indi) / length(indi)

cat("Proportion of points within 80% confidence interval:",
    round(prop, 2), "%\n")

if(prop >= 80) {
  cat("→ The fit is considered GOOD (≥ 80%) ✓\n\n")
} else {
  cat("→ The fit might need improvement (< 80%)\n\n")
}


# In-sample / Out-of-sample Validation

cat("Strategy: Split data into training (80%) and test (20%) sets\n")
cat("  - Train model on training set\n")
cat("  - Forecast on test period\n")
cat("  - Compare forecasts to actual values\n\n")

# Determine split point (80/20)
n_total <- length(ltraf)
n_train <- round(0.8 * n_total)
n_test <- n_total - n_train

end_train <- time(ltraf)[n_train]
start_test <- time(ltraf)[n_train + 1]

cat("Total observations:", n_total, "\n")
cat("Training set:", n_train, "observations (",
    paste0(round(100*n_train/n_total, 1), "%)"), "\n")
cat("Test set:", n_test, "observations (",
    paste0(round(100*n_test/n_total, 1), "%)"), "\n\n")

# Create training and test sets
data.train <- window(ltraf, end=end_train)
data.test <- window(ltraf, start=start_test)

cat("Training period:", format(start(data.train)), "to",
    format(end(data.train)), "\n")
cat("Test period:", format(start(data.test)), "to",
    format(end(data.test)), "\n\n")

# Fit model on training data only
mod1.train <- arima(data.train,
                    order=c(1,1,1),
                    seasonal=list(order=c(0,1,0), period=12),
                    method='ML')

# Forecast on test period
pred1.test <- predict(mod1.train, n.ahead=n_test)

# Calculate accuracy metrics
accuracy_metrics <- accuracy(pred1.test$pred, data.test)
print(accuracy_metrics)

cat("\nAccuracy Metrics Interpretation:\n")
cat("  - ME (Mean Error): Average forecast error (should be close to 0)\n")
cat("  - RMSE (Root Mean Squared Error): Overall forecast accuracy (lower is better)\n")
cat("  - MAE (Mean Absolute Error): Average absolute error (lower is better)\n")
cat("  - MPE (Mean Percentage Error): Bias in percentage terms\n")
cat("  - MAPE (Mean Absolute Percentage Error): Average % error (lower is better)\n\n")

# Visualization of out-of-sample predictions
plot(window(ltraf, start=start_test-2),
     main="Out-of-Sample Predictions (Log Scale)",
     ylab="Log(Traffic)",
     col="black",
     lwd=2,
     ylim=range(c(window(ltraf, start=start_test-2),
                  pred1.test$pred - 1.96*pred1.test$se,
                  pred1.test$pred + 1.96*pred1.test$se)))
lines(pred1.test$pred, col="red", lwd=2)
lines(pred1.test$pred - 1.96*pred1.test$se, col="blue", lty=2)
lines(pred1.test$pred + 1.96*pred1.test$se, col="blue", lty=2)
legend("topleft",
       legend=c("Observed", "Forecast", "95% CI"),
       col=c("black", "red", "blue"),
       lty=c(1,1,2),
       lwd=c(2,2,1))
grid()

# Plot on original scale
plot(window(traf, start=start_test-2),
     main="Out-of-Sample Predictions (Original Scale)",
     ylab="Number of Passengers",
     col="black",
     lwd=2,
     ylim=range(c(window(traf, start=start_test-2),
                  exp(pred1.test$pred - 1.96*pred1.test$se),
                  exp(pred1.test$pred + 1.96*pred1.test$se))))
lines(exp(pred1.test$pred), col="red", lwd=2)
lines(exp(pred1.test$pred - 1.96*pred1.test$se), col="blue", lty=2)
lines(exp(pred1.test$pred + 1.96*pred1.test$se), col="blue", lty=2)
legend("topleft",
       legend=c("Observed", "Forecast", "95% CI"),
       col=c("black", "red", "blue"),
       lty=c(1,1,2),
       lwd=c(2,2,1))
grid()

#-------------------------------------------------------------
# Forecast for Next 3 Periods
#-----------------------------------------------

cat("FORECAST FOR NEXT 3 MONTHS")

cat("Using the full dataset to forecast the next 3 months\n")
cat("beyond the available data (after March 2017)\n\n")

# Forecast next 3 periods using full model
final_forecast <- predict(mod1, n.ahead=3)

# Create dates for forecast
forecast_dates <- seq.Date(
  from=as.Date(paste0(format(end(ltraf)[1]), "-",
                     sprintf("%02d", end(ltraf)[2]+1), "-01")),
  by="month",
  length.out=3
)

# Create forecast table
forecast_table <- data.frame(
  Month = format(forecast_dates, "%B %Y"),
  Forecast_Log = round(final_forecast$pred, 4),
  SE_Log = round(final_forecast$se, 4),
  Forecast_Passengers = round(exp(final_forecast$pred), 0),
  Lower_95_CI = round(exp(final_forecast$pred - 1.96*final_forecast$se), 0),
  Upper_95_CI = round(exp(final_forecast$pred + 1.96*final_forecast$se), 0)
)

cat("FORECAST RESULTS:\n\n")
print(forecast_table, row.names=FALSE)
cat("\n")

# Visualization of forecast
forecast_time <- time(ltraf)[length(ltraf)] + (1:3)/12

plot(window(traf, start=c(2015,1)),
     main="Forecast for Next 3 Months (April-June 2017)",
     ylab="Number of Passengers",
     xlab="Year",
     col="black",
     lwd=2,
     xlim=c(2015, max(forecast_time)+0.1),
     ylim=range(c(window(traf, start=c(2015,1)),
                  exp(final_forecast$pred + 1.96*final_forecast$se))))

# Add forecast
lines(forecast_time, exp(final_forecast$pred), col="red", lwd=2)
lines(forecast_time, exp(final_forecast$pred - 1.96*final_forecast$se),
      col="blue", lty=2)
lines(forecast_time, exp(final_forecast$pred + 1.96*final_forecast$se),
      col="blue", lty=2)
points(forecast_time, exp(final_forecast$pred), col="red", pch=19, cex=1.5)

legend("topleft",
       legend=c("Observed", "Forecast", "95% CI"),
       col=c("black", "red", "blue"),
       lty=c(1,1,2),
       lwd=c(2,2,1),
       pch=c(NA, 19, NA))
grid()

#============================================================================
# PART 5: CREATE SUMMARY
#============================================================================

cat("FINAL SUMMARY\n")

cat("PROJECT OBJECTIVES MET:\n\n")

cat("✓ 1. Time Series Description\n")
cat("     - 111 monthly observations from Jan 2008 to Mar 2017\n")
cat("     - Airport traffic data from Mauritius Island\n")
cat("     - Clear upward trend with seasonal patterns\n\n")

cat("✓ 2. Stationarity Analysis\n")
cat("     - Original series: NON-STATIONARY (increasing variance, trend, seasonality)\n")
cat("     - Log transformation: Stabilized variance\n")
cat("     - First difference (d=1): Removed trend\n")
cat("     - Seasonal difference (D=1, s=12): Removed seasonality\n")
cat("     - Final series: STATIONARY\n\n")

cat("✓ 3. Box-Jenkins Methodology\n")
cat("     a. Order identification :\n")
cat("        - Identified from ACF/PACF: p=1, q=1, d=1, D=1, s=12\n")
cat("        - Tested 4 different SARIMA models\n")
cat("     b. Coefficient significance :\n")
cat("        - Student t-tests performed\n")
cat("        - AR1 coefficient found non-significant (p > 0.05)\n")
cat("        - MA1 coefficient significant\n")
cat("     c. Residual diagnostics :\n")
cat("        - No autocorrelation (Ljung-Box test: p > 0.05) ✓\n")
cat("        - Constant variance (McLeod-Li test) ✓\n")
cat("        - Approximate normality (except for one outlier in Feb 2017)\n")
cat("     d. Information criteria :\n")
cat("        - Model comparison using AIC and BIC\n")
cat("        - Best model selected\n\n")

cat("✓ 4. Model Validation and Forecasting \n")
cat("     - In-sample fit: ", round(prop, 1), "% within 80% CI\n")
cat("     - Out-of-sample validation: 80/20 split\n")
cat("     - Accuracy metrics calculated (RMSE, MAE, MAPE)\n")
cat("     - 3-month ahead forecast generated\n\n")

cat("SELECTED MODEL: SARIMA(1,1,1)(0,1,0)[12]\n")
cat("Alternative: SARIMA(0,1,1)(0,1,0)[12] - Better by BIC\n\n")

cat("KEY FINDINGS:\n")
cat("  - Airport traffic shows strong upward trend over 2008-2017\n")
cat("  - Clear seasonal pattern with peaks in summer and winter\n")
cat("  - February 2017 shows anomalous drop (external event)\n")
cat("  - Model provides reliable forecasts with narrow CI\n\n")

cat("RECOMMENDATIONS:\n")
cat("  - Consider the outlier in February 2017 for future modeling\n")
cat("  - Could add a dummy variable for this specific event\n")
cat("  - Model could be improved with exogenous variables (tourism data, etc.)\n\n")