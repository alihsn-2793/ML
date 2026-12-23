# Karachi PM2.5 Forecasting

One-day-ahead PM2.5 forecasting for Karachi from a sparse, interrupted daily record.

Machine Learning Complex Engineering Problem (CEP), Project 5, PNEC-NUST, Fall 2026.

## Overview

Karachi's PM2.5 record has many missing days, including one outage of 63 days. This project forecasts tomorrow's PM2.5 using only information available today, even when recent readings are missing.

It has two main parts:

- **GASI** (Gap-Adaptive Seasonal Imputation) fills missing inputs without using future data.
- **GARA-Net V2** is a hybrid model that combines Random Forest and Ridge regression, then adds a small residual correction. Despite its name, it is not a neural network.

## Key Results

All models were tested on the same 230 genuine targets. Errors are in recorded units (see [Limitations](#limitations)).

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| Persistence | 20.990 | 23.800 | 15.706 | 0.613 |
| LSTM | 21.056 | 20.926 | 15.090 | 0.701 |
| Ridge | 18.582 | 20.372 | 14.971 | 0.717 |
| Random Forest | 18.576 | 19.328 | 14.157 | 0.745 |
| **GARA-Net V2** | **17.758** | **19.295** | **14.151** | **0.746** |

- Test RMSE is 18.93% lower than persistence.
- Test RMSE is only 0.17% lower than Random Forest, which is **not statistically significant** (Holm-adjusted p = 0.892).
- GARA-Net V2 had the lowest RMSE in 10 of 16 stress scenarios (outages, noise and missing weather).
- Random Forest remains a competitive, simpler and cheaper alternative.

## Dataset

| Item | Value |
|---|---|
| Period | 22 June 2019 to 4 March 2025 |
| Recorded days | 1,838 of 2,083 |
| Missing days | 245 (11.76%), in 27 outages |
| Longest outage | 63 days |
| Raw variables | PM2.5 and 8 meteorological variables |

The weather variables are temperature, relative humidity, wind speed, wind direction, precipitation, surface pressure, dew point and specific humidity.

The data provider, station and licence are not documented, so the data should not be redistributed until these are confirmed.

### Chronological split

| Partition | Forecast origins | Samples |
|---|---|---:|
| Train | 22 Jul 2019 to 8 Jun 2023 | 1,271 |
| Validation | 10 Jun 2023 to 20 Apr 2024 | 304 |
| Test | 22 Apr 2024 to 3 Mar 2025 | 230 |

## Method

1. **Reindex** the data to a continuous daily calendar.
2. **Fill missing inputs** using past data only. Reconstructed values are never used as targets.
3. **Build 107 features** from pollution history, weather, calendar terms and data-reliability indicators.
4. **Split by time**, with no random shuffling.
5. **Train and compare** the models on identical targets.

### GASI

GASI blends the last genuine reading with the median of past values from the same calendar month:

```text
w = exp(-(g - 1) / 7)
estimate = w * last_reading + (1 - w) * seasonal_median
```

Here `g` is the number of consecutive missing days so far. Short gaps stay close to the last reading, while long gaps move towards the seasonal median.

### GARA-Net V2

1. The Random Forest and Ridge experts each make a forecast.
2. Two error models predict how wrong each expert is likely to be.
3. A softmax gate gives more weight to the expert with the lower predicted error.
4. The blend is anchored to Random Forest, and a bounded gradient-boosted correction is added:

```text
forecast = 0.25 * RF + 0.75 * gated_blend + 0.25 * clipped_correction
```

| Component | Selected settings |
|---|---|
| Random Forest | 43 features, 400 trees, max depth 5, min leaf 5, max features 0.5 |
| Ridge | 93 features, λ = 100 |
| Gate | Temperature T = 2 |
| Correction | Clipped at ±52.64 |

## High-Pollution Warnings

A high-pollution day is a target of 170 or above (the training 90th percentile, not a regulatory limit). A missed event is assumed to cost five times a false alarm.

| Model | Threshold | Recall | Precision | Cost |
|---|---:|---:|---:|---:|
| Random Forest | 149.0 | 0.85 | 0.548 | 29 |
| GARA-Net V2 | 157.0 | 0.80 | 0.615 | 30 |

The test set has only 20 such events, so these two results are not distinguishable.

## Ablation Findings

- Residual correction and artificial-gap training both improved the model.
- Adaptive gating was not supported: equal weights gave a slightly lower test RMSE (19.250 against 19.295).
- Restricting GASI's seasonal statistics to training data changed test RMSE by only 0.26%.

## Environment

The experiments ran on a Windows 11 desktop with a six-core AMD CPU, 15.9 GiB RAM and no GPU.

| Package | Version |
|---|---|
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| pandas | 3.0.2 |
| scikit-learn | 1.10.0 |
| TensorFlow | 2.22.0 |
| SciPy | 1.16.3 |
| joblib | 1.6.0 |

Reported repeated runs used seeds 42, 123, 2026, 3407 and 777.

## Limitations

- The PM2.5 unit is unconfirmed. Values may be an air-quality index rather than µg/m³.
- The study covers one city, one data series and a one-day horizon.
- Sudden spikes are under-predicted. All five extreme test events (190 or above) were missed.
- No model is reliable after a 63-day outage.
- The test period was inspected during development, so its p-values are exploratory.
- Weather imputation still uses statistics that update over time, so the full pipeline is not strictly training-only.

This is a research project, not a certified public-health warning system.

## Future Work

- Confirm the data source, unit and licence.
- Fit weather imputation on training data only.
- Evaluate on a new, uninspected period.
- Add prediction intervals.
- Test a simpler version without the adaptive gate.

## Authors
- Ali Hassan
- # Karachi PM2.5 Forecasting

One-day-ahead PM2.5 forecasting for Karachi from a sparse, interrupted daily record.

Machine Learning Complex Engineering Problem (CEP), Project 5, PNEC-NUST, Fall 2026.

## Overview

Karachi's PM2.5 record has many missing days, including one outage of 63 days. This project forecasts tomorrow's PM2.5 using only information available today, even when recent readings are missing.

It has two main parts:

- **GASI** (Gap-Adaptive Seasonal Imputation) fills missing inputs without using future data.
- **GARA-Net V2** is a hybrid model that combines Random Forest and Ridge regression, then adds a small residual correction. Despite its name, it is not a neural network.

## Key Results

All models were tested on the same 230 genuine targets. Errors are in recorded units (see [Limitations](#limitations)).

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| Persistence | 20.990 | 23.800 | 15.706 | 0.613 |
| LSTM | 21.056 | 20.926 | 15.090 | 0.701 |
| Ridge | 18.582 | 20.372 | 14.971 | 0.717 |
| Random Forest | 18.576 | 19.328 | 14.157 | 0.745 |
| **GARA-Net V2** | **17.758** | **19.295** | **14.151** | **0.746** |

- Test RMSE is 18.93% lower than persistence.
- Test RMSE is only 0.17% lower than Random Forest, which is **not statistically significant** (Holm-adjusted p = 0.892).
- GARA-Net V2 had the lowest RMSE in 10 of 16 stress scenarios (outages, noise and missing weather).
- Random Forest remains a competitive, simpler and cheaper alternative.

## Dataset

| Item | Value |
|---|---|
| Period | 22 June 2019 to 4 March 2025 |
| Recorded days | 1,838 of 2,083 |
| Missing days | 245 (11.76%), in 27 outages |
| Longest outage | 63 days |
| Raw variables | PM2.5 and 8 meteorological variables |

The weather variables are temperature, relative humidity, wind speed, wind direction, precipitation, surface pressure, dew point and specific humidity.

The data provider, station and licence are not documented, so the data should not be redistributed until these are confirmed.

### Chronological split

| Partition | Forecast origins | Samples |
|---|---|---:|
| Train | 22 Jul 2019 to 8 Jun 2023 | 1,271 |
| Validation | 10 Jun 2023 to 20 Apr 2024 | 304 |
| Test | 22 Apr 2024 to 3 Mar 2025 | 230 |

## Method

1. **Reindex** the data to a continuous daily calendar.
2. **Fill missing inputs** using past data only. Reconstructed values are never used as targets.
3. **Build 107 features** from pollution history, weather, calendar terms and data-reliability indicators.
4. **Split by time**, with no random shuffling.
5. **Train and compare** the models on identical targets.

### GASI

GASI blends the last genuine reading with the median of past values from the same calendar month:

```text
w = exp(-(g - 1) / 7)
estimate = w * last_reading + (1 - w) * seasonal_median
```

Here `g` is the number of consecutive missing days so far. Short gaps stay close to the last reading, while long gaps move towards the seasonal median.

### GARA-Net V2

1. The Random Forest and Ridge experts each make a forecast.
2. Two error models predict how wrong each expert is likely to be.
3. A softmax gate gives more weight to the expert with the lower predicted error.
4. The blend is anchored to Random Forest, and a bounded gradient-boosted correction is added:

```text
forecast = 0.25 * RF + 0.75 * gated_blend + 0.25 * clipped_correction
```

| Component | Selected settings |
|---|---|
| Random Forest | 43 features, 400 trees, max depth 5, min leaf 5, max features 0.5 |
| Ridge | 93 features, λ = 100 |
| Gate | Temperature T = 2 |
| Correction | Clipped at ±52.64 |

## High-Pollution Warnings

A high-pollution day is a target of 170 or above (the training 90th percentile, not a regulatory limit). A missed event is assumed to cost five times a false alarm.

| Model | Threshold | Recall | Precision | Cost |
|---|---:|---:|---:|---:|
| Random Forest | 149.0 | 0.85 | 0.548 | 29 |
| GARA-Net V2 | 157.0 | 0.80 | 0.615 | 30 |

The test set has only 20 such events, so these two results are not distinguishable.

## Ablation Findings

- Residual correction and artificial-gap training both improved the model.
- Adaptive gating was not supported: equal weights gave a slightly lower test RMSE (19.250 against 19.295).
- Restricting GASI's seasonal statistics to training data changed test RMSE by only 0.26%.

## Environment

The experiments ran on a Windows 11 desktop with a six-core AMD CPU, 15.9 GiB RAM and no GPU.

| Package | Version |
|---|---|
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| pandas | 3.0.2 |
| scikit-learn | 1.10.0 |
| TensorFlow | 2.22.0 |
| SciPy | 1.16.3 |
| joblib | 1.6.0 |

Reported repeated runs used seeds 42, 123, 2026, 3407 and 777.

## Limitations

- The PM2.5 unit is unconfirmed. Values may be an air-quality index rather than µg/m³.
- The study covers one city, one data series and a one-day horizon.
- Sudden spikes are under-predicted. All five extreme test events (190 or above) were missed.
- No model is reliable after a 63-day outage.
- The test period was inspected during development, so its p-values are exploratory.
- Weather imputation still uses statistics that update over time, so the full pipeline is not strictly training-only.

This is a research project, not a certified public-health warning system.

## Future Work

- Confirm the data source, unit and licence.
- Fit weather imputation on training data only.
- Evaluate on a new, uninspected period.
- Add prediction intervals.
- Test a simpler version without the adaptive gate.

## Authors

- Ali Hassan
- Muhammad Ramin Shamim
- Shahzaib Patel
- Hassanullah Zafar
- Umer Ahmed
  

Department of Electronics and Power Engineering, Pakistan Navy Engineering College (PNEC), National University of Sciences and Technology (NUST), Karachi.

## Report

Full details and references are in the project report: *Reliability-Aware Hybrid Machine Learning for One-Day-Ahead PM2.5 Forecasting in Karachi under Sparse Monitoring Conditions*

Department of Electronics and Power Engineering, Pakistan Navy Engineering College (PNEC), National University of Sciences and Technology (NUST), Karachi.

## Report

Full details and references are in the project report: *Reliability-Aware Hybrid Machine Learning for One-Day-Ahead PM2.5 Forecasting in Karachi under Sparse Monitoring Conditions*.
