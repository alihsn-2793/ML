
# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 05: Persistence Baseline - One-Day Horizon
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from time import perf_counter
from scipy.stats import pearsonr

# ------------------------------------------------------------
# 1. Define project paths
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

OUTPUT = ROOT / "Karachi_CEP_Results"

DATA_PATH = (
    OUTPUT / "processed_data"
    / "Karachi_Forecasting_H1.csv"
)

FIGURES = OUTPUT / "figures" / "Persistence"
TABLES = OUTPUT / "tables" / "Persistence"
PREDICTIONS = OUTPUT / "predictions"

for folder in [FIGURES, TABLES, PREDICTIONS]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Persistence"
HORIZON = 1

SPLITS = ["train", "validation", "test"]

# ------------------------------------------------------------
# 2. Load forecasting dataset
# ------------------------------------------------------------

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 05 - PERSISTENCE BASELINE")
print("FORECAST HORIZON: 1 DAY")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

print("\nForecasting dataset shape:", df.shape)

required_columns = [
    "date",
    "target_date",
    "split",
    "target",
    "pm25_current",
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )

# ------------------------------------------------------------
# 3. Verify data integrity
# ------------------------------------------------------------

assert df["date"].is_monotonic_increasing

assert not df["date"].duplicated().any()

assert not df["target_date"].duplicated().any()

assert df["target"].notna().all()

assert df["pm25_current"].notna().all()

assert np.isfinite(df["target"]).all()

assert np.isfinite(df["pm25_current"]).all()

assert (
    df["target_date"] - df["date"]
    == pd.Timedelta(days=1)
).all()

assert set(df["split"].unique()) == set(SPLITS)

print("\n--- DATASET DISTRIBUTION ---")

for split in SPLITS:

    subset = df.loc[df["split"] == split]

    print(
        f"{split.capitalize()}: "
        f"{len(subset)} samples"
    )

    print(
        "  Target dates:",
        subset["target_date"].min().date(),
        "to",
        subset["target_date"].max().date()
    )

# ------------------------------------------------------------
# 4. Persistence forecasting function
# ------------------------------------------------------------

def persistence_forecast(current_pm25):

    return np.asarray(
        current_pm25,
        dtype=float
    ).copy()


# Persistence does not require model fitting.
# Tomorrow's prediction equals today's PM2.5.

start_time = perf_counter()

predicted = persistence_forecast(
    df["pm25_current"]
)

prediction_time = perf_counter() - start_time

# ------------------------------------------------------------
# 5. Create prediction dataframe
# ------------------------------------------------------------

results = df[[
    "date",
    "target_date",
    "split",
    "target",
    "pm25_current",
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30"
]].copy()

results = results.rename(
    columns={"target": "Actual"}
)

results["Predicted"] = predicted

results["Model"] = MODEL_NAME

results["Horizon_Days"] = HORIZON

# Residual convention:
# Positive residual = overprediction
# Negative residual = underprediction

results["Residual"] = (
    results["Predicted"] - results["Actual"]
)

results["Absolute_Error"] = (
    results["Residual"].abs()
)

results["Squared_Error"] = (
    results["Residual"] ** 2
)

results["Percentage_Error"] = (
    results["Absolute_Error"]
    / results["Actual"].abs().replace(0, np.nan)
    * 100
)

results["Origin_Status"] = np.where(
    results["pm25_missing_current"] == 0,
    "Observed",
    "Imputed"
)

# ------------------------------------------------------------
# 6. Standardized evaluation metrics
# ------------------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    n = len(actual)

    if n == 0:

        return {
            "Samples": 0,
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "MAPE": np.nan,
            "sMAPE": np.nan,
            "MBE": np.nan,
            "Pearson_r": np.nan,
            "Max_Absolute_Error": np.nan
        }

    errors = predicted - actual

    mae = np.mean(np.abs(errors))

    mse = np.mean(errors ** 2)

    rmse = np.sqrt(mse)

    mbe = np.mean(errors)

    ss_res = np.sum(errors ** 2)

    ss_tot = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 and n > 1
        else np.nan
    )

    # Exclude zero actual values from MAPE.

    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                errors[nonzero]
                / actual[nonzero]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape_values = np.divide(
        2 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0
    )

    smape = np.mean(smape_values) * 100

    if (
        n > 1
        and np.std(actual) > 0
        and np.std(predicted) > 0
    ):

        correlation = pearsonr(
            actual,
            predicted
        )[0]

    else:

        correlation = np.nan

    return {
        "Samples": n,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "sMAPE": smape,
        "MBE": mbe,
        "Pearson_r": correlation,
        "Max_Absolute_Error": np.max(
            np.abs(errors)
        )
    }

# ------------------------------------------------------------
# 7. Evaluate chronological partitions
# ------------------------------------------------------------

performance_records = []

for split in SPLITS:

    subset = results.loc[
        results["split"] == split
    ]

    metrics = calculate_metrics(
        subset["Actual"],
        subset["Predicted"]
    )

    performance_records.append({
        "Model": MODEL_NAME,
        "Horizon_Days": HORIZON,
        "Split": split,
        **metrics,
        "Forecast_Skill": (
            0.0 if metrics["RMSE"] > 0
            else np.nan
        )
    })

performance = pd.DataFrame(
    performance_records
)

performance.to_csv(
    TABLES / "01_persistence_performance.csv",
    index=False
)

print("\n--- PERSISTENCE BASELINE PERFORMANCE ---")

display_columns = [
    "Split",
    "Samples",
    "MAE",
    "RMSE",
    "R2",
    "MAPE",
    "sMAPE",
    "MBE",
    "Pearson_r"
]

print(
    performance[display_columns]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 8. Save individual predictions
# ------------------------------------------------------------

results.to_csv(
    PREDICTIONS / "Persistence_H1_All_Predictions.csv",
    index=False
)

for split in SPLITS:

    subset = results.loc[
        results["split"] == split
    ]

    subset.to_csv(
        PREDICTIONS
        / f"Persistence_H1_{split}_Predictions.csv",
        index=False
    )

# ------------------------------------------------------------
# 9. Missing-data robustness analysis
# ------------------------------------------------------------

robustness_records = []

for split in SPLITS:

    for status in ["Observed", "Imputed"]:

        subset = results.loc[
            (results["split"] == split)
            & (results["Origin_Status"] == status)
        ]

        metrics = calculate_metrics(
            subset["Actual"],
            subset["Predicted"]
        )

        robustness_records.append({
            "Split": split,
            "Origin_Status": status,
            **metrics
        })

robustness = pd.DataFrame(
    robustness_records
)

robustness.to_csv(
    TABLES / "02_missing_data_robustness.csv",
    index=False
)

print("\n--- MISSING-DATA ROBUSTNESS ---")

print(
    robustness[[
        "Split",
        "Origin_Status",
        "Samples",
        "MAE",
        "RMSE",
        "R2"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 10. Historical reliability analysis
# ------------------------------------------------------------

results["Reliability_Group"] = pd.cut(
    results["observed_fraction_7"],
    bins=[-0.001, 0.5, 0.999999, 1.000001],
    labels=[
        "Low",
        "Moderate",
        "Fully Observed"
    ],
    include_lowest=True
)

reliability_records = []

for split in SPLITS:

    for group in [
        "Low",
        "Moderate",
        "Fully Observed"
    ]:

        subset = results.loc[
            (results["split"] == split)
            & (
                results["Reliability_Group"]
                == group
            )
        ]

        metrics = calculate_metrics(
            subset["Actual"],
            subset["Predicted"]
        )

        reliability_records.append({
            "Split": split,
            "Reliability_Group": group,
            **metrics
        })

reliability = pd.DataFrame(
    reliability_records
)

reliability.to_csv(
    TABLES / "03_reliability_performance.csv",
    index=False
)

print("\n--- HISTORICAL RELIABILITY ANALYSIS ---")

print(
    reliability[[
        "Split",
        "Reliability_Group",
        "Samples",
        "MAE",
        "RMSE"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 11. Seasonal performance analysis
# ------------------------------------------------------------

season_map = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn"
}

results["Season"] = (
    results["target_date"].dt.month.map(season_map)
)

seasonal_records = []

for split in SPLITS:

    for season in [
        "Winter",
        "Spring",
        "Summer",
        "Autumn"
    ]:

        subset = results.loc[
            (results["split"] == split)
            & (results["Season"] == season)
        ]

        metrics = calculate_metrics(
            subset["Actual"],
            subset["Predicted"]
        )

        seasonal_records.append({
            "Split": split,
            "Season": season,
            **metrics
        })

seasonal_performance = pd.DataFrame(
    seasonal_records
)

seasonal_performance.to_csv(
    TABLES / "04_seasonal_performance.csv",
    index=False
)

print("\n--- SEASONAL PERFORMANCE ---")

print(
    seasonal_performance[[
        "Split",
        "Season",
        "Samples",
        "MAE",
        "RMSE"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 12. Monthly performance analysis
# ------------------------------------------------------------

results["Month"] = (
    results["target_date"].dt.month
)

monthly_records = []

for split in SPLITS:

    for month in range(1, 13):

        subset = results.loc[
            (results["split"] == split)
            & (results["Month"] == month)
        ]

        if subset.empty:
            continue

        metrics = calculate_metrics(
            subset["Actual"],
            subset["Predicted"]
        )

        monthly_records.append({
            "Split": split,
            "Month": month,
            **metrics
        })

monthly_performance = pd.DataFrame(
    monthly_records
)

monthly_performance.to_csv(
    TABLES / "05_monthly_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 13. Residual statistical analysis
# ------------------------------------------------------------

residual_records = []

for split in SPLITS:

    subset = results.loc[
        results["split"] == split
    ]

    residual = subset["Residual"]

    residual_records.append({
        "Split": split,
        "Samples": len(subset),
        "Mean": residual.mean(),
        "Median": residual.median(),
        "Standard_Deviation": residual.std(),
        "Minimum": residual.min(),
        "Maximum": residual.max(),
        "Skewness": residual.skew(),
        "Excess_Kurtosis": residual.kurt(),
        "Overprediction_Percentage": (
            (residual > 0).mean() * 100
        ),
        "Underprediction_Percentage": (
            (residual < 0).mean() * 100
        ),
        "Exact_Prediction_Percentage": (
            (residual == 0).mean() * 100
        )
    })

residual_summary = pd.DataFrame(
    residual_records
)

residual_summary.to_csv(
    TABLES / "06_residual_statistics.csv",
    index=False
)

# ------------------------------------------------------------
# 14. Five-fold expanding-window baseline evaluation
# ------------------------------------------------------------

# Use only the original training partition.
# Split calendar time into six consecutive blocks.
# First block is the initial historical window.
# Each following block becomes a validation fold.

training = results.loc[
    results["split"] == "train"
].copy()

calendar = pd.date_range(
    training["date"].min(),
    training["date"].max(),
    freq="D"
)

blocks = np.array_split(
    calendar.to_numpy(),
    6
)

cv_records = []

for fold in range(1, 6):

    fold_start = pd.Timestamp(
        blocks[fold][0]
    )

    fold_end = pd.Timestamp(
        blocks[fold][-1]
    )

    # Historical training targets must be available
    # before the first validation forecast origin.

    fold_train = training.loc[
        training["target_date"] < fold_start
    ]

    # Keep validation origins and targets
    # inside the current calendar block.

    fold_validation = training.loc[
        (training["date"] >= fold_start)
        & (training["target_date"] <= fold_end)
    ]

    if fold_train.empty or fold_validation.empty:

        raise ValueError(
            f"Insufficient data in fold {fold}"
        )

    metrics = calculate_metrics(
        fold_validation["Actual"],
        fold_validation["Predicted"]
    )

    cv_records.append({
        "Fold": fold,
        "Train_Samples": len(fold_train),
        "Train_Target_End": (
            fold_train["target_date"].max()
        ),
        "Validation_Start": fold_start,
        "Validation_End": fold_end,
        **metrics
    })

cv_results = pd.DataFrame(cv_records)

cv_results.to_csv(
    TABLES / "07_expanding_window_cv.csv",
    index=False
)

cv_summary = cv_results[[
    "MAE",
    "RMSE",
    "R2",
    "MAPE",
    "MBE"
]].agg(["mean", "std"]).T

cv_summary.columns = [
    "Mean",
    "Standard_Deviation"
]

cv_summary.to_csv(
    TABLES / "08_cross_validation_summary.csv"
)

print("\n--- FIVE-FOLD EXPANDING-WINDOW VALIDATION ---")

print(
    cv_results[[
        "Fold",
        "Train_Samples",
        "Samples",
        "MAE",
        "RMSE",
        "R2"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\nCross-validation summary:")

print(cv_summary.round(4))

# ------------------------------------------------------------
# 15. Computational cost analysis
# ------------------------------------------------------------

test_data = results.loc[
    results["split"] == "test"
].copy()

test_input = test_data[
    "pm25_current"
].to_numpy(dtype=float)

# Warm-up call

persistence_forecast(test_input)

timing_runs = []

for _ in range(100):

    start = perf_counter()

    persistence_forecast(test_input)

    timing_runs.append(
        perf_counter() - start
    )

median_test_time = np.median(
    timing_runs
)

computational_cost = pd.DataFrame({
    "Parameter": [
        "Model",
        "Training_Time_Seconds",
        "All_Prediction_Time_Seconds",
        "Test_Batch_Median_Time_Seconds",
        "Test_Batch_Samples",
        "Median_Time_Per_Sample_ms",
        "Learnable_Parameters",
        "Input_Features",
        "Timing_Repetitions"
    ],
    "Value": [
        MODEL_NAME,
        0.0,
        prediction_time,
        median_test_time,
        len(test_input),
        median_test_time / len(test_input) * 1000,
        0,
        1,
        100
    ]
})

computational_cost.to_csv(
    TABLES / "09_computational_cost.csv",
    index=False
)

print("\n--- COMPUTATIONAL COST ---")

print("Training required: No")

print("Learnable parameters: 0")

print("Input features: 1")

print(
    "Median test batch prediction time:",
    f"{median_test_time * 1000:.6f} ms"
)

print(
    "Median prediction time per sample:",
    f"{median_test_time / len(test_input) * 1000:.8f} ms"
)

# ------------------------------------------------------------
# 16. Largest forecasting errors
# ------------------------------------------------------------

largest_errors = (
    test_data.nlargest(
        20,
        "Absolute_Error"
    )[[
        "date",
        "target_date",
        "Actual",
        "Predicted",
        "Residual",
        "Absolute_Error",
        "Origin_Status",
        "gap_age_current"
    ]]
)

largest_errors.to_csv(
    TABLES / "10_largest_test_errors.csv",
    index=False
)

# ------------------------------------------------------------
# 17. Calendar-aware residual autocorrelation
# ------------------------------------------------------------

# Missing target dates are restored as NaN so that
# each lag corresponds to actual calendar days.

daily_residual = (
    test_data.set_index("target_date")["Residual"]
    .asfreq("D")
)

acf_records = []

for lag in range(1, 31):

    shifted = daily_residual.shift(lag)

    valid = (
        daily_residual.notna()
        & shifted.notna()
    )

    correlation = (
        daily_residual[valid].corr(shifted[valid])
        if valid.sum() > 2
        else np.nan
    )

    acf_records.append({
        "Lag_Days": lag,
        "Autocorrelation": correlation,
        "Valid_Pairs": valid.sum()
    })

residual_acf = pd.DataFrame(
    acf_records
)

residual_acf.to_csv(
    TABLES / "11_residual_autocorrelation.csv",
    index=False
)

# ------------------------------------------------------------
# 18. Visualization configuration
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300
})

generated_figures = []


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    generated_figures.append(filename)

    plt.close()

# ------------------------------------------------------------
# 19. Figures 1-3 - Actual versus predicted time series
# ------------------------------------------------------------

for number, split in enumerate(SPLITS, start=1):

    subset = results.loc[
        results["split"] == split
    ].copy()

    # Restore missing dates to prevent misleading
    # lines across unavailable target observations.

    plot_data = (
        subset.set_index("target_date")[[
            "Actual",
            "Predicted"
        ]]
        .asfreq("D")
    )

    plt.figure(figsize=(16, 6))

    plt.plot(
        plot_data.index,
        plot_data["Actual"],
        color="#1565C0",
        linewidth=1.5,
        label="Actual PM2.5"
    )

    plt.plot(
        plot_data.index,
        plot_data["Predicted"],
        color="#EF6C00",
        linestyle="--",
        linewidth=1.2,
        label="Persistence prediction"
    )

    plt.title(
        f"Persistence Forecasting - "
        f"{split.capitalize()} Dataset"
    )

    plt.xlabel("Target date")
    plt.ylabel("PM2.5 (source units)")
    plt.legend()

    save_figure(
        f"{number:02d}_actual_vs_predicted_{split}.png"
    )

# ------------------------------------------------------------
# 20. Figure 4 - Test prediction scatterplot
# ------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    test_data["Actual"],
    test_data["Predicted"],
    alpha=0.65,
    color="#1565C0",
    edgecolors="white",
    linewidths=0.4
)

lower = min(
    test_data["Actual"].min(),
    test_data["Predicted"].min()
)

upper = max(
    test_data["Actual"].max(),
    test_data["Predicted"].max()
)

plt.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="#C62828",
    label="Perfect prediction"
)

plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("Persistence - Test Prediction Scatterplot")
plt.gca().set_aspect("equal", adjustable="box")
plt.legend()

save_figure("04_test_prediction_scatter.png")

# ------------------------------------------------------------
# 21. Figure 5 - Test residual distribution
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

sns.histplot(
    test_data["Residual"],
    bins=25,
    kde=True,
    color="#1565C0"
)

plt.axvline(
    0,
    color="#C62828",
    linestyle="--",
    label="Zero residual"
)

plt.title("Distribution of Test Forecasting Residuals")
plt.xlabel("Residual (predicted minus actual)")
plt.ylabel("Frequency")
plt.legend()

save_figure("05_test_residual_distribution.png")

# ------------------------------------------------------------
# 22. Figure 6 - Residual time series
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    daily_residual.index,
    daily_residual,
    color="#1565C0",
    linewidth=1
)

plt.axhline(
    0,
    color="#C62828",
    linestyle="--"
)

plt.title("Persistence Forecasting Residuals over Time")
plt.xlabel("Target date")
plt.ylabel("Residual (source units)")

save_figure("06_residual_time_series.png")

# ------------------------------------------------------------
# 23. Figure 7 - Residual versus prediction
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    test_data["Predicted"],
    test_data["Residual"],
    alpha=0.6,
    color="#00897B"
)

plt.axhline(
    0,
    color="#C62828",
    linestyle="--"
)

plt.title("Residuals versus Predicted PM2.5")
plt.xlabel("Predicted PM2.5")
plt.ylabel("Residual")

save_figure("07_residual_vs_prediction.png")

# ------------------------------------------------------------
# 24. Figure 8 - MAE and RMSE across partitions
# ------------------------------------------------------------

plot_metrics = performance.melt(
    id_vars="Split",
    value_vars=["MAE", "RMSE"],
    var_name="Metric",
    value_name="Error"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=plot_metrics,
    x="Split",
    y="Error",
    hue="Metric",
    palette=["#1565C0", "#EF6C00"]
)

plt.title("Persistence Error across Dataset Partitions")
plt.ylabel("Forecasting error")
plt.xlabel("Dataset partition")

save_figure("08_partition_error_comparison.png")

# ------------------------------------------------------------
# 25. Figure 9 - R-squared comparison
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

bars = plt.bar(
    performance["Split"],
    performance["R2"],
    color=[
        "#1565C0",
        "#00897B",
        "#EF6C00"
    ]
)

plt.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.title("Persistence Coefficient of Determination")
plt.xlabel("Dataset partition")
plt.ylabel("R-squared")

save_figure("09_r2_comparison.png")

# ------------------------------------------------------------
# 26. Figure 10 - Missing-data robustness
# ------------------------------------------------------------

valid_robustness = robustness.loc[
    robustness["Samples"] > 0
]

plt.figure(figsize=(11, 6))

sns.barplot(
    data=valid_robustness,
    x="Split",
    y="RMSE",
    hue="Origin_Status",
    palette=["#1565C0", "#EF6C00"]
)

plt.title(
    "Persistence Performance: "
    "Observed versus Imputed Origins"
)

plt.xlabel("Dataset partition")
plt.ylabel("RMSE")

save_figure("10_missing_data_robustness.png")

# ------------------------------------------------------------
# 27. Figure 11 - Reliability group performance
# ------------------------------------------------------------

valid_reliability = reliability.loc[
    reliability["Samples"] > 0
]

plt.figure(figsize=(12, 6))

sns.barplot(
    data=valid_reliability,
    x="Reliability_Group",
    y="RMSE",
    hue="Split",
    order=[
        "Low",
        "Moderate",
        "Fully Observed"
    ],
    palette=[
        "#1565C0",
        "#00897B",
        "#EF6C00"
    ]
)

plt.title("Forecasting Performance by Input Reliability")
plt.xlabel("Seven-day historical data reliability")
plt.ylabel("RMSE")

save_figure("11_reliability_performance.png")

# ------------------------------------------------------------
# 28. Figure 12 - Seasonal forecasting performance
# ------------------------------------------------------------

valid_seasonal = seasonal_performance.loc[
    seasonal_performance["Samples"] > 0
]

plt.figure(figsize=(12, 6))

sns.barplot(
    data=valid_seasonal,
    x="Season",
    y="RMSE",
    hue="Split",
    order=[
        "Winter",
        "Spring",
        "Summer",
        "Autumn"
    ],
    palette=[
        "#1565C0",
        "#00897B",
        "#EF6C00"
    ]
)

plt.title("Seasonal Persistence Forecasting Performance")
plt.xlabel("Season")
plt.ylabel("RMSE")

save_figure("12_seasonal_performance.png")

# ------------------------------------------------------------
# 29. Figure 13 - Monthly test forecasting performance
# ------------------------------------------------------------

monthly_test = monthly_performance.loc[
    monthly_performance["Split"] == "test"
].sort_values("Month")

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_test["Month"],
    monthly_test["MAE"],
    marker="o",
    linewidth=2,
    label="MAE"
)

plt.plot(
    monthly_test["Month"],
    monthly_test["RMSE"],
    marker="s",
    linewidth=2,
    label="RMSE"
)

plt.xticks(
    range(1, 13),
    [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]
)

plt.title("Monthly Test Forecasting Performance")
plt.xlabel("Month")
plt.ylabel("Forecasting error")
plt.legend()

save_figure("13_monthly_test_performance.png")

# ------------------------------------------------------------
# 30. Figure 14 - Cross-validation performance
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    cv_results["Fold"],
    cv_results["MAE"],
    marker="o",
    linewidth=2,
    label="MAE"
)

plt.plot(
    cv_results["Fold"],
    cv_results["RMSE"],
    marker="s",
    linewidth=2,
    label="RMSE"
)

plt.axhline(
    cv_results["RMSE"].mean(),
    color="#C62828",
    linestyle="--",
    label="Mean CV RMSE"
)

plt.xticks(range(1, 6))

plt.title("Five-Fold Expanding-Window Baseline Evaluation")
plt.xlabel("Chronological validation fold")
plt.ylabel("Forecasting error")
plt.legend()

save_figure("14_cross_validation_performance.png")

# ------------------------------------------------------------
# 31. Figure 15 - Residual autocorrelation
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))

plt.stem(
    residual_acf["Lag_Days"],
    residual_acf["Autocorrelation"]
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.title("Calendar-Aware Test Residual Autocorrelation")
plt.xlabel("Lag (calendar days)")
plt.ylabel("Autocorrelation")

save_figure("15_residual_autocorrelation.png")

# ------------------------------------------------------------
# 32. Figure 16 - Absolute error distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=results,
    x="split",
    y="Absolute_Error",
    order=SPLITS,
    color="#64B5F6"
)

plt.title("Absolute Forecasting Error Distribution")
plt.xlabel("Dataset partition")
plt.ylabel("Absolute error")

save_figure("16_absolute_error_distribution.png")

# ------------------------------------------------------------
# 33. Figure 17 - Largest test forecasting errors
# ------------------------------------------------------------

error_plot = (
    largest_errors.head(10)
    .sort_values("Absolute_Error")
)

plt.figure(figsize=(11, 7))

bars = plt.barh(
    error_plot["target_date"].dt.strftime("%Y-%m-%d"),
    error_plot["Absolute_Error"],
    color="#C62828"
)

plt.bar_label(
    bars,
    fmt="%.1f",
    padding=4
)

plt.xlim(
    0,
    error_plot["Absolute_Error"].max() * 1.2
)

plt.title("Ten Largest Persistence Forecasting Errors")
plt.xlabel("Absolute error")
plt.ylabel("Target date")

save_figure("17_largest_forecasting_errors.png")

# ------------------------------------------------------------
# 34. Figure 18 - Cumulative absolute error distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for split in SPLITS:

    errors = np.sort(
        results.loc[
            results["split"] == split,
            "Absolute_Error"
        ].to_numpy()
    )

    cumulative = (
        np.arange(1, len(errors) + 1)
        / len(errors)
        * 100
    )

    plt.step(
        errors,
        cumulative,
        where="post",
        linewidth=2,
        label=split.capitalize()
    )

plt.title("Cumulative Distribution of Absolute Errors")
plt.xlabel("Absolute forecasting error")
plt.ylabel("Percentage of forecasts (%)")
plt.legend()

save_figure("18_cumulative_error_distribution.png")

# ------------------------------------------------------------
# 35. Final baseline overview
# ------------------------------------------------------------

test_metrics = performance.loc[
    performance["Split"] == "test"
].iloc[0]

overview = pd.DataFrame({
    "Parameter": [
        "Model",
        "Forecast_Horizon_Days",
        "Total_Samples",
        "Training_Samples",
        "Validation_Samples",
        "Testing_Samples",
        "Input_Features",
        "Learnable_Parameters",
        "Test_MAE",
        "Test_RMSE",
        "Test_R2",
        "Test_MAPE",
        "Test_sMAPE",
        "Test_MBE",
        "Test_Pearson_r",
        "Mean_CV_RMSE",
        "CV_RMSE_Standard_Deviation",
        "Forecast_Skill",
        "Figures_Generated"
    ],
    "Value": [
        MODEL_NAME,
        HORIZON,
        len(results),
        (results["split"] == "train").sum(),
        (results["split"] == "validation").sum(),
        (results["split"] == "test").sum(),
        1,
        0,
        test_metrics["MAE"],
        test_metrics["RMSE"],
        test_metrics["R2"],
        test_metrics["MAPE"],
        test_metrics["sMAPE"],
        test_metrics["MBE"],
        test_metrics["Pearson_r"],
        cv_results["RMSE"].mean(),
        cv_results["RMSE"].std(),
        test_metrics["Forecast_Skill"],
        len(generated_figures)
    ]
})

overview.to_csv(
    TABLES / "12_baseline_overview.csv",
    index=False
)

# ------------------------------------------------------------
# 36. Final integrity checks
# ------------------------------------------------------------

assert len(results) == len(df)

assert results["Predicted"].notna().all()

assert np.isfinite(
    results["Predicted"]
).all()

np.testing.assert_allclose(
    results["Predicted"],
    df["pm25_current"]
)

np.testing.assert_allclose(
    results["Actual"],
    df["target"]
)

assert (
    results["target_date"] - results["date"]
    == pd.Timedelta(days=1)
).all()

assert not results["target_date"].duplicated().any()

assert len(cv_results) == 5

print("\n--- DATA INTEGRITY CHECKS ---")

print("Prediction alignment: PASSED")
print("One-day forecast horizon: PASSED")
print("Genuine target preservation: PASSED")
print("Persistence formula verification: PASSED")
print("Finite predictions: PASSED")
print("Duplicate target dates check: PASSED")
print("Five chronological folds: PASSED")

# ------------------------------------------------------------
# 37. Final completion message
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 05 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nModel: Persistence")

print("Forecast horizon: 1 day")

print("Total predictions:", len(results))

print("\n--- FINAL TEST PERFORMANCE ---")

for metric in [
    "MAE",
    "MSE",
    "RMSE",
    "R2",
    "MAPE",
    "sMAPE",
    "MBE",
    "Pearson_r",
    "Forecast_Skill"
]:

    print(
        f"{metric}: "
        f"{test_metrics[metric]:.4f}"
    )

print("\nMean CV RMSE:",
      round(cv_results["RMSE"].mean(), 4))

print("CV RMSE standard deviation:",
      round(cv_results["RMSE"].std(), 4))

print("\nFigures generated:",
      len(generated_figures))

print("Tables generated: 12")

print("Prediction files generated: 4")

print("\nFigures saved in:")
print(FIGURES)

print("\nTables saved in:")
print(TABLES)

print("\nPredictions saved in:")
print(PREDICTIONS)

print("\nOriginal forecasting dataset unchanged.")

print("\nNext stage:")
print("Ridge Regression - One-Day Forecasting")
