
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 11E - ERROR ANALYSIS AND FINAL SCIENTIFIC ASSESSMENT
# ============================================================

import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

DATA = ROOT / "processed_data"

TABLES = ROOT / "tables" / "Error_Analysis"
FIGURES = ROOT / "figures" / "Error_Analysis"

for folder in [TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V2"
]

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#D97706",
    "Random Forest": "#2563EB",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#059669"
}

SEASONS = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

POLLUTION_GROUPS = [
    "Low",
    "Moderate",
    "Elevated",
    "High",
    "Extreme"
]

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 85)
print("STAGE 11E - COMPREHENSIVE ERROR ANALYSIS")
print("=" * 85)

# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def save_table(frame, name):

    frame.to_csv(
        TABLES / name,
        index=False
    )

    print("Saved table:", name)


def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print("Saved figure:", name)


def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    error = predicted - actual

    absolute_error = np.abs(error)

    n = len(actual)

    if n == 0:
        return {}

    nonzero = actual != 0

    mape = (
        100 * np.mean(
            absolute_error[nonzero]
            / np.abs(actual[nonzero])
        )
        if nonzero.any()
        else np.nan
    )

    return {
        "Samples": n,

        "Mean_Actual": actual.mean(),

        "Mean_Predicted": predicted.mean(),

        "MAE": absolute_error.mean(),

        "RMSE": np.sqrt(
            np.mean(error**2)
        ),

        "R2": (
            r2_score(actual, predicted)
            if n >= 2 and np.var(actual) > 0
            else np.nan
        ),

        "MAPE": mape,

        "MBE": error.mean(),

        "Error_SD": (
            error.std(ddof=1)
            if n > 1 else np.nan
        ),

        "Median_Error": np.median(error),

        "Median_Absolute_Error":
            np.median(absolute_error),

        "P90_Absolute_Error":
            np.percentile(absolute_error, 90),

        "P95_Absolute_Error":
            np.percentile(absolute_error, 95),

        "Maximum_Absolute_Error":
            absolute_error.max(),

        "Underestimation_Percent":
            100 * np.mean(error < -1e-8),

        "Overestimation_Percent":
            100 * np.mean(error > 1e-8),

        "Exact_Percent":
            100 * np.mean(
                np.abs(error) <= 1e-8
            )
    }


def grouped_metrics(frame, group_columns):

    rows = []

    for keys, group in frame.groupby(
        group_columns,
        observed=True,
        dropna=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(
            zip(group_columns, keys)
        )

        row.update(
            calculate_metrics(
                group["Actual"],
                group["Predicted"]
            )
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 3. LOAD ORIGINAL DATA AND PREDICTIONS
# ============================================================

dataset = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv",
    parse_dates=["date", "target_date"]
)

master = pd.read_csv(
    DATA / "Karachi_Master_Feature_Dataset.csv",
    parse_dates=["date"]
)

preprocessed = pd.read_csv(
    DATA / "Karachi_Preprocessed_Dataset.csv",
    parse_dates=["date"]
)

train = dataset.loc[
    dataset["split"].eq("train")
].copy()

assert len(train) == 1271

assert master["date"].is_unique
assert preprocessed["date"].is_unique

prediction_frames = []

for split in ["validation", "test"]:

    path = (
        ROOT / "tables"
        / "Statistical_Significance"
        / f"01_aligned_{split}_predictions.csv"
    )

    frame = pd.read_csv(
        path,
        parse_dates=["date", "target_date"]
    )

    frame["Split"] = split

    expected = (
        304 if split == "validation"
        else 230
    )

    assert len(frame) == expected

    assert frame["date"].is_unique

    assert (
        frame["target_date"]
        - frame["date"]
    ).dt.days.eq(1).all()

    assert np.isfinite(
        frame[
            ["Actual"] + MODEL_NAMES
        ].to_numpy(dtype=float)
    ).all()

    prediction_frames.append(frame)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

predictions = predictions.sort_values(
    "date"
).reset_index(drop=True)

print("\nTraining samples:", len(train))
print("Validation samples: 304")
print("Test samples: 230")

# ============================================================
# 4. TRAINING-DEFINED POLLUTION THRESHOLDS
# ============================================================

percentiles = [
    10, 25, 50, 75, 90, 95, 99
]

thresholds = {
    f"P{p}": float(
        np.percentile(train["target"], p)
    )
    for p in percentiles
}

threshold_table = pd.DataFrame([
    {
        "Percentile": name,
        "Threshold": value,
        "Source": "Training targets only"
    }
    for name, value in thresholds.items()
])

save_table(
    threshold_table,
    "01_training_pollution_thresholds.csv"
)

print("\n--- TRAINING POLLUTION THRESHOLDS ---")

print(
    threshold_table.to_string(index=False)
)

# ============================================================
# 5. ADD FORECAST-ORIGIN CONTEXT
# ============================================================

context_columns = [
    "date",
    "pm25_current",
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30",
    "T2M_current",
    "RH2M_current",
    "WS10M_current",
    "PS_current",
    "PRECTOTCORR_current"
]

missing_columns = [
    column
    for column in context_columns
    if column not in master.columns
]

assert not missing_columns, (
    f"Missing context columns: {missing_columns}"
)

predictions = predictions.merge(
    master[context_columns],
    on="date",
    how="left",
    validate="one_to_one"
)

assert predictions[
    context_columns[1:]
].notna().all().all()

# Verify genuine target values.

observed_lookup = preprocessed.set_index(
    "date"
)["pm25_observed"]

genuine_targets = predictions[
    "target_date"
].map(observed_lookup)

np.testing.assert_allclose(
    predictions["Actual"],
    genuine_targets,
    atol=1e-8,
    rtol=0
)

# Actual origin PM2.5 may be missing.

predictions["Origin_Observed_PM25"] = (
    predictions["date"].map(
        observed_lookup
    )
)

predictions["Actual_Change"] = (
    predictions["Actual"]
    - predictions["Origin_Observed_PM25"]
)

predictions["Season"] = (
    predictions["target_date"]
    .dt.month
    .map(get_season)
)

predictions["Month"] = (
    predictions["target_date"]
    .dt.to_period("M")
    .astype(str)
)

predictions["Origin_Status"] = np.where(
    predictions["pm25_missing_current"].eq(0),
    "Observed",
    "Imputed"
)

predictions["Reliability_Group"] = np.select(
    [
        predictions["observed_fraction_7"].ge(
            1 - 1e-8
        ),

        predictions["observed_fraction_7"].ge(
            0.7
        )
    ],
    [
        "Complete",
        "Partial"
    ],
    default="Low"
)

# ============================================================
# 6. POLLUTION INTENSITY CLASSIFICATION
# ============================================================

predictions["Pollution_Group"] = pd.cut(
    predictions["Actual"],
    bins=[
        -np.inf,
        thresholds["P25"],
        thresholds["P75"],
        thresholds["P90"],
        thresholds["P95"],
        np.inf
    ],
    labels=POLLUTION_GROUPS,
    right=False
)

assert predictions[
    "Pollution_Group"
].notna().all()

# ============================================================
# 7. TRAINING-DEFINED RAPID CHANGE THRESHOLD
# ============================================================
#
# Genuine consecutive observations only.
# No imputed values used to define actual changes.
# ============================================================

training_calendar = preprocessed.loc[
    preprocessed["split"].eq("train")
].sort_values("date").copy()

training_calendar["Previous_PM25"] = (
    training_calendar["pm25_observed"]
    .shift(1)
)

training_calendar["Previous_Date"] = (
    training_calendar["date"].shift(1)
)

valid_change = (
    training_calendar["pm25_observed"].notna()
    & training_calendar["Previous_PM25"].notna()
    & (
        training_calendar["date"]
        - training_calendar["Previous_Date"]
    ).dt.days.eq(1)
)

training_changes = (
    training_calendar.loc[
        valid_change,
        "pm25_observed"
    ]
    - training_calendar.loc[
        valid_change,
        "Previous_PM25"
    ]
)

rapid_threshold = float(
    np.percentile(
        np.abs(training_changes),
        90
    )
)

assert rapid_threshold > 0

predictions["Change_Group"] = np.select(
    [
        predictions["Actual_Change"].isna(),

        predictions["Actual_Change"].ge(
            rapid_threshold
        ),

        predictions["Actual_Change"].le(
            -rapid_threshold
        )
    ],
    [
        "Unavailable",
        "Rapid Increase",
        "Rapid Decrease"
    ],
    default="Normal Change"
)

change_threshold_table = pd.DataFrame([{
    "Training_Consecutive_Observed_Pairs":
        len(training_changes),

    "Absolute_Change_P90":
        rapid_threshold,

    "Definition":
        "Training P90 of absolute daily PM2.5 change"
}])

save_table(
    change_threshold_table,
    "02_rapid_change_threshold.csv"
)

print(
    "\nRapid change threshold:",
    round(rapid_threshold, 4)
)

# ============================================================
# 8. CONVERT TO LONG-FORM ERROR DATASET
# ============================================================

long_frames = []

for name in MODEL_NAMES:

    frame = predictions.drop(
        columns=MODEL_NAMES
    ).copy()

    frame["Model"] = name

    frame["Predicted"] = predictions[name]

    frame["Error"] = (
        frame["Predicted"]
        - frame["Actual"]
    )

    frame["Absolute_Error"] = (
        frame["Error"].abs()
    )

    frame["Squared_Error"] = (
        frame["Error"]**2
    )

    frame["Predicted_Change"] = (
        frame["Predicted"]
        - frame["Origin_Observed_PM25"]
    )

    frame["Change_Error"] = (
        frame["Predicted_Change"]
        - frame["Actual_Change"]
    )

    long_frames.append(frame)

errors = pd.concat(
    long_frames,
    ignore_index=True
)

assert len(errors) == 2670

save_table(
    errors,
    "03_complete_daily_error_dataset.csv"
)

# ============================================================
# 9. OVERALL ERROR PERFORMANCE
# ============================================================

overall = grouped_metrics(
    errors,
    ["Split", "Model"]
)

save_table(
    overall,
    "04_complete_error_performance.csv"
)

print("\n--- OVERALL ERROR PERFORMANCE ---")

print(
    overall[[
        "Split",
        "Model",
        "Samples",
        "MAE",
        "RMSE",
        "MBE",
        "P95_Absolute_Error",
        "Maximum_Absolute_Error"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 10. RESIDUAL DISTRIBUTION ANALYSIS
# ============================================================

distribution_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    residual = group["Error"].to_numpy()

    jb = stats.jarque_bera(residual)

    distribution_rows.append({
        "Split": split,
        "Model": name,
        "Samples": len(group),

        "Mean_Error": residual.mean(),

        "SD_Error": residual.std(ddof=1),

        "Skewness": stats.skew(
            residual,
            bias=False
        ),

        "Excess_Kurtosis": stats.kurtosis(
            residual,
            fisher=True,
            bias=False
        ),

        "Error_P01":
            np.percentile(residual, 1),

        "Error_P05":
            np.percentile(residual, 5),

        "Error_P25":
            np.percentile(residual, 25),

        "Error_P50":
            np.percentile(residual, 50),

        "Error_P75":
            np.percentile(residual, 75),

        "Error_P95":
            np.percentile(residual, 95),

        "Error_P99":
            np.percentile(residual, 99),

        "Jarque_Bera_Statistic":
            jb.statistic,

        "Jarque_Bera_p_Descriptive":
            jb.pvalue
    })

distribution = pd.DataFrame(
    distribution_rows
)

save_table(
    distribution,
    "05_residual_distribution_statistics.csv"
)

# ============================================================
# 11. ERROR MAGNITUDE CLASSIFICATION
# ============================================================

error_limits = [5, 10, 20, 30, 50]

coverage_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    for limit in error_limits:

        count = int(
            group["Absolute_Error"]
            .le(limit)
            .sum()
        )

        coverage_rows.append({
            "Split": split,
            "Model": name,
            "Error_Limit": limit,
            "Samples": len(group),
            "Within_Limit": count,
            "Coverage_Percent":
                100 * count / len(group)
        })

coverage = pd.DataFrame(coverage_rows)

save_table(
    coverage,
    "06_error_tolerance_coverage.csv"
)

errors["Error_Severity"] = pd.cut(
    errors["Absolute_Error"],
    bins=[
        -np.inf,
        10,
        20,
        30,
        50,
        np.inf
    ],
    labels=[
        "0-10",
        ">10-20",
        ">20-30",
        ">30-50",
        ">50"
    ],
    right=True
)

severity = (
    errors.groupby(
        ["Split", "Model", "Error_Severity"],
        observed=False
    )
    .size()
    .reset_index(name="Count")
)

severity["Percent"] = (
    100 * severity["Count"]
    / severity.groupby(
        ["Split", "Model"]
    )["Count"].transform("sum")
)

save_table(
    severity,
    "07_error_severity_distribution.csv"
)

# ============================================================
# 12. POLLUTION-LEVEL ERROR ANALYSIS
# ============================================================

pollution_performance = grouped_metrics(
    errors,
    ["Split", "Model", "Pollution_Group"]
)

save_table(
    pollution_performance,
    "08_pollution_level_performance.csv"
)

print("\n--- GARA POLLUTION-LEVEL PERFORMANCE ---")

print(
    pollution_performance.loc[
        pollution_performance["Model"]
        .eq("GARA-Net V2"),
        [
            "Split",
            "Pollution_Group",
            "Samples",
            "Mean_Actual",
            "Mean_Predicted",
            "MAE",
            "RMSE",
            "MBE"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 13. RAPID CHANGE AND DIRECTIONAL ACCURACY
# ============================================================

change_errors = errors.loc[
    errors["Actual_Change"].notna()
].copy()

change_performance = grouped_metrics(
    change_errors,
    ["Split", "Model", "Change_Group"]
)

save_table(
    change_performance,
    "09_rapid_change_performance.csv"
)

direction_rows = []

for (split, name), group in change_errors.groupby(
    ["Split", "Model"]
):

    actual_direction = np.sign(
        group["Actual_Change"]
    )

    predicted_direction = np.sign(
        group["Predicted_Change"]
    )

    nonzero = actual_direction != 0

    rising = actual_direction > 0
    falling = actual_direction < 0

    direction_rows.append({
        "Split": split,
        "Model": name,
        "Observed_Origin_Samples": len(group),

        "Directional_Accuracy_Percent":
            100 * np.mean(
                actual_direction
                == predicted_direction
            ),

        "Nonzero_Change_Direction_Accuracy":
            100 * np.mean(
                actual_direction[nonzero]
                == predicted_direction[nonzero]
            ) if nonzero.any() else np.nan,

        "Rising_Event_Recall":
            100 * np.mean(
                predicted_direction[rising] > 0
            ) if rising.any() else np.nan,

        "Falling_Event_Recall":
            100 * np.mean(
                predicted_direction[falling] < 0
            ) if falling.any() else np.nan,

        "Change_MAE":
            np.mean(
                np.abs(group["Change_Error"])
            ),

        "Change_RMSE":
            np.sqrt(
                np.mean(group["Change_Error"]**2)
            )
    })

direction = pd.DataFrame(direction_rows)

save_table(
    direction,
    "10_directional_accuracy.csv"
)

print("\n--- DIRECTIONAL ACCURACY ---")

print(
    direction.round(4).to_string(index=False)
)

# ============================================================
# 14. EXTREME POLLUTION EVENT ANALYSIS
# ============================================================

peak_rows = []

for percentile in ["P90", "P95", "P99"]:

    threshold = thresholds[percentile]

    for (split, name), group in errors.groupby(
        ["Split", "Model"]
    ):

        peaks = group.loc[
            group["Actual"].ge(threshold)
        ]

        if peaks.empty:
            continue

        detected = peaks[
            "Predicted"
        ].ge(threshold)

        row = {
            "Split": split,
            "Model": name,
            "Threshold_Name": percentile,
            "Threshold": threshold,
            "Actual_Peak_Events": len(peaks),

            "Detected_Events":
                int(detected.sum()),

            "Missed_Events":
                int((~detected).sum()),

            "Raw_Threshold_Recall_Percent":
                100 * detected.mean(),

            "Mean_Peak_Underprediction":
                np.mean(
                    np.maximum(
                        peaks["Actual"]
                        - peaks["Predicted"],
                        0
                    )
                )
        }

        row.update(
            calculate_metrics(
                peaks["Actual"],
                peaks["Predicted"]
            )
        )

        peak_rows.append(row)

peak_performance = pd.DataFrame(
    peak_rows
)

save_table(
    peak_performance,
    "11_extreme_event_performance.csv"
)

# Save individual high-pollution events.

peak_events = errors.loc[
    errors["Actual"].ge(
        thresholds["P90"]
    )
].copy()

save_table(
    peak_events,
    "12_individual_high_pollution_events.csv"
)

print("\n--- GARA EXTREME EVENT PERFORMANCE ---")

print(
    peak_performance.loc[
        peak_performance["Model"]
        .eq("GARA-Net V2"),
        [
            "Split",
            "Threshold_Name",
            "Threshold",
            "Actual_Peak_Events",
            "Detected_Events",
            "Missed_Events",
            "RMSE",
            "MBE"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 15. SEASONAL AND MONTHLY ERROR ANALYSIS
# ============================================================

seasonal = grouped_metrics(
    errors,
    ["Split", "Model", "Season"]
)

monthly = grouped_metrics(
    errors,
    ["Split", "Model", "Month"]
)

save_table(
    seasonal,
    "13_seasonal_error_performance.csv"
)

save_table(
    monthly,
    "14_monthly_error_performance.csv"
)

# ============================================================
# 16. MONITORING RELIABILITY ANALYSIS
# ============================================================

origin_performance = grouped_metrics(
    errors,
    ["Split", "Model", "Origin_Status"]
)

reliability_performance = grouped_metrics(
    errors,
    ["Split", "Model", "Reliability_Group"]
)

save_table(
    origin_performance,
    "15_origin_status_error_performance.csv"
)

save_table(
    reliability_performance,
    "16_reliability_error_performance.csv"
)

# ============================================================
# 17. METEOROLOGICAL ERROR ANALYSIS
# ============================================================
#
# Weather categories are defined using training
# terciles, not validation or test quantiles.
#
# All weather values correspond to forecast origin.
# ============================================================

weather_features = [
    "T2M_current",
    "RH2M_current",
    "WS10M_current",
    "PS_current"
]

weather_threshold_rows = []
weather_result_frames = []

for feature in weather_features:

    lower, upper = np.quantile(
        train[feature],
        [1/3, 2/3]
    )

    weather_threshold_rows.append({
        "Weather_Feature": feature,
        "Lower_Tercile": lower,
        "Upper_Tercile": upper,
        "Source": "Training features only"
    })

    weather_frame = errors.copy()

    weather_frame["Weather_Group"] = (
        np.select(
            [
                weather_frame[feature] < lower,
                weather_frame[feature] >= upper
            ],
            [
                "Low",
                "High"
            ],
            default="Moderate"
        )
    )

    result = grouped_metrics(
        weather_frame,
        [
            "Split",
            "Model",
            "Weather_Group"
        ]
    )

    result["Weather_Feature"] = feature

    weather_result_frames.append(result)

# Rainfall: distinguish positive precipitation
# from zero/non-positive values.

rain_frame = errors.copy()

rain_frame["Weather_Group"] = np.where(
    rain_frame["PRECTOTCORR_current"] > 0,
    "Positive precipitation",
    "No positive precipitation"
)

rain_result = grouped_metrics(
    rain_frame,
    ["Split", "Model", "Weather_Group"]
)

rain_result["Weather_Feature"] = (
    "PRECTOTCORR_current"
)

weather_result_frames.append(rain_result)

weather_threshold_table = pd.DataFrame(
    weather_threshold_rows
)

weather_performance = pd.concat(
    weather_result_frames,
    ignore_index=True
)

save_table(
    weather_threshold_table,
    "17_training_weather_thresholds.csv"
)

save_table(
    weather_performance,
    "18_meteorological_error_performance.csv"
)

# ============================================================
# 18. ERROR-CONTEXT CORRELATION
# ============================================================
#
# Descriptive Spearman correlations.
# No causal interpretation.
# ============================================================

correlation_features = [
    "Actual",
    "pm25_current",
    "Actual_Change",
    "T2M_current",
    "RH2M_current",
    "WS10M_current",
    "PS_current",
    "PRECTOTCORR_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30"
]

correlation_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    for feature in correlation_features:

        valid = group[[
            feature,
            "Error",
            "Absolute_Error"
        ]].dropna()

        for error_type in [
            "Error",
            "Absolute_Error"
        ]:

            if (
                len(valid) < 3
                or valid[feature].nunique() < 2
                or valid[error_type].nunique() < 2
            ):

                correlation = np.nan

            else:

                correlation = stats.spearmanr(
                    valid[feature],
                    valid[error_type]
                ).statistic

            correlation_rows.append({
                "Split": split,
                "Model": name,
                "Feature": feature,
                "Error_Type": error_type,
                "Samples": len(valid),
                "Spearman_Rho": correlation
            })

correlations = pd.DataFrame(
    correlation_rows
)

save_table(
    correlations,
    "19_error_context_correlations.csv"
)

# ============================================================
# 19. CALENDAR-AWARE ERROR AUTOCORRELATION
# ============================================================
#
# Only pairs separated by the exact calendar lag
# are used. Missing dates are not compressed.
# ============================================================

acf_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    residual = group.set_index(
        "target_date"
    )["Error"].sort_index()

    for lag in range(1, 31):

        shifted = residual.copy()

        shifted.index = (
            shifted.index
            + pd.Timedelta(days=lag)
        )

        paired = pd.concat(
            [
                residual.rename("Current"),
                shifted.rename("Lagged")
            ],
            axis=1
        ).dropna()

        correlation = (
            paired["Current"].corr(
                paired["Lagged"]
            )
            if len(paired) >= 3
            else np.nan
        )

        acf_rows.append({
            "Split": split,
            "Model": name,
            "Calendar_Lag_Days": lag,
            "Available_Pairs": len(paired),
            "Error_Autocorrelation": correlation
        })

acf = pd.DataFrame(acf_rows)

save_table(
    acf,
    "20_calendar_error_autocorrelation.csv"
)

# ============================================================
# 20. CONSECUTIVE HIGH-ERROR EPISODES
# ============================================================
#
# Define large errors using a fixed tolerance of
# 30 dataset units.
#
# Missing dates break consecutive error runs.
# ============================================================

LARGE_ERROR_LIMIT = 30

episode_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    group = group.sort_values(
        "target_date"
    ).copy()

    high = group["Absolute_Error"].gt(
        LARGE_ERROR_LIMIT
    )

    consecutive = group[
        "target_date"
    ].diff().dt.days.eq(1)

    new_episode = (
        ~high
        | ~high.shift(
            1,
            fill_value=False
        )
        | ~consecutive
    )

    group["Episode_ID"] = (
        new_episode.cumsum()
    )

    for episode_id, episode in group.loc[
        high
    ].groupby("Episode_ID"):

        episode_rows.append({
            "Split": split,
            "Model": name,
            "Episode_ID": episode_id,

            "Start_Date":
                episode["target_date"].min(),

            "End_Date":
                episode["target_date"].max(),

            "Duration_Days": len(episode),

            "Mean_Absolute_Error":
                episode["Absolute_Error"].mean(),

            "Maximum_Absolute_Error":
                episode["Absolute_Error"].max()
        })

episodes = pd.DataFrame(episode_rows)

save_table(
    episodes,
    "21_consecutive_large_error_episodes.csv"
)

# ============================================================
# 21. WORST-CASE FORECAST ANALYSIS
# ============================================================

worst_frames = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    worst = group.nlargest(
        10,
        "Absolute_Error"
    ).copy()

    worst["Error_Rank"] = np.arange(
        1,
        len(worst) + 1
    )

    worst_frames.append(worst)

worst_cases = pd.concat(
    worst_frames,
    ignore_index=True
)

save_table(
    worst_cases,
    "22_top_10_worst_forecasts_per_model.csv"
)

gara_worst = worst_cases.loc[
    worst_cases["Model"].eq("GARA-Net V2")
].copy()

gara_worst = gara_worst.merge(
    predictions[[
        "date",
        "target_date",
        "Persistence",
        "Ridge Regression",
        "Random Forest",
        "LSTM"
    ]],
    on=["date", "target_date"],
    how="left",
    validate="one_to_one"
)

save_table(
    gara_worst,
    "23_GARA_worst_case_diagnostics.csv"
)

print("\n--- GARA TOP 10 TEST ERRORS ---")

print(
    gara_worst.loc[
        gara_worst["Split"].eq("test"),
        [
            "Error_Rank",
            "target_date",
            "Actual",
            "Predicted",
            "Error",
            "Season",
            "Change_Group",
            "Origin_Status"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 22. GARA VERSUS RANDOM FOREST ERROR ANALYSIS
# ============================================================

paired = predictions.copy()

paired["GARA_Error"] = (
    paired["GARA-Net V2"]
    - paired["Actual"]
)

paired["RF_Error"] = (
    paired["Random Forest"]
    - paired["Actual"]
)

paired["GARA_Absolute_Error"] = (
    paired["GARA_Error"].abs()
)

paired["RF_Absolute_Error"] = (
    paired["RF_Error"].abs()
)

paired["Absolute_Error_Improvement"] = (
    paired["RF_Absolute_Error"]
    - paired["GARA_Absolute_Error"]
)

paired["Squared_Error_Improvement"] = (
    paired["RF_Error"]**2
    - paired["GARA_Error"]**2
)

paired["Winner"] = np.select(
    [
        paired["Absolute_Error_Improvement"]
        > 1e-8,

        paired["Absolute_Error_Improvement"]
        < -1e-8
    ],
    [
        "GARA-Net V2",
        "Random Forest"
    ],
    default="Tie"
)

save_table(
    paired,
    "24_GARA_RF_daily_error_comparison.csv"
)

comparison_rows = []

for category in [
    "Season",
    "Pollution_Group",
    "Change_Group",
    "Origin_Status",
    "Reliability_Group"
]:

    for (split, label), group in paired.groupby(
        ["Split", category],
        observed=True
    ):

        gara_rmse = np.sqrt(
            np.mean(group["GARA_Error"]**2)
        )

        rf_rmse = np.sqrt(
            np.mean(group["RF_Error"]**2)
        )

        comparison_rows.append({
            "Split": split,
            "Category": category,
            "Group": label,
            "Samples": len(group),

            "GARA_RMSE": gara_rmse,

            "RF_RMSE": rf_rmse,

            "RMSE_Improvement_Percent":
                100 * (rf_rmse - gara_rmse)
                / rf_rmse
                if rf_rmse > 0 else np.nan,

            "GARA_Wins":
                int(
                    group["Winner"]
                    .eq("GARA-Net V2")
                    .sum()
                ),

            "RF_Wins":
                int(
                    group["Winner"]
                    .eq("Random Forest")
                    .sum()
                ),

            "Ties":
                int(
                    group["Winner"]
                    .eq("Tie")
                    .sum()
                )
        })

subgroup_comparison = pd.DataFrame(
    comparison_rows
)

save_table(
    subgroup_comparison,
    "25_GARA_RF_subgroup_comparison.csv"
)

# ============================================================
# 23. SQUARED ERROR CONCENTRATION
# ============================================================
#
# Determine whether a small number of forecasts
# account for a large proportion of total error.
# ============================================================

concentration_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    ranked = group.sort_values(
        "Squared_Error",
        ascending=False
    )

    total_squared_error = (
        ranked["Squared_Error"].sum()
    )

    for fraction in [
        0.01, 0.05, 0.10, 0.20
    ]:

        count = max(
            1,
            int(
                np.ceil(
                    fraction * len(ranked)
                )
            )
        )

        top = ranked.head(count)

        concentration_rows.append({
            "Split": split,
            "Model": name,

            "Top_Fraction_Percent":
                100 * fraction,

            "Forecast_Count": count,

            "Squared_Error_Share_Percent":
                100
                * top["Squared_Error"].sum()
                / total_squared_error
                if total_squared_error > 0
                else np.nan
        })

concentration = pd.DataFrame(
    concentration_rows
)

save_table(
    concentration,
    "26_squared_error_concentration.csv"
)

# ============================================================
# 24. PREDICTION COMPRESSION AND CALIBRATION
# ============================================================
#
# A slope below one may indicate compressed
# predicted variation relative to observations.
#
# These are descriptive regression diagnostics,
# not fitted forecasting corrections.
# ============================================================

calibration_rows = []

for (split, name), group in errors.groupby(
    ["Split", "Model"]
):

    actual = group["Actual"].to_numpy()

    predicted = group["Predicted"].to_numpy()

    fit = stats.linregress(
        actual,
        predicted
    )

    calibration_rows.append({
        "Split": split,
        "Model": name,
        "Samples": len(group),

        "Actual_SD":
            actual.std(ddof=1),

        "Predicted_SD":
            predicted.std(ddof=1),

        "Predicted_to_Actual_SD_Ratio":
            predicted.std(ddof=1)
            / actual.std(ddof=1),

        "Predicted_on_Actual_Slope":
            fit.slope,

        "Predicted_on_Actual_Intercept":
            fit.intercept,

        "Pearson_Correlation":
            fit.rvalue,

        "Actual_Maximum":
            actual.max(),

        "Predicted_Maximum":
            predicted.max()
    })

calibration = pd.DataFrame(
    calibration_rows
)

save_table(
    calibration,
    "27_prediction_compression_diagnostics.csv"
)

# ============================================================
# 25. COLLECT PREVIOUS EXPERIMENTAL EVIDENCE
# ============================================================

evidence_sources = {
    "Repeated Evaluation":
        ROOT / "tables" / "Repeated_Evaluation"
        / "06_repeated_evaluation_summary.csv",

    "Statistical Significance":
        ROOT / "tables" / "Statistical_Significance"
        / "11_final_statistical_summary.csv",

    "Operational Cost":
        ROOT / "tables" / "Cost_Risk_Evaluation"
        / "15_final_primary_leaderboard.csv",

    "Robustness":
        ROOT / "tables" / "Robustness_Sensitivity"
        / "13_overall_robustness_ranking.csv",

    "Model Comparison":
        ROOT / "tables" / "Comprehensive_Comparison"
        / "19_master_model_comparison.csv",

    "Computational Cost":
        ROOT / "tables" / "Computational_Cost"
        / "18_complete_accuracy_efficiency_comparison.csv",

    "Original GARA Ablation":
        ROOT / "tables" / "GARA_Net_V2"
        / "06_final_ablation.csv"
}

evidence_rows = []

for name, path in evidence_sources.items():

    exists = path.exists()

    row_count = (
        len(pd.read_csv(path))
        if exists else 0
    )

    evidence_rows.append({
        "Experiment": name,
        "File": str(path.relative_to(ROOT)),
        "Available": exists,
        "Rows": row_count
    })

evidence_inventory = pd.DataFrame(
    evidence_rows
)

save_table(
    evidence_inventory,
    "28_previous_experimental_evidence.csv"
)

# ============================================================
# 26. FIGURES - RESIDUAL DISTRIBUTIONS
# ============================================================

for split in ["validation", "test"]:

    frame = errors.loc[
        errors["Split"].eq(split)
    ]

    # Residual histograms.

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9)
    )

    axes = axes.ravel()

    bins = np.linspace(
        frame["Error"].min(),
        frame["Error"].max(),
        31
    )

    for ax, name in zip(
        axes,
        MODEL_NAMES
    ):

        residual = frame.loc[
            frame["Model"].eq(name),
            "Error"
        ]

        ax.hist(
            residual,
            bins=bins,
            color=COLORS[name],
            alpha=0.8,
            edgecolor="white"
        )

        ax.axvline(
            0,
            color="black",
            linestyle="--"
        )

        ax.axvline(
            residual.mean(),
            color="red",
            linestyle=":"
        )

        ax.set_title(name)
        ax.set_xlabel("Forecast error")
        ax.set_ylabel("Frequency")

    axes[-1].axis("off")

    fig.suptitle(
        f"{split.title()} Residual Distributions",
        fontsize=17
    )

    save_figure(
        f"01_residual_histograms_{split}.png"
    )

    # Residual boxplot.

    plt.figure(figsize=(11, 6))

    data = [
        frame.loc[
            frame["Model"].eq(name),
            "Error"
        ]
        for name in MODEL_NAMES
    ]

    boxes = plt.boxplot(
        data,
        tick_labels=MODEL_NAMES,
        patch_artist=True
    )

    for box, name in zip(
        boxes["boxes"],
        MODEL_NAMES
    ):

        box.set_facecolor(
            COLORS[name]
        )

        box.set_alpha(0.6)

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.ylabel("Forecast error")
    plt.title(
        f"{split.title()} Residual Comparison"
    )

    plt.xticks(rotation=15)

    save_figure(
        f"02_residual_boxplot_{split}.png"
    )

    # Absolute error empirical CDF.

    plt.figure(figsize=(10, 6))

    for name in MODEL_NAMES:

        absolute = np.sort(
            frame.loc[
                frame["Model"].eq(name),
                "Absolute_Error"
            ].to_numpy()
        )

        probability = (
            np.arange(1, len(absolute) + 1)
            / len(absolute)
        )

        plt.step(
            absolute,
            probability,
            where="post",
            color=COLORS[name],
            label=name,
            linewidth=2
        )

    plt.xlabel("Absolute forecasting error")
    plt.ylabel("Cumulative proportion")
    plt.title(
        f"{split.title()} Absolute Error ECDF"
    )

    plt.legend()

    save_figure(
        f"03_absolute_error_ecdf_{split}.png"
    )

# ============================================================
# 27. FIGURES - GARA RESIDUAL DIAGNOSTICS
# ============================================================

for split in ["validation", "test"]:

    frame = errors.loc[
        errors["Split"].eq(split)
        & errors["Model"].eq("GARA-Net V2")
    ].sort_values("target_date")

    # Residual time series.

    plt.figure(figsize=(14, 6))

    plt.plot(
        frame["target_date"],
        frame["Error"],
        color="#059669",
        linewidth=1
    )

    plt.scatter(
        frame["target_date"],
        frame["Error"],
        color="#059669",
        s=12
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    for limit in [-30, 30]:

        plt.axhline(
            limit,
            color="red",
            linestyle=":",
            alpha=0.7
        )

    plt.ylabel("Forecast error")
    plt.title(
        f"GARA-Net V2: {split.title()} Residuals"
    )

    save_figure(
        f"04_GARA_residual_time_series_{split}.png"
    )

    # Residual versus actual pollution.

    plt.figure(figsize=(9, 6))

    plt.scatter(
        frame["Actual"],
        frame["Error"],
        color="#059669",
        alpha=0.65,
        edgecolor="white"
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    slope, intercept, *_ = stats.linregress(
        frame["Actual"],
        frame["Error"]
    )

    x = np.linspace(
        frame["Actual"].min(),
        frame["Actual"].max(),
        100
    )

    plt.plot(
        x,
        intercept + slope*x,
        color="red",
        linewidth=2,
        label="Descriptive linear trend"
    )

    plt.xlabel("Actual PM2.5")
    plt.ylabel("Forecast error")
    plt.title(
        f"GARA-Net V2: Error versus Actual ({split})"
    )

    plt.legend()

    save_figure(
        f"05_GARA_error_vs_actual_{split}.png"
    )

    # Residual versus predicted.

    plt.figure(figsize=(9, 6))

    plt.scatter(
        frame["Predicted"],
        frame["Error"],
        color="#059669",
        alpha=0.65
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Predicted PM2.5")
    plt.ylabel("Forecast error")
    plt.title(
        f"GARA-Net V2: Residual versus Forecast ({split})"
    )

    save_figure(
        f"06_GARA_residual_vs_prediction_{split}.png"
    )

    # Q-Q plot.

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    stats.probplot(
        frame["Error"],
        dist="norm",
        plot=ax
    )

    ax.set_title(
        f"GARA-Net V2 Normal Q-Q Plot ({split})"
    )

    save_figure(
        f"07_GARA_QQ_plot_{split}.png"
    )

# ============================================================
# 28. FIGURES - SUBGROUP PERFORMANCE
# ============================================================

def grouped_bar_plot(
    table,
    split,
    category,
    order,
    metric,
    title,
    filename
):

    frame = table.loc[
        table["Split"].eq(split)
    ]

    pivot = frame.pivot(
        index=category,
        columns="Model",
        values=metric
    )

    pivot = pivot.reindex(
        index=order,
        columns=MODEL_NAMES
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        color=[
            COLORS[name]
            for name in MODEL_NAMES
        ],
        width=0.8
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.set_title(title)

    if metric == "MBE":

        ax.axhline(
            0,
            color="black",
            linewidth=1
        )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.legend(
        fontsize=9,
        ncol=2
    )

    save_figure(filename)


for split in ["validation", "test"]:

    grouped_bar_plot(
        pollution_performance,
        split,
        "Pollution_Group",
        POLLUTION_GROUPS,
        "RMSE",
        f"Pollution-Level RMSE ({split})",
        f"08_pollution_level_RMSE_{split}.png"
    )

    grouped_bar_plot(
        pollution_performance,
        split,
        "Pollution_Group",
        POLLUTION_GROUPS,
        "MBE",
        f"Pollution-Level Bias ({split})",
        f"09_pollution_level_bias_{split}.png"
    )

    grouped_bar_plot(
        change_performance,
        split,
        "Change_Group",
        [
            "Rapid Decrease",
            "Normal Change",
            "Rapid Increase"
        ],
        "RMSE",
        f"Rapid Pollution Change Performance ({split})",
        f"10_rapid_change_RMSE_{split}.png"
    )

    grouped_bar_plot(
        seasonal,
        split,
        "Season",
        SEASONS,
        "RMSE",
        f"Seasonal Forecasting Error ({split})",
        f"11_seasonal_RMSE_{split}.png"
    )

# ============================================================
# 29. FIGURES - PEAK EVENTS
# ============================================================

for split in ["validation", "test"]:

    frame = predictions.loc[
        predictions["Split"].eq(split)
        & predictions["Actual"].ge(
            thresholds["P90"]
        )
    ].sort_values("target_date")

    if frame.empty:
        continue

    x = np.arange(len(frame))

    plt.figure(figsize=(14, 6))

    plt.plot(
        x,
        frame["Actual"],
        color="black",
        marker="o",
        linewidth=2,
        label="Actual"
    )

    for name in [
        "Random Forest",
        "GARA-Net V2"
    ]:

        plt.plot(
            x,
            frame[name],
            color=COLORS[name],
            marker=".",
            linewidth=1.5,
            label=name
        )

    plt.axhline(
        thresholds["P90"],
        color="red",
        linestyle="--",
        label="Training P90"
    )

    plt.xticks(
        x,
        frame["target_date"]
        .dt.strftime("%d-%b-%y"),
        rotation=90,
        fontsize=8
    )

    plt.ylabel("PM2.5 dataset value")
    plt.title(
        f"High-Pollution Forecasting Events ({split})"
    )

    plt.legend()

    save_figure(
        f"12_high_pollution_events_{split}.png"
    )

# ============================================================
# 30. FIGURES - METEOROLOGICAL ERROR ANALYSIS
# ============================================================

for feature in weather_features:

    frame = weather_performance.loc[
        weather_performance[
            "Weather_Feature"
        ].eq(feature)
    ]

    grouped_bar_plot(
        frame,
        "test",
        "Weather_Group",
        ["Low", "Moderate", "High"],
        "RMSE",
        f"Test RMSE by {feature}",
        f"13_weather_{feature}.png"
    )

# ============================================================
# 31. FIGURES - ERROR AUTOCORRELATION
# ============================================================

for split in ["validation", "test"]:

    plt.figure(figsize=(11, 6))

    for name in MODEL_NAMES:

        frame = acf.loc[
            acf["Split"].eq(split)
            & acf["Model"].eq(name)
        ]

        plt.plot(
            frame["Calendar_Lag_Days"],
            frame["Error_Autocorrelation"],
            marker=".",
            color=COLORS[name],
            label=name
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Calendar lag (days)")
    plt.ylabel("Residual correlation")
    plt.title(
        f"Calendar-Aware Residual Dependence ({split})"
    )

    plt.legend()

    save_figure(
        f"14_error_autocorrelation_{split}.png"
    )

# ============================================================
# 32. FIGURES - WORST CASES
# ============================================================

for split in ["validation", "test"]:

    frame = gara_worst.loc[
        gara_worst["Split"].eq(split)
    ].sort_values("Error_Rank")

    x = np.arange(len(frame))

    width = 0.25

    plt.figure(figsize=(13, 6))

    plt.bar(
        x - width,
        frame["Actual"],
        width,
        color="#334155",
        label="Actual"
    )

    plt.bar(
        x,
        frame["Random Forest"],
        width,
        color="#2563EB",
        label="Random Forest"
    )

    plt.bar(
        x + width,
        frame["Predicted"],
        width,
        color="#059669",
        label="GARA-Net V2"
    )

    plt.xticks(
        x,
        frame["target_date"]
        .dt.strftime("%d-%b-%y"),
        rotation=35
    )

    plt.ylabel("PM2.5 dataset value")
    plt.title(
        f"GARA-Net V2: Ten Largest Errors ({split})"
    )

    plt.legend()

    save_figure(
        f"15_GARA_worst_cases_{split}.png"
    )

# ============================================================
# 33. FIGURES - ERROR CONCENTRATION
# ============================================================

for split in ["validation", "test"]:

    plt.figure(figsize=(10, 6))

    for name in MODEL_NAMES:

        frame = errors.loc[
            errors["Split"].eq(split)
            & errors["Model"].eq(name)
        ].sort_values(
            "Squared_Error",
            ascending=False
        )

        squared = frame[
            "Squared_Error"
        ].to_numpy()

        cumulative = (
            100 * np.cumsum(squared)
            / squared.sum()
        )

        fraction = (
            100
            * np.arange(1, len(frame) + 1)
            / len(frame)
        )

        plt.plot(
            np.r_[0, fraction],
            np.r_[0, cumulative],
            color=COLORS[name],
            label=name
        )

    plt.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="black",
        label="Uniform error contribution"
    )

    plt.xlabel("Largest-error forecasts (%)")
    plt.ylabel("Cumulative squared error (%)")
    plt.title(
        f"Concentration of Forecasting Error ({split})"
    )

    plt.legend()

    save_figure(
        f"16_squared_error_concentration_{split}.png"
    )

# ============================================================
# 34. FIGURES - DIRECTIONAL ACCURACY
# ============================================================

for split in ["validation", "test"]:

    frame = direction.loc[
        direction["Split"].eq(split)
    ].set_index("Model").reindex(
        MODEL_NAMES
    )

    ax = frame[[
        "Rising_Event_Recall",
        "Falling_Event_Recall"
    ]].plot(
        kind="bar",
        figsize=(11, 6),
        color=[
            "#DC2626",
            "#2563EB"
        ]
    )

    ax.set_ylabel("Direction recall (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 105)

    ax.set_title(
        f"Pollution Direction Prediction ({split})"
    )

    plt.xticks(rotation=15)

    plt.legend([
        "Rising pollution",
        "Falling pollution"
    ])

    save_figure(
        f"17_directional_accuracy_{split}.png"
    )

# ============================================================
# 35. FIGURES - ERROR CORRELATION HEATMAP
# ============================================================

for split in ["validation", "test"]:

    frame = correlations.loc[
        correlations["Split"].eq(split)
        & correlations["Model"].eq("GARA-Net V2")
    ]

    pivot = frame.pivot(
        index="Feature",
        columns="Error_Type",
        values="Spearman_Rho"
    )

    pivot = pivot.reindex(
        correlation_features
    )

    fig, ax = plt.subplots(
        figsize=(8, 9)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(pivot.columns)),
        labels=pivot.columns
    )

    ax.set_yticks(
        np.arange(len(pivot.index)),
        labels=pivot.index
    )

    for i in range(len(pivot.index)):

        for j in range(len(pivot.columns)):

            value = pivot.iloc[i, j]

            label = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation"
    )

    ax.set_title(
        f"GARA Error-Context Relationships ({split})"
    )

    save_figure(
        f"18_error_context_heatmap_{split}.png"
    )

# ============================================================
# 36. FIGURES - GARA VERSUS RF
# ============================================================

for split in ["validation", "test"]:

    frame = paired.loc[
        paired["Split"].eq(split)
    ].sort_values("target_date")

    cumulative = frame[
        "Squared_Error_Improvement"
    ].cumsum()

    plt.figure(figsize=(13, 6))

    plt.plot(
        frame["target_date"],
        cumulative,
        color="#059669",
        linewidth=2
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.fill_between(
        frame["target_date"],
        cumulative,
        0,
        where=cumulative >= 0,
        color="#059669",
        alpha=0.15
    )

    plt.fill_between(
        frame["target_date"],
        cumulative,
        0,
        where=cumulative < 0,
        color="#DC2626",
        alpha=0.15
    )

    plt.ylabel(
        "Cumulative RF squared error minus GARA"
    )

    plt.title(
        f"Cumulative GARA Advantage over RF ({split})"
    )

    save_figure(
        f"19_cumulative_GARA_RF_advantage_{split}.png"
    )

# ============================================================
# 37. FINAL SCIENTIFIC ASSESSMENT
# ============================================================

gara_test = overall.loc[
    overall["Split"].eq("test")
    & overall["Model"].eq("GARA-Net V2")
].iloc[0]

gara_val = overall.loc[
    overall["Split"].eq("validation")
    & overall["Model"].eq("GARA-Net V2")
].iloc[0]

rf_test = overall.loc[
    overall["Split"].eq("test")
    & overall["Model"].eq("Random Forest")
].iloc[0]

rf_val = overall.loc[
    overall["Split"].eq("validation")
    & overall["Model"].eq("Random Forest")
].iloc[0]

persistence_test = overall.loc[
    overall["Split"].eq("test")
    & overall["Model"].eq("Persistence")
].iloc[0]

gara_test_seasons = seasonal.loc[
    seasonal["Split"].eq("test")
    & seasonal["Model"].eq("GARA-Net V2")
]

hardest_season = gara_test_seasons.loc[
    gara_test_seasons["RMSE"].idxmax()
]

easiest_season = gara_test_seasons.loc[
    gara_test_seasons["RMSE"].idxmin()
]

gara_test_direction = direction.loc[
    direction["Split"].eq("test")
    & direction["Model"].eq("GARA-Net V2")
].iloc[0]

gara_test_peaks = peak_performance.loc[
    peak_performance["Split"].eq("test")
    & peak_performance["Model"].eq("GARA-Net V2")
    & peak_performance["Threshold_Name"].eq("P90")
].iloc[0]

gara_test_concentration = concentration.loc[
    concentration["Split"].eq("test")
    & concentration["Model"].eq("GARA-Net V2")
    & concentration[
        "Top_Fraction_Percent"
    ].eq(10)
].iloc[0]

gara_test_calibration = calibration.loc[
    calibration["Split"].eq("test")
    & calibration["Model"].eq("GARA-Net V2")
].iloc[0]

worst_test = gara_worst.loc[
    gara_worst["Split"].eq("test")
].sort_values(
    "Error_Rank"
).iloc[0]

assessment = pd.DataFrame([
    {
        "Research_Aspect": "Forecast accuracy",

        "Evidence":
            f"Validation RMSE {gara_val['RMSE']:.4f}; "
            f"test RMSE {gara_test['RMSE']:.4f}",

        "Interpretation":
            "Competitive accuracy among five primary models"
    },

    {
        "Research_Aspect": "Improvement over RF",

        "Evidence":
            f"Validation improvement "
            f"{100*(rf_val['RMSE']-gara_val['RMSE'])/rf_val['RMSE']:.4f}%; "
            f"test improvement "
            f"{100*(rf_test['RMSE']-gara_test['RMSE'])/rf_test['RMSE']:.4f}%",

        "Interpretation":
            "Validation gain is larger than test gain"
    },

    {
        "Research_Aspect": "Improvement over persistence",

        "Evidence":
            f"{100*(persistence_test['RMSE']-gara_test['RMSE'])/persistence_test['RMSE']:.4f}% "
            "test RMSE reduction",

        "Interpretation":
            "Substantial numerical forecasting skill"
    },

    {
        "Research_Aspect": "Systematic bias",

        "Evidence":
            f"Test mean bias {gara_test['MBE']:.4f}",

        "Interpretation":
            "Aggregate bias may conceal subgroup bias"
    },

    {
        "Research_Aspect": "Seasonal difficulty",

        "Evidence":
            f"Highest test RMSE: "
            f"{hardest_season['Season']} "
            f"({hardest_season['RMSE']:.4f}); "
            f"lowest: {easiest_season['Season']} "
            f"({easiest_season['RMSE']:.4f})",

        "Interpretation":
            "Forecast difficulty varies by season"
    },

    {
        "Research_Aspect": "Extreme pollution",

        "Evidence":
            f"Detected {gara_test_peaks['Detected_Events']} "
            f"of {gara_test_peaks['Actual_Peak_Events']} "
            "test P90 events at the raw event threshold",

        "Interpretation":
            "Forecast-based warning thresholds require calibration"
    },

    {
        "Research_Aspect": "Prediction variability",

        "Evidence":
            f"Predicted/actual SD ratio "
            f"{gara_test_calibration['Predicted_to_Actual_SD_Ratio']:.4f}",

        "Interpretation":
            "Compare forecast amplitude with observed variability"
    },

    {
        "Research_Aspect": "Error concentration",

        "Evidence":
            f"Largest 10% of test errors contribute "
            f"{gara_test_concentration['Squared_Error_Share_Percent']:.2f}% "
            "of total squared error",

        "Interpretation":
            "Quantifies influence of difficult forecast episodes"
    },

    {
        "Research_Aspect": "Worst forecast",

        "Evidence":
            f"{worst_test['target_date'].date()}: "
            f"actual {worst_test['Actual']:.4f}, "
            f"predicted {worst_test['Predicted']:.4f}",

        "Interpretation":
            "Investigate missed extremes and sudden changes"
    },

    {
        "Research_Aspect": "Directional prediction",

        "Evidence":
            f"Nonzero-change directional accuracy "
            f"{gara_test_direction['Nonzero_Change_Direction_Accuracy']:.2f}%",

        "Interpretation":
            "Evaluated only with genuine origin observations"
    }
])

save_table(
    assessment,
    "29_final_scientific_assessment.csv"
)

# ============================================================
# 38. INTEGRITY CHECKS
# ============================================================

checks = []


def check(name, condition):

    checks.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL"
    })


check(
    "Correct validation sample count",
    predictions["Split"].eq("validation").sum()
    == 304
)

check(
    "Correct test sample count",
    predictions["Split"].eq("test").sum()
    == 230
)

check(
    "Correct long-form prediction count",
    len(errors) == 2670
)

check(
    "All five primary models included",
    set(errors["Model"]) == set(MODEL_NAMES)
)

check(
    "All target values genuine",
    np.allclose(
        predictions["Actual"],
        genuine_targets,
        atol=1e-8,
        rtol=0
    )
)

check(
    "One-day forecasting horizon retained",
    (
        predictions["target_date"]
        - predictions["date"]
    ).dt.days.eq(1).all()
)

check(
    "All pollution groups assigned",
    predictions["Pollution_Group"]
    .notna().all()
)

check(
    "All seasonal groups assigned",
    predictions["Season"].notna().all()
)

check(
    "Finite forecasting errors",
    np.isfinite(
        errors["Error"]
    ).all()
)

check(
    "Squared error definition correct",
    np.allclose(
        errors["Squared_Error"],
        errors["Error"]**2
    )
)

check(
    "Missing origins excluded from change analysis",
    change_errors[
        "Origin_Observed_PM25"
    ].notna().all()
)

check(
    "Correct GARA validation RMSE",
    abs(gara_val["RMSE"] - 17.75762)
    < 0.005
)

check(
    "Correct GARA test RMSE",
    abs(gara_test["RMSE"] - 19.29492)
    < 0.005
)

check(
    "Correct RF test RMSE",
    abs(rf_test["RMSE"] - 19.32801)
    < 0.005
)

check(
    "Correct persistence test RMSE",
    abs(
        persistence_test["RMSE"] - 23.80032
    ) < 0.005
)

check(
    "All pairwise comparisons accounted for",
    len(paired) == 534
    and paired["Winner"].notna().all()
)

check(
    "Calendar-aware autocorrelation generated",
    len(acf) == 300
)

check(
    "Worst-case forecasts generated",
    len(worst_cases) == 100
)

check(
    "Previous evidence files available",
    evidence_inventory["Available"].all()
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "30_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all(), (
    "Review failed integrity checks."
)

# ============================================================
# 39. PRINT FINAL RESULTS
# ============================================================

print("\n--- RESIDUAL DISTRIBUTION ---")

print(
    distribution.round(4).to_string(index=False)
)

print("\n--- GARA ERROR TOLERANCE COVERAGE ---")

print(
    coverage.loc[
        coverage["Model"].eq("GARA-Net V2")
    ].round(4).to_string(index=False)
)

print("\n--- GARA RAPID CHANGE PERFORMANCE ---")

print(
    change_performance.loc[
        change_performance["Model"]
        .eq("GARA-Net V2"),
        [
            "Split",
            "Change_Group",
            "Samples",
            "MAE",
            "RMSE",
            "MBE"
        ]
    ].round(4).to_string(index=False)
)

print("\n--- GARA SEASONAL PERFORMANCE ---")

print(
    seasonal.loc[
        seasonal["Model"].eq("GARA-Net V2"),
        [
            "Split",
            "Season",
            "Samples",
            "MAE",
            "RMSE",
            "MBE"
        ]
    ].round(4).to_string(index=False)
)

print("\n--- GARA WEATHER PERFORMANCE ---")

print(
    weather_performance.loc[
        weather_performance["Model"]
        .eq("GARA-Net V2")
        & weather_performance["Split"].eq("test"),
        [
            "Weather_Feature",
            "Weather_Group",
            "Samples",
            "RMSE",
            "MBE"
        ]
    ].round(4).to_string(index=False)
)

print("\n--- GARA ERROR CONTEXT CORRELATIONS ---")

print(
    correlations.loc[
        correlations["Model"].eq("GARA-Net V2")
        & correlations["Split"].eq("test")
    ].round(4).to_string(index=False)
)

print("\n--- GARA RESIDUAL AUTOCORRELATION ---")

print(
    acf.loc[
        acf["Model"].eq("GARA-Net V2")
        & acf["Calendar_Lag_Days"].isin(
            [1, 3, 7, 14, 30]
        )
    ].round(4).to_string(index=False)
)

print("\n--- ERROR CONCENTRATION ---")

print(
    concentration.loc[
        concentration["Split"].eq("test")
    ].round(4).to_string(index=False)
)

print("\n--- PREDICTION COMPRESSION ---")

print(
    calibration.round(4).to_string(index=False)
)

print("\n--- GARA VS RF TEST SUBGROUP COMPARISON ---")

print(
    subgroup_comparison.loc[
        subgroup_comparison["Split"].eq("test")
    ].round(4).to_string(index=False)
)

print("\n--- FINAL SCIENTIFIC ASSESSMENT ---")

for _, row in assessment.iterrows():

    print("\n", row["Research_Aspect"])

    print("Evidence:", row["Evidence"])

    print("Interpretation:", row["Interpretation"])

# ============================================================
# 40. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{
    "Forecast_Horizon_Days": 1,

    "Models_Evaluated": len(MODEL_NAMES),

    "Validation_Samples": 304,

    "Test_Samples": 230,

    "Individual_Model_Errors": len(errors),

    "Training_Rapid_Change_Threshold":
        rapid_threshold,

    "Training_P90_Pollution":
        thresholds["P90"],

    "Training_P95_Pollution":
        thresholds["P95"],

    "GARA_Validation_RMSE":
        gara_val["RMSE"],

    "GARA_Test_RMSE":
        gara_test["RMSE"],

    "GARA_Test_MAE":
        gara_test["MAE"],

    "GARA_Test_MBE":
        gara_test["MBE"],

    "GARA_Test_P95_Absolute_Error":
        gara_test["P95_Absolute_Error"],

    "GARA_Test_Maximum_Absolute_Error":
        gara_test["Maximum_Absolute_Error"],

    "GARA_Test_Directional_Accuracy":
        gara_test_direction[
            "Nonzero_Change_Direction_Accuracy"
        ],

    "GARA_Test_P90_Peak_Recall":
        gara_test_peaks[
            "Raw_Threshold_Recall_Percent"
        ],

    "GARA_Test_Top10_Percent_Error_Share":
        gara_test_concentration[
            "Squared_Error_Share_Percent"
        ],

    "GARA_Test_Prediction_SD_Ratio":
        gara_test_calibration[
            "Predicted_to_Actual_SD_Ratio"
        ],

    "Hardest_Test_Season":
        hardest_season["Season"],

    "Hardest_Season_RMSE":
        hardest_season["RMSE"],

    "Worst_Forecast_Date":
        worst_test["target_date"],

    "Integrity_Checks_Passed":
        int(
            integrity["Status"]
            .eq("PASS")
            .sum()
        ),

    "Integrity_Checks_Total":
        len(integrity),

    "Figures_Available":
        len(list(FIGURES.glob("*.png"))),

    "Models_Retrained": False,

    "Architecture_Changed": False,

    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "31_final_error_analysis_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 11E COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print("\nTables:", TABLES)
print("Figures:", FIGURES)

print("\nSCIENTIFIC LIMITATIONS:")

print(
    "1. Pollution categories are empirical "
    "training quantiles, not regulatory limits."
)

print(
    "2. Rapid-change analysis uses genuine "
    "consecutive observations only."
)

print(
    "3. Weather subgroup relationships are "
    "descriptive, not causal."
)

print(
    "4. Small subgroups may produce "
    "unstable performance estimates."
)

print(
    "5. Raw peak recall is distinct from "
    "cost-optimized warning recall."
)

print(
    "6. Jarque-Bera p-values are descriptive "
    "because residuals may be dependent."
)

print(
    "7. Worst-case forecasts are selected "
    "retrospectively."
)

print(
    "8. Actual-value error correlations can "
    "partly reflect mathematical coupling."
)

print(
    "9. Test results have been previously "
    "inspected during model development."
)

print(
    "10. Prospective external validation "
    "is required for deployment."
)

print(
    "11. No new models or forecasting "
    "corrections were fitted."
)

print("\nEXPERIMENTAL PIPELINE COMPLETE.")
