
# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 03: Data Preprocessing and Missing-Data Imputation
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from collections import defaultdict

# ------------------------------------------------------------
# 1. Define project paths
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

DATA_PATH = ROOT / "Karachi_Feature_Engineered_Dataset.csv"

OUTPUT = ROOT / "Karachi_CEP_Results"

FIGURES = OUTPUT / "figures" / "Preprocessing"
TABLES = OUTPUT / "tables" / "Preprocessing"
PROCESSED = OUTPUT / "processed_data"

for folder in [FIGURES, TABLES, PROCESSED]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
REPETITIONS = 5

GAP_LENGTHS = [1, 3, 7, 14, 30, 63]

METHODS = [
    "Forward Fill",
    "Historical Mean",
    "Historical Median",
    "Rolling Mean",
    "Seasonal Median",
    "Adaptive Imputation"
]

# ------------------------------------------------------------
# 2. Load original dataset
# ------------------------------------------------------------

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 03 - DATA PREPROCESSING AND IMPUTATION")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y"
)

df = df.sort_values("date").reset_index(drop=True)

df["split"] = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"val": "validation"})
)

print("\nOriginal dataset shape:", df.shape)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

# ------------------------------------------------------------
# 3. Retain original variables
# ------------------------------------------------------------

weather_columns = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR",
    "PS",
    "T2MDEW",
    "QV2M"
]

required_columns = [
    "date",
    "pm25",
    "split"
] + weather_columns

raw = df[required_columns].copy()

# Existing engineered features will be reconstructed
# independently during Stage 4.

numeric_columns = ["pm25"] + weather_columns

for column in numeric_columns:

    raw[column] = pd.to_numeric(
        raw[column],
        errors="coerce"
    )

    raw[column] = raw[column].replace(
        [np.inf, -np.inf, -999, -9999],
        np.nan
    )

# Negative particulate concentrations are invalid.
raw.loc[raw["pm25"] < 0, "pm25"] = np.nan

# ------------------------------------------------------------
# 4. Preserve chronological dataset boundaries
# ------------------------------------------------------------

train_end = raw.loc[
    raw["split"] == "train", "date"
].max()

validation_end = raw.loc[
    raw["split"] == "validation", "date"
].max()

if pd.isna(train_end) or pd.isna(validation_end):
    raise ValueError(
        "Training or validation partition not found."
    )

if not train_end < validation_end:
    raise ValueError("Invalid chronological boundaries.")

print("\n--- CHRONOLOGICAL BOUNDARIES ---")

print("Training end:", train_end.date())
print("Validation end:", validation_end.date())

# ------------------------------------------------------------
# 5. Reconstruct complete daily timeline
# ------------------------------------------------------------

daily = raw.set_index("date").asfreq("D")

daily.index.name = "date"

daily["split"] = np.select(
    [
        daily.index <= train_end,
        daily.index <= validation_end
    ],
    [
        "train",
        "validation"
    ],
    default="test"
)

# Preserve genuine observations separately.

daily = daily.rename(
    columns={"pm25": "pm25_observed"}
)

daily["pm25_missing"] = (
    daily["pm25_observed"].isna().astype(int)
)

print("\n--- DAILY TIMELINE RECONSTRUCTION ---")

print("Expected calendar days:", len(daily))

print(
    "Observed PM2.5 values:",
    daily["pm25_observed"].notna().sum()
)

print(
    "Missing PM2.5 values:",
    daily["pm25_missing"].sum()
)

# ------------------------------------------------------------
# 6. Calculate missing-data gap age
# ------------------------------------------------------------

def calculate_gap_age(series):

    ages = []
    age = 0

    for value in series:

        if pd.isna(value):
            age += 1
        else:
            age = 0

        ages.append(age)

    return pd.Series(
        ages,
        index=series.index,
        dtype=int
    )


daily["gap_age"] = calculate_gap_age(
    daily["pm25_observed"]
)

# ------------------------------------------------------------
# 7. Define causal imputation methods
# ------------------------------------------------------------

def causal_imputation(series, method):

    values = series.to_numpy(dtype=float)
    dates = series.index

    output = values.copy()

    history = []
    monthly_history = defaultdict(list)

    last_observed = np.nan
    gap_age = 0

    for i, value in enumerate(values):

        month = dates[i].month

        # Genuine observations are retained unchanged.

        if np.isfinite(value):

            history.append(value)
            monthly_history[month].append(value)

            last_observed = value
            gap_age = 0

            output[i] = value

            continue

        gap_age += 1

        # No future values are used.

        if not history:

            output[i] = np.nan
            continue

        historical_mean = np.mean(history)
        historical_median = np.median(history)

        # Use only genuinely observed values from
        # the preceding seven calendar days.

        recent = values[max(0, i - 7):i]
        recent = recent[np.isfinite(recent)]

        if len(recent) > 0:

            rolling_mean = np.mean(recent)

        else:

            rolling_mean = historical_median

        # Historical observations from the same month.

        seasonal_values = monthly_history[month]

        if len(seasonal_values) >= 5:

            seasonal_median = np.median(
                seasonal_values
            )

        else:

            seasonal_median = historical_median

        if method == "Forward Fill":

            estimate = last_observed

        elif method == "Historical Mean":

            estimate = historical_mean

        elif method == "Historical Median":

            estimate = historical_median

        elif method == "Rolling Mean":

            estimate = rolling_mean

        elif method == "Seasonal Median":

            estimate = seasonal_median

        elif method == "Adaptive Imputation":

            # Short gaps: prioritize recent observation.
            # Long gaps: prioritize seasonal information.

            weight = np.exp(
                -(gap_age - 1) / 7
            )

            estimate = (
                weight * last_observed
                + (1 - weight) * seasonal_median
            )

        else:

            raise ValueError(
                f"Unknown method: {method}"
            )

        output[i] = estimate

    return pd.Series(
        output,
        index=series.index,
        name=series.name
    )

# ------------------------------------------------------------
# 8. Extract training series
# ------------------------------------------------------------

train_series = daily.loc[
    daily["split"] == "train",
    "pm25_observed"
].copy()

print("\n--- IMPUTATION EXPERIMENT DATA ---")

print("Training calendar days:", len(train_series))

print(
    "Training observed values:",
    train_series.notna().sum()
)

print(
    "Training missing values:",
    train_series.isna().sum()
)

# ------------------------------------------------------------
# 9. Identify valid artificial gap locations
# ------------------------------------------------------------

def valid_gap_starts(series, gap_length):

    observed = series.notna().to_numpy()

    candidates = []

    # Retain at least 90 days of historical context
    # before introducing artificial missing values.

    minimum_history = 90

    for start in range(
        minimum_history,
        len(series) - gap_length + 1
    ):

        end = start + gap_length

        if (
            observed[start:end].all()
            and observed[start - 1]
        ):

            candidates.append(start)

    return np.array(candidates, dtype=int)

# ------------------------------------------------------------
# 10. Performance evaluation function
# ------------------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Non-finite imputation prediction."
        )

    errors = predicted - actual

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    bias = np.mean(errors)

    return mae, rmse, bias

# ------------------------------------------------------------
# 11. Conduct artificial missing-data experiments
# ------------------------------------------------------------

print("\n--- ARTIFICIAL MISSING-DATA EXPERIMENTS ---")

rng = np.random.default_rng(SEED)

experiment_results = []
experiment_locations = []

example_data = None

for gap_length in GAP_LENGTHS:

    candidates = valid_gap_starts(
        train_series,
        gap_length
    )

    if len(candidates) == 0:

        print(
            f"No suitable observed block for "
            f"{gap_length}-day gaps."
        )

        continue

    repetitions = min(
        REPETITIONS,
        len(candidates)
    )

    selected_starts = rng.choice(
        candidates,
        size=repetitions,
        replace=False
    )

    print(
        f"\nTesting {gap_length}-day gaps "
        f"({repetitions} repetitions)"
    )

    for repetition, start in enumerate(
        selected_starts,
        start=1
    ):

        end = start + gap_length

        actual = train_series.iloc[
            start:end
        ].copy()

        corrupted = train_series.copy()

        corrupted.iloc[start:end] = np.nan

        experiment_locations.append({
            "Gap_Length": gap_length,
            "Repetition": repetition,
            "Start_Date": actual.index[0],
            "End_Date": actual.index[-1]
        })

        example_predictions = {}

        # Every method receives the same artificial gap.

        for method in METHODS:

            reconstructed = causal_imputation(
                corrupted,
                method
            )

            predicted = reconstructed.iloc[
                start:end
            ]

            mae, rmse, bias = calculate_metrics(
                actual,
                predicted
            )

            experiment_results.append({
                "Method": method,
                "Gap_Length": gap_length,
                "Repetition": repetition,
                "MAE": mae,
                "RMSE": rmse,
                "Bias": bias,
                "Evaluated_Points": gap_length
            })

            example_predictions[method] = (
                predicted.to_numpy()
            )

        if gap_length == 14 and repetition == 1:

            example_data = pd.DataFrame({
                "Actual": actual.to_numpy(),
                **example_predictions
            }, index=actual.index)

        print(
            f"  Repetition {repetition} completed"
        )

# ------------------------------------------------------------
# 12. Save detailed experimental results
# ------------------------------------------------------------

results = pd.DataFrame(experiment_results)

if results.empty:
    raise ValueError(
        "No valid imputation experiments completed."
    )

results.to_csv(
    TABLES / "01_imputation_experiments.csv",
    index=False
)

pd.DataFrame(experiment_locations).to_csv(
    TABLES / "02_experiment_locations.csv",
    index=False
)

# ------------------------------------------------------------
# 13. Compare methods by gap length
# ------------------------------------------------------------

gap_summary = results.groupby(
    ["Method", "Gap_Length"]
).agg(
    Mean_MAE=("MAE", "mean"),
    Mean_RMSE=("RMSE", "mean"),
    RMSE_Std=("RMSE", "std"),
    Mean_Bias=("Bias", "mean"),
    Repetitions=("RMSE", "count")
).reset_index()

gap_summary.to_csv(
    TABLES / "03_gapwise_comparison.csv",
    index=False
)

# Equal weighting of tested gap-length categories.

ranking = gap_summary.groupby("Method").agg(
    Mean_MAE=("Mean_MAE", "mean"),
    Mean_RMSE=("Mean_RMSE", "mean"),
    Mean_Bias=("Mean_Bias", "mean")
).sort_values("Mean_RMSE")

ranking.insert(
    0,
    "Rank",
    range(1, len(ranking) + 1)
)

ranking.to_csv(
    TABLES / "04_imputation_method_ranking.csv"
)

print("\n--- OVERALL IMPUTATION COMPARISON ---")

print(ranking.round(4).to_string())

best_method = ranking.index[0]

print("\nSelected imputation method:", best_method)

print(
    "Mean reconstruction MAE:",
    round(ranking.loc[best_method, "Mean_MAE"], 4)
)

print(
    "Mean reconstruction RMSE:",
    round(ranking.loc[best_method, "Mean_RMSE"], 4)
)

# ------------------------------------------------------------
# 14. Apply selected PM2.5 imputation method
# ------------------------------------------------------------

daily["pm25_imputed"] = causal_imputation(
    daily["pm25_observed"],
    best_method
)

daily["imputation_method"] = np.where(
    daily["pm25_missing"] == 0,
    "Observed",
    best_method
)

daily.loc[
    daily["pm25_imputed"].isna(),
    "imputation_method"
] = "Unavailable"

# Verify genuine observations remain unchanged.

observed_mask = daily["pm25_observed"].notna()

assert np.allclose(
    daily.loc[observed_mask, "pm25_observed"],
    daily.loc[observed_mask, "pm25_imputed"]
)

# ------------------------------------------------------------
# 15. Meteorological missing-data treatment
# ------------------------------------------------------------

weather_summary = []

for column in weather_columns:

    original = daily[column].copy()

    missing_before = original.isna().sum()

    daily[f"{column}_missing"] = (
        original.isna().astype(int)
    )

    if column == "WD10M":

        # Wind direction is circular.
        # Impute sine and cosine separately.

        radians = np.deg2rad(original)

        sin_values = pd.Series(
            np.sin(radians),
            index=daily.index
        )

        cos_values = pd.Series(
            np.cos(radians),
            index=daily.index
        )

        sin_filled = causal_imputation(
            sin_values,
            "Seasonal Median"
        )

        cos_filled = causal_imputation(
            cos_values,
            "Seasonal Median"
        )

        filled = (
            np.rad2deg(
                np.arctan2(
                    sin_filled,
                    cos_filled
                )
            ) + 360
        ) % 360

        daily[column] = original.where(
            original.notna(),
            filled
        )

    else:

        daily[column] = causal_imputation(
            original,
            "Seasonal Median"
        )

    missing_after = daily[column].isna().sum()

    weather_summary.append({
        "Variable": column,
        "Missing_Before": missing_before,
        "Missing_After": missing_after,
        "Values_Imputed": (
            missing_before - missing_after
        )
    })

weather_summary = pd.DataFrame(weather_summary)

weather_summary.to_csv(
    TABLES / "05_weather_imputation_summary.csv",
    index=False
)

print("\n--- METEOROLOGICAL IMPUTATION ---")

print(weather_summary.to_string(index=False))

# ------------------------------------------------------------
# 16. Preserve original ground-truth target
# ------------------------------------------------------------

# The target remains missing on genuinely missing days.
# Stage 4 will create future targets for 1, 3 and 7 days.

daily["target"] = daily["pm25_observed"]

daily["target_available"] = (
    daily["target"].notna().astype(int)
)

# ------------------------------------------------------------
# 17. Final missing-value summary
# ------------------------------------------------------------

missing_summary = pd.DataFrame({
    "Column": daily.columns,
    "Missing_Values": daily.isna().sum().values,
    "Missing_Percentage": (
        daily.isna().mean().values * 100
    )
})

missing_summary.to_csv(
    TABLES / "06_final_missing_values.csv",
    index=False
)

print("\n--- FINAL MISSING-VALUE SUMMARY ---")

print(
    missing_summary.round(3).to_string(index=False)
)

# ------------------------------------------------------------
# 18. Dataset split summary
# ------------------------------------------------------------

split_summary = daily.groupby("split").agg(
    Calendar_Days=("pm25_missing", "size"),
    Observed_Targets=("target_available", "sum"),
    Missing_Targets=("pm25_missing", "sum")
)

split_summary = split_summary.reindex(
    ["train", "validation", "test"]
)

split_summary["Availability_Percentage"] = (
    split_summary["Observed_Targets"]
    / split_summary["Calendar_Days"]
    * 100
)

split_summary.to_csv(
    TABLES / "07_processed_dataset_splits.csv"
)

print("\n--- PROCESSED DATASET SPLITS ---")

print(split_summary.round(2))

# ------------------------------------------------------------
# 19. Visualization configuration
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
# 20. Figure 1 - Overall MAE comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

mae_ranking = ranking.sort_values("Mean_MAE")

bars = plt.barh(
    mae_ranking.index,
    mae_ranking["Mean_MAE"],
    color="#1565C0"
)

plt.bar_label(bars, fmt="%.2f", padding=4)

plt.xlabel("Mean Absolute Error")
plt.title("Imputation Methods - MAE Comparison")

plt.xlim(
    0,
    mae_ranking["Mean_MAE"].max() * 1.2
)

save_figure("01_imputation_mae_comparison.png")

# ------------------------------------------------------------
# 21. Figure 2 - Overall RMSE comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

colors = [
    "#00897B" if method == best_method
    else "#78909C"
    for method in ranking.index
]

bars = plt.barh(
    ranking.index,
    ranking["Mean_RMSE"],
    color=colors
)

plt.bar_label(bars, fmt="%.2f", padding=4)

plt.xlabel("Root Mean Squared Error")
plt.title("Imputation Methods - RMSE Comparison")

plt.xlim(
    0,
    ranking["Mean_RMSE"].max() * 1.2
)

save_figure("02_imputation_rmse_comparison.png")

# ------------------------------------------------------------
# 22. Figure 3 - Gap length versus RMSE
# ------------------------------------------------------------

plt.figure(figsize=(12, 7))

for method in METHODS:

    subset = gap_summary[
        gap_summary["Method"] == method
    ].sort_values("Gap_Length")

    plt.plot(
        subset["Gap_Length"],
        subset["Mean_RMSE"],
        marker="o",
        linewidth=2,
        label=method
    )

plt.xticks(
    sorted(gap_summary["Gap_Length"].unique())
)

plt.xlabel("Missing-data gap length (days)")
plt.ylabel("Mean RMSE")

plt.title(
    "Impact of Missing-Data Gap Length "
    "on Imputation Accuracy"
)

plt.legend()

save_figure("03_gap_length_vs_rmse.png")

# ------------------------------------------------------------
# 23. Figure 4 - Imputation performance heatmap
# ------------------------------------------------------------

heatmap_data = gap_summary.pivot(
    index="Method",
    columns="Gap_Length",
    values="Mean_RMSE"
)

plt.figure(figsize=(11, 7))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn_r",
    linewidths=0.5,
    cbar_kws={"label": "Mean RMSE"}
)

plt.title("Imputation Performance across Gap Lengths")
plt.xlabel("Missing-data gap length (days)")
plt.ylabel("Imputation method")

save_figure("04_imputation_heatmap.png")

# ------------------------------------------------------------
# 24. Figure 5 - Experimental error variability
# ------------------------------------------------------------

plt.figure(figsize=(12, 7))

sns.boxplot(
    data=results,
    x="Method",
    y="RMSE",
    color="#64B5F6"
)

plt.xticks(rotation=25, ha="right")

plt.title("Variability of Imputation Reconstruction Errors")
plt.xlabel("Imputation method")
plt.ylabel("RMSE")

save_figure("05_imputation_error_variability.png")

# ------------------------------------------------------------
# 25. Figure 6 - Example artificial gap reconstruction
# ------------------------------------------------------------

if example_data is not None:

    plt.figure(figsize=(13, 6))

    plt.plot(
        example_data.index,
        example_data["Actual"],
        color="black",
        marker="o",
        linewidth=3,
        label="Actual observations"
    )

    for method in METHODS:

        plt.plot(
            example_data.index,
            example_data[method],
            linestyle="--",
            linewidth=1.5,
            label=method
        )

    plt.title("Reconstruction of an Artificial 14-Day Gap")
    plt.xlabel("Date")
    plt.ylabel("PM2.5 (source units)")
    plt.legend()
    plt.xticks(rotation=30)

    save_figure("06_artificial_gap_reconstruction.png")

# ------------------------------------------------------------
# 26. Figure 7 - Complete reconstructed time series
# ------------------------------------------------------------

plt.figure(figsize=(16, 6))

plt.plot(
    daily.index,
    daily["pm25_imputed"],
    color="#EF6C00",
    linewidth=0.9,
    label="Reconstructed series"
)

plt.plot(
    daily.index,
    daily["pm25_observed"],
    color="#1565C0",
    linewidth=0.9,
    label="Genuine observations"
)

imputed_mask = (
    daily["pm25_missing"].eq(1)
    & daily["pm25_imputed"].notna()
)

plt.scatter(
    daily.index[imputed_mask],
    daily.loc[imputed_mask, "pm25_imputed"],
    color="#EF6C00",
    s=9,
    label="Imputed values"
)

plt.title(
    f"Reconstructed PM2.5 Time Series - {best_method}"
)

plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("07_reconstructed_pm25_series.png")

# ------------------------------------------------------------
# 27. Figure 8 - Longest real missing-data gap
# ------------------------------------------------------------

if daily["gap_age"].max() > 0:

    gap_end = daily["gap_age"].idxmax()

    longest_gap = int(
        daily["gap_age"].max()
    )

    gap_start = gap_end - pd.Timedelta(
        days=longest_gap - 1
    )

    window = daily.loc[
        gap_start - pd.Timedelta(days=20):
        gap_end + pd.Timedelta(days=20)
    ]

    plt.figure(figsize=(13, 6))

    plt.plot(
        window.index,
        window["pm25_imputed"],
        color="#EF6C00",
        linewidth=2,
        label="Reconstructed values"
    )

    plt.plot(
        window.index,
        window["pm25_observed"],
        color="#1565C0",
        marker="o",
        markersize=3,
        label="Observed values"
    )

    plt.axvspan(
        gap_start,
        gap_end,
        color="orange",
        alpha=0.15,
        label="Missing-data interval"
    )

    plt.title(
        f"Reconstruction of Longest Real Gap "
        f"({longest_gap} days)"
    )

    plt.xlabel("Date")
    plt.ylabel("PM2.5 (source units)")
    plt.legend()

    save_figure("08_longest_gap_reconstruction.png")

# ------------------------------------------------------------
# 28. Figure 9 - Weather missing values before and after
# ------------------------------------------------------------

x = np.arange(len(weather_summary))

plt.figure(figsize=(12, 6))

plt.bar(
    x - 0.2,
    weather_summary["Missing_Before"],
    width=0.4,
    color="#C62828",
    label="Before preprocessing"
)

plt.bar(
    x + 0.2,
    weather_summary["Missing_After"],
    width=0.4,
    color="#00897B",
    label="After preprocessing"
)

plt.xticks(
    x,
    weather_summary["Variable"],
    rotation=30
)

plt.title("Meteorological Missing-Data Treatment")
plt.ylabel("Number of missing values")
plt.legend()

save_figure("09_weather_missing_comparison.png")

# ------------------------------------------------------------
# 29. Figure 10 - Observed and imputed data distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    daily["pm25_observed"].dropna(),
    bins=30,
    stat="density",
    color="#1565C0",
    alpha=0.35,
    label="Observed data"
)

sns.histplot(
    daily.loc[imputed_mask, "pm25_imputed"],
    bins=30,
    stat="density",
    color="#EF6C00",
    alpha=0.35,
    label="Imputed values"
)

plt.title("Observed versus Imputed PM2.5 Distribution")
plt.xlabel("PM2.5 (source units)")
plt.ylabel("Probability density")
plt.legend()

save_figure("10_observed_imputed_distribution.png")

# ------------------------------------------------------------
# 30. Figure 11 - Chronological data availability
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

plt.bar(
    split_summary.index,
    split_summary["Observed_Targets"],
    color="#1565C0",
    label="Observed targets"
)

plt.bar(
    split_summary.index,
    split_summary["Missing_Targets"],
    bottom=split_summary["Observed_Targets"],
    color="#EF6C00",
    label="Missing targets"
)

plt.title("Data Availability after Timeline Reconstruction")
plt.xlabel("Dataset partition")
plt.ylabel("Calendar days")
plt.legend()

save_figure("11_processed_dataset_availability.png")

# ------------------------------------------------------------
# 31. Final integrity checks
# ------------------------------------------------------------

assert daily.index.is_monotonic_increasing

assert not daily.index.duplicated().any()

assert (
    daily.index.to_series().diff().dropna()
    == pd.Timedelta(days=1)
).all()

assert daily["target"].equals(
    daily["pm25_observed"]
)

assert daily.loc[
    daily["pm25_missing"] == 1,
    "target"
].isna().all()

# Verify the selected imputation is causal:
# processing a historical prefix must give the same
# results as processing the complete series.

prefix = daily.loc[
    daily.index <= train_end,
    "pm25_observed"
]

prefix_imputed = causal_imputation(
    prefix,
    best_method
)

assert np.allclose(
    prefix_imputed.to_numpy(),
    daily.loc[
        daily.index <= train_end,
        "pm25_imputed"
    ].to_numpy(),
    equal_nan=True
)

print("\n--- DATA INTEGRITY CHECKS ---")

print("Chronological ordering: PASSED")
print("Continuous daily timeline: PASSED")
print("Duplicate dates check: PASSED")
print("Original target preservation: PASSED")
print("Missing target preservation: PASSED")
print("Training-prefix causality check: PASSED")

# ------------------------------------------------------------
# 32. Save final preprocessed dataset
# ------------------------------------------------------------

PROCESSED_PATH = (
    PROCESSED / "Karachi_Preprocessed_Dataset.csv"
)

daily.to_csv(
    PROCESSED_PATH,
    index=True
)

# ------------------------------------------------------------
# 33. Save preprocessing overview
# ------------------------------------------------------------

overview = pd.DataFrame({
    "Parameter": [
        "Original observations",
        "Reconstructed calendar days",
        "Genuine PM2.5 observations",
        "Original missing PM2.5 values",
        "Successfully imputed PM2.5 values",
        "Remaining missing PM2.5 inputs",
        "Selected imputation method",
        "Selected method mean MAE",
        "Selected method mean RMSE",
        "Total method evaluations",
        "Random seed"
    ],
    "Value": [
        len(df),
        len(daily),
        daily["pm25_observed"].notna().sum(),
        daily["pm25_missing"].sum(),
        imputed_mask.sum(),
        daily["pm25_imputed"].isna().sum(),
        best_method,
        ranking.loc[best_method, "Mean_MAE"],
        ranking.loc[best_method, "Mean_RMSE"],
        len(results),
        SEED
    ]
})

overview.to_csv(
    TABLES / "08_preprocessing_overview.csv",
    index=False
)

# ------------------------------------------------------------
# 34. Completion message
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 03 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOriginal dataset shape:", df.shape)

print(
    "Preprocessed dataset shape:",
    daily.reset_index().shape
)

print("\nSelected imputation method:", best_method)

print(
    "Total experimental evaluations:",
    len(results)
)

print(
    "Missing PM2.5 inputs after imputation:",
    daily["pm25_imputed"].isna().sum()
)

print(
    "Missing genuine targets retained:",
    daily["target"].isna().sum()
)

print("\nFigures generated:", len(generated_figures))
print("Tables generated: 8")

print("\nPreprocessed dataset saved at:")
print(PROCESSED_PATH)

print("\nFigures saved at:")
print(FIGURES)

print("\nTables saved at:")
print(TABLES)

print("\nOriginal dataset remains unchanged.")

print("\nNext stage:")
print("Leakage-free feature engineering")
