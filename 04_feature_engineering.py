
# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 04: Leakage-Free Feature Engineering
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ------------------------------------------------------------
# 1. Define project paths
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

OUTPUT = ROOT / "Karachi_CEP_Results"

DATA_PATH = (
    OUTPUT / "processed_data"
    / "Karachi_Preprocessed_Dataset.csv"
)

FIGURES = OUTPUT / "figures" / "Feature_Engineering"
TABLES = OUTPUT / "tables" / "Feature_Engineering"
PROCESSED = OUTPUT / "processed_data"

for folder in [FIGURES, TABLES, PROCESSED]:
    folder.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 7]

PM25_LAGS = [1, 2, 3, 7, 14, 30]

ROLLING_WINDOWS = [3, 7, 14, 30]

WEATHER_LAGS = [1, 3, 7]

WEATHER_WINDOWS = [3, 7]

# ------------------------------------------------------------
# 2. Load preprocessed dataset
# ------------------------------------------------------------

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 04 - LEAKAGE-FREE FEATURE ENGINEERING")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = (
    df.sort_values("date")
      .set_index("date")
)

print("\nPreprocessed dataset shape:",
      df.reset_index().shape)

# Verify chronological integrity

assert df.index.is_monotonic_increasing
assert not df.index.duplicated().any()

assert (
    df.index.to_series().diff().dropna()
    == pd.Timedelta(days=1)
).all()

assert df["target"].equals(df["pm25_observed"])

assert df["pm25_imputed"].notna().all()

# ------------------------------------------------------------
# 3. Initialize feature engineering function
# ------------------------------------------------------------

def build_features(data):

    features = {}
    descriptions = []

    def add_feature(name, values, category, description):

        features[name] = values

        descriptions.append({
            "Feature": name,
            "Category": category,
            "Description": description
        })

    pm25 = data["pm25_imputed"]

    # --------------------------------------------------------
    # 4. Current PM2.5 at forecast origin
    # --------------------------------------------------------

    add_feature(
        "pm25_current",
        pm25,
        "PM2.5 History",
        "Reconstructed PM2.5 at forecast origin"
    )

    # --------------------------------------------------------
    # 5. Historical PM2.5 lag features
    # --------------------------------------------------------

    for lag in PM25_LAGS:

        add_feature(
            f"pm25_lag_{lag}",
            pm25.shift(lag),
            "PM2.5 History",
            f"PM2.5 from {lag} calendar days earlier"
        )

    # --------------------------------------------------------
    # 6. Rolling statistical features
    # --------------------------------------------------------

    for window in ROLLING_WINDOWS:

        rolling = pm25.rolling(
            window=window,
            min_periods=window
        )

        statistics = {
            "mean": rolling.mean(),
            "std": rolling.std(),
            "min": rolling.min(),
            "max": rolling.max()
        }

        for statistic, values in statistics.items():

            add_feature(
                f"pm25_roll_{statistic}_{window}",
                values,
                "Rolling Statistics",
                f"{window}-day rolling {statistic}"
            )

    # --------------------------------------------------------
    # 7. Pollution dynamics
    # --------------------------------------------------------

    for lag in [1, 3, 7]:

        add_feature(
            f"pm25_change_{lag}",
            pm25 - pm25.shift(lag),
            "Pollution Dynamics",
            f"Absolute PM2.5 change over {lag} days"
        )

    add_feature(
        "pm25_short_long_trend",
        pm25.rolling(3).mean()
        - pm25.rolling(14).mean(),
        "Pollution Dynamics",
        "Difference between 3-day and 14-day means"
    )

    add_feature(
        "pm25_weekly_trend",
        pm25.rolling(7).mean()
        - pm25.rolling(30).mean(),
        "Pollution Dynamics",
        "Difference between 7-day and 30-day means"
    )

    # --------------------------------------------------------
    # 8. Meteorological features
    # --------------------------------------------------------

    weather_columns = [
        "T2M",
        "RH2M",
        "WS10M",
        "PRECTOTCORR",
        "PS",
        "T2MDEW",
        "QV2M"
    ]

    weather = data[weather_columns].copy()

    # Circular encoding of wind direction

    wind_radians = np.deg2rad(data["WD10M"])

    weather["wind_sin"] = np.sin(wind_radians)
    weather["wind_cos"] = np.cos(wind_radians)

    for column in weather.columns:

        add_feature(
            f"{column}_current",
            weather[column],
            "Current Weather",
            f"{column} at forecast origin"
        )

    # --------------------------------------------------------
    # 9. Historical meteorological features
    # --------------------------------------------------------

    for column in weather.columns:

        for lag in WEATHER_LAGS:

            add_feature(
                f"{column}_lag_{lag}",
                weather[column].shift(lag),
                "Historical Weather",
                f"{column} from {lag} days earlier"
            )

    # --------------------------------------------------------
    # 10. Rolling meteorological features
    # --------------------------------------------------------

    for column in weather.columns:

        for window in WEATHER_WINDOWS:

            add_feature(
                f"{column}_roll_mean_{window}",
                weather[column].rolling(
                    window,
                    min_periods=window
                ).mean(),
                "Rolling Weather",
                f"{window}-day average of {column}"
            )

    # --------------------------------------------------------
    # 11. Meteorological interaction features
    # --------------------------------------------------------

    add_feature(
        "dew_point_depression",
        data["T2M"] - data["T2MDEW"],
        "Weather Interactions",
        "Temperature minus dew-point temperature"
    )

    add_feature(
        "pressure_change_1",
        data["PS"].diff(1),
        "Weather Interactions",
        "One-day surface pressure change"
    )

    add_feature(
        "temperature_change_1",
        data["T2M"].diff(1),
        "Weather Interactions",
        "One-day temperature change"
    )

    add_feature(
        "humidity_change_1",
        data["RH2M"].diff(1),
        "Weather Interactions",
        "One-day relative humidity change"
    )

    add_feature(
        "rainfall_sum_7",
        data["PRECTOTCORR"].rolling(7).sum(),
        "Weather Interactions",
        "Seven-day cumulative precipitation"
    )

    # --------------------------------------------------------
    # 12. Cyclical temporal features
    # --------------------------------------------------------

    month = data.index.month - 1

    day_of_year = data.index.dayofyear - 1

    day_of_week = data.index.dayofweek

    year_length = np.where(
        data.index.is_leap_year,
        366,
        365
    )

    add_feature(
        "month_sin",
        np.sin(2 * np.pi * month / 12),
        "Cyclical Time",
        "Cyclical month sine component"
    )

    add_feature(
        "month_cos",
        np.cos(2 * np.pi * month / 12),
        "Cyclical Time",
        "Cyclical month cosine component"
    )

    add_feature(
        "day_of_year_sin",
        np.sin(
            2 * np.pi * day_of_year / year_length
        ),
        "Cyclical Time",
        "Annual cycle sine component"
    )

    add_feature(
        "day_of_year_cos",
        np.cos(
            2 * np.pi * day_of_year / year_length
        ),
        "Cyclical Time",
        "Annual cycle cosine component"
    )

    add_feature(
        "day_of_week_sin",
        np.sin(2 * np.pi * day_of_week / 7),
        "Cyclical Time",
        "Weekly cycle sine component"
    )

    add_feature(
        "day_of_week_cos",
        np.cos(2 * np.pi * day_of_week / 7),
        "Cyclical Time",
        "Weekly cycle cosine component"
    )

    # --------------------------------------------------------
    # 13. Missing-data indicators
    # --------------------------------------------------------

    missing = data["pm25_missing"]

    add_feature(
        "pm25_missing_current",
        missing,
        "Missing-Data Indicators",
        "Whether current PM2.5 is imputed"
    )

    add_feature(
        "gap_age_current",
        data["gap_age"],
        "Missing-Data Indicators",
        "Current consecutive missing days"
    )

    for lag in PM25_LAGS:

        add_feature(
            f"pm25_missing_lag_{lag}",
            missing.shift(lag),
            "Missing-Data Indicators",
            f"Missing PM2.5 indicator at lag {lag}"
        )

    # --------------------------------------------------------
    # 14. Data reliability features
    # --------------------------------------------------------

    for window in ROLLING_WINDOWS:

        missing_fraction = missing.rolling(
            window,
            min_periods=window
        ).mean()

        add_feature(
            f"observed_fraction_{window}",
            1 - missing_fraction,
            "Data Reliability",
            f"Fraction of genuine observations "
            f"in preceding {window} days"
        )

    weather_missing_columns = [
        "T2M_missing",
        "RH2M_missing",
        "WS10M_missing",
        "WD10M_missing",
        "PRECTOTCORR_missing",
        "PS_missing",
        "T2MDEW_missing",
        "QV2M_missing"
    ]

    weather_missing_fraction = (
        data[weather_missing_columns].mean(axis=1)
    )

    add_feature(
        "weather_missing_fraction_current",
        weather_missing_fraction,
        "Data Reliability",
        "Fraction of current weather inputs imputed"
    )

    add_feature(
        "weather_missing_fraction_7",
        weather_missing_fraction.rolling(7).mean(),
        "Data Reliability",
        "Average weather missing fraction over 7 days"
    )

    # --------------------------------------------------------
    # 15. Return engineered feature matrix
    # --------------------------------------------------------

    feature_matrix = pd.DataFrame(
        features,
        index=data.index
    )

    feature_dictionary = pd.DataFrame(descriptions)

    return feature_matrix, feature_dictionary


X, feature_dictionary = build_features(df)

FEATURE_COLUMNS = X.columns.tolist()

print("\n--- FEATURE ENGINEERING SUMMARY ---")

print("Total engineered input features:",
      len(FEATURE_COLUMNS))

feature_counts = (
    feature_dictionary.groupby("Category")
    .size()
    .sort_values(ascending=False)
)

print("\nFeatures by category:")
print(feature_counts)

# ------------------------------------------------------------
# 16. Save feature dictionary
# ------------------------------------------------------------

feature_dictionary.to_csv(
    TABLES / "01_feature_dictionary.csv",
    index=False
)

feature_counts.rename("Feature_Count").to_csv(
    TABLES / "02_feature_category_summary.csv"
)

# Save explicit feature names for future model scripts

pd.DataFrame({
    "Feature": FEATURE_COLUMNS
}).to_csv(
    PROCESSED / "Feature_Columns.csv",
    index=False
)

# ------------------------------------------------------------
# 17. Identify incomplete historical feature rows
# ------------------------------------------------------------

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

feature_ready = X.notna().all(axis=1)

print("\n--- FEATURE AVAILABILITY ---")

print("Total calendar days:", len(X))

print("Complete feature rows:",
      feature_ready.sum())

print("Incomplete feature rows:",
      (~feature_ready).sum())

feature_missing = pd.DataFrame({
    "Feature": X.columns,
    "Missing_Values": X.isna().sum().values
})

feature_missing.to_csv(
    TABLES / "03_feature_missing_values.csv",
    index=False
)

# ------------------------------------------------------------
# 18. Create master forecasting dataset
# ------------------------------------------------------------

master = X.copy()

master["split"] = df["split"]

master["pm25_observed"] = df["pm25_observed"]

master["feature_ready"] = feature_ready.astype(int)

# ------------------------------------------------------------
# 19. Generate forecasting targets
# ------------------------------------------------------------

print("\n--- FORECASTING TARGET GENERATION ---")

horizon_summary = []

horizon_datasets = {}

for horizon in HORIZONS:

    target_name = f"target_h{horizon}"

    target_date_name = f"target_date_h{horizon}"

    target_split_name = f"target_split_h{horizon}"

    eligible_name = f"eligible_h{horizon}"

    # Use only genuine future observations

    master[target_name] = (
        df["pm25_observed"].shift(-horizon)
    )

    master[target_date_name] = (
        master.index
        + pd.Timedelta(days=horizon)
    )

    master[target_split_name] = (
        df["split"].shift(-horizon)
    )

    # Origin and target must belong to the same split

    same_partition = (
        master["split"]
        == master[target_split_name]
    )

    target_available = master[target_name].notna()

    eligible = (
        feature_ready
        & same_partition
        & target_available
    )

    master[eligible_name] = eligible.astype(int)

    # Create independent model-ready horizon dataset

    selected_columns = (
        FEATURE_COLUMNS
        + ["split", target_date_name, target_name]
    )

    horizon_data = master.loc[
        eligible,
        selected_columns
    ].copy()

    horizon_data = horizon_data.rename(
        columns={
            target_name: "target",
            target_date_name: "target_date"
        }
    )

    horizon_data.index.name = "date"

    horizon_datasets[horizon] = horizon_data

    print(f"\nForecast horizon: {horizon} day(s)")

    print("Eligible samples:", len(horizon_data))

    for split in ["train", "validation", "test"]:

        count = (
            horizon_data["split"] == split
        ).sum()

        print(f"  {split}: {count}")

        horizon_summary.append({
            "Horizon_Days": horizon,
            "Split": split,
            "Eligible_Samples": count
        })

    # Save horizon-specific dataset

    horizon_data.to_csv(
        PROCESSED
        / f"Karachi_Forecasting_H{horizon}.csv"
    )

horizon_summary = pd.DataFrame(horizon_summary)

horizon_summary.to_csv(
    TABLES / "04_forecast_horizon_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 20. Training-only feature-target correlations
# ------------------------------------------------------------

correlation_results = []

for horizon in HORIZONS:

    data = horizon_datasets[horizon]

    train = data.loc[
        data["split"] == "train"
    ]

    correlations = train[
        FEATURE_COLUMNS
    ].corrwith(train["target"])

    for feature, correlation in correlations.items():

        correlation_results.append({
            "Horizon_Days": horizon,
            "Feature": feature,
            "Correlation": correlation,
            "Absolute_Correlation": abs(correlation)
        })

    top_features = (
        correlations.abs()
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    print(
        f"\n--- TOP 10 FEATURES: "
        f"{horizon}-DAY FORECAST ---"
    )

    print(
        correlations.loc[top_features]
        .round(4)
        .to_string()
    )

correlation_results = pd.DataFrame(
    correlation_results
)

correlation_results.to_csv(
    TABLES / "05_feature_target_correlations.csv",
    index=False
)

# ------------------------------------------------------------
# 21. Training-only feature statistics
# ------------------------------------------------------------

train_features = X.loc[
    (df["split"] == "train")
    & feature_ready
]

feature_statistics = (
    train_features.describe().T
)

feature_statistics.to_csv(
    TABLES / "06_training_feature_statistics.csv"
)

# Identify constant features without removing them yet

constant_features = train_features.columns[
    train_features.nunique() <= 1
].tolist()

pd.DataFrame({
    "Constant_Feature": constant_features
}).to_csv(
    TABLES / "07_constant_features.csv",
    index=False
)

print("\nConstant training features:",
      len(constant_features))

# ------------------------------------------------------------
# 22. Data leakage and integrity checks
# ------------------------------------------------------------

print("\n--- DATA LEAKAGE AND INTEGRITY CHECKS ---")

assert X.index.equals(df.index)

assert not X.columns.duplicated().any()

# All model inputs must be numeric

assert all(
    pd.api.types.is_numeric_dtype(X[column])
    for column in FEATURE_COLUMNS
)

# No target or split metadata in model inputs

for column in FEATURE_COLUMNS:

    assert not column.startswith("target")
    assert column not in [
        "split",
        "pm25_observed",
        "feature_ready"
    ]

# ------------------------------------------------------------
# 23. Prefix causality verification
# ------------------------------------------------------------

# Recalculate features using only historical prefixes.
# Earlier features must remain identical.

cutoffs = [
    df.index[len(df) // 3],
    df.loc[df["split"] == "train"].index.max(),
    df.loc[df["split"] == "validation"].index.max()
]

for cutoff in cutoffs:

    prefix = df.loc[:cutoff].copy()

    prefix_features, _ = build_features(prefix)

    prefix_features = prefix_features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    pd.testing.assert_frame_equal(
        prefix_features,
        X.loc[:cutoff],
        check_freq=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10
    )

print("Feature prefix causality: PASSED")

# ------------------------------------------------------------
# 24. Verify every forecasting dataset
# ------------------------------------------------------------

for horizon, data in horizon_datasets.items():

    # All model inputs must be finite

    assert np.isfinite(
        data[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all()

    # Targets must be genuine observations

    assert data["target"].notna().all()

    target_dates = pd.DatetimeIndex(
        data["target_date"]
    )

    actual_targets = df[
        "pm25_observed"
    ].reindex(target_dates)

    np.testing.assert_allclose(
        data["target"].to_numpy(),
        actual_targets.to_numpy()
    )

    # Verify exact calendar-day horizon

    assert (
        target_dates - data.index
        == pd.Timedelta(days=horizon)
    ).all()

    # Verify chronological split boundaries

    actual_target_splits = df[
        "split"
    ].reindex(target_dates)

    assert np.array_equal(
        data["split"].to_numpy(),
        actual_target_splits.to_numpy()
    )

    # No empty dataset partitions

    for split in ["train", "validation", "test"]:

        assert (data["split"] == split).any()

    print(
        f"{horizon}-day target alignment: PASSED"
    )

    print(
        f"{horizon}-day split boundaries: PASSED"
    )

    print(
        f"{horizon}-day finite input check: PASSED"
    )

print("Genuine target preservation: PASSED")
print("Target metadata exclusion: PASSED")

# ------------------------------------------------------------
# 25. Save master dataset
# ------------------------------------------------------------

MASTER_PATH = (
    PROCESSED / "Karachi_Master_Feature_Dataset.csv"
)

master.to_csv(MASTER_PATH)

# ------------------------------------------------------------
# 26. Save feature engineering overview
# ------------------------------------------------------------

overview = pd.DataFrame({
    "Parameter": [
        "Calendar days",
        "Engineered input features",
        "Feature categories",
        "Complete feature rows",
        "Incomplete feature rows",
        "Constant training features",
        "Forecast horizons"
    ],
    "Value": [
        len(df),
        len(FEATURE_COLUMNS),
        len(feature_counts),
        feature_ready.sum(),
        (~feature_ready).sum(),
        len(constant_features),
        "1, 3, 7 days"
    ]
})

overview.to_csv(
    TABLES / "08_feature_engineering_overview.csv",
    index=False
)

# ------------------------------------------------------------
# 27. Visualization configuration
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


# Use only training-period data for analytical graphs

train_X = X.loc[df["split"] == "train"]

# ------------------------------------------------------------
# 28. Figure 1 - Feature categories
# ------------------------------------------------------------

plt.figure(figsize=(11, 7))

counts = feature_counts.sort_values()

bars = plt.barh(
    counts.index,
    counts.values,
    color="#1565C0"
)

plt.bar_label(bars, padding=4)

plt.xlim(0, counts.max() * 1.2)

plt.title("Engineered Features by Category")
plt.xlabel("Number of features")

save_figure("01_feature_categories.png")

# ------------------------------------------------------------
# 29. Figure 2 - Historical PM2.5 lag features
# ------------------------------------------------------------

window = train_X.iloc[-90:]

plt.figure(figsize=(15, 6))

plt.plot(
    window.index,
    window["pm25_current"],
    color="black",
    linewidth=2,
    label="Current PM2.5"
)

for lag in [1, 3, 7, 14]:

    plt.plot(
        window.index,
        window[f"pm25_lag_{lag}"],
        alpha=0.7,
        label=f"Lag {lag} days"
    )

plt.title("Historical PM2.5 Lag Features")
plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("02_pm25_lag_features.png")

# ------------------------------------------------------------
# 30. Figure 3 - Rolling mean features
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    train_X.index,
    train_X["pm25_current"],
    color="gray",
    alpha=0.3,
    label="Daily PM2.5"
)

for window in ROLLING_WINDOWS:

    plt.plot(
        train_X.index,
        train_X[f"pm25_roll_mean_{window}"],
        linewidth=1.4,
        label=f"{window}-day rolling mean"
    )

plt.title("Rolling PM2.5 Mean Features")
plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("03_rolling_mean_features.png")

# ------------------------------------------------------------
# 31. Figure 4 - Rolling variability
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

for window in ROLLING_WINDOWS:

    plt.plot(
        train_X.index,
        train_X[f"pm25_roll_std_{window}"],
        linewidth=1.3,
        label=f"{window}-day rolling standard deviation"
    )

plt.title("Temporal Variability of PM2.5")
plt.xlabel("Date")
plt.ylabel("Rolling standard deviation")
plt.legend()

save_figure("04_rolling_variability.png")

# ------------------------------------------------------------
# 32. Figure 5 - Pollution dynamics
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    train_X.index,
    train_X["pm25_change_1"],
    color="#1565C0",
    alpha=0.6,
    label="One-day PM2.5 change"
)

plt.plot(
    train_X.index,
    train_X["pm25_short_long_trend"],
    color="#C62828",
    linewidth=1.5,
    label="Short-term versus long-term trend"
)

plt.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.title("Engineered Pollution Dynamics")
plt.xlabel("Date")
plt.ylabel("PM2.5 change (source units)")
plt.legend()

save_figure("05_pollution_dynamics.png")

# ------------------------------------------------------------
# 33. Figure 6 - Cyclical month encoding
# ------------------------------------------------------------

months = np.arange(1, 13)

angles = 2 * np.pi * (months - 1) / 12

plt.figure(figsize=(8, 8))

plt.scatter(
    np.cos(angles),
    np.sin(angles),
    c=months,
    cmap="viridis",
    s=110
)

for month, angle in zip(months, angles):

    plt.text(
        1.13 * np.cos(angle),
        1.13 * np.sin(angle),
        str(month),
        ha="center",
        va="center"
    )

plt.axhline(0, color="gray", alpha=0.4)
plt.axvline(0, color="gray", alpha=0.4)

plt.xlim(-1.3, 1.3)
plt.ylim(-1.3, 1.3)

plt.gca().set_aspect("equal")

plt.title("Cyclical Encoding of Calendar Months")
plt.xlabel("Month cosine")
plt.ylabel("Month sine")

save_figure("06_cyclical_month_encoding.png")

# ------------------------------------------------------------
# 34. Figure 7 - Wind direction encoding
# ------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    train_X["wind_cos_current"],
    train_X["wind_sin_current"],
    alpha=0.4,
    s=15,
    color="#00897B"
)

plt.axhline(0, color="gray", alpha=0.4)
plt.axvline(0, color="gray", alpha=0.4)

plt.gca().set_aspect("equal")

plt.title("Circular Encoding of Wind Direction")
plt.xlabel("Wind direction cosine")
plt.ylabel("Wind direction sine")

save_figure("07_wind_direction_encoding.png")

# ------------------------------------------------------------
# 35. Figure 8 - Historical data reliability
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

for window in [7, 14, 30]:

    plt.plot(
        train_X.index,
        train_X[f"observed_fraction_{window}"],
        linewidth=1.5,
        label=f"{window}-day observed fraction"
    )

plt.ylim(-0.05, 1.05)

plt.title("Historical PM2.5 Input Reliability")
plt.xlabel("Date")
plt.ylabel("Fraction of genuine observations")
plt.legend()

save_figure("08_data_reliability.png")

# ------------------------------------------------------------
# 36. Figures 9-11 - Feature-target correlations
# ------------------------------------------------------------

for horizon in HORIZONS:

    subset = correlation_results.loc[
        correlation_results["Horizon_Days"]
        == horizon
    ].dropna(subset=["Correlation"])

    top = (
        subset.nlargest(
            15,
            "Absolute_Correlation"
        )
        .sort_values("Correlation")
    )

    colors = [
        "#C62828" if value < 0
        else "#1565C0"
        for value in top["Correlation"]
    ]

    plt.figure(figsize=(12, 8))

    plt.barh(
        top["Feature"],
        top["Correlation"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=1
    )

    plt.xlim(-1, 1)

    plt.title(
        f"Top Feature Correlations - "
        f"{horizon}-Day Ahead Forecast"
    )

    plt.xlabel("Pearson correlation coefficient")

    save_figure(
        f"09_feature_correlations_H{horizon}.png"
    )

# ------------------------------------------------------------
# 37. Figure 12 - Selected feature correlation heatmap
# ------------------------------------------------------------

selected_features = [
    "pm25_current",
    "pm25_lag_1",
    "pm25_lag_3",
    "pm25_lag_7",
    "pm25_lag_14",
    "pm25_roll_mean_7",
    "pm25_roll_std_7",
    "T2M_current",
    "RH2M_current",
    "WS10M_current",
    "PS_current",
    "QV2M_current",
    "month_sin",
    "month_cos",
    "observed_fraction_7"
]

selected_correlation = train_features[
    selected_features
].corr()

selected_correlation.to_csv(
    TABLES / "09_selected_feature_correlation.csv"
)

plt.figure(figsize=(14, 11))

sns.heatmap(
    selected_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.4
)

plt.title("Selected Engineered Feature Correlations")

save_figure("10_selected_feature_heatmap.png")

# ------------------------------------------------------------
# 38. Figure 13 - Forecasting sample availability
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

sns.barplot(
    data=horizon_summary,
    x="Horizon_Days",
    y="Eligible_Samples",
    hue="Split",
    hue_order=["train", "validation", "test"],
    palette=["#1565C0", "#00897B", "#EF6C00"]
)

plt.title("Eligible Samples by Forecast Horizon")
plt.xlabel("Forecast horizon (days)")
plt.ylabel("Number of eligible samples")
plt.legend(title="Partition")

save_figure("11_forecasting_sample_availability.png")

# ------------------------------------------------------------
# 39. Figure 14 - Feature correlation across horizons
# ------------------------------------------------------------

horizon_correlation = correlation_results.pivot(
    index="Feature",
    columns="Horizon_Days",
    values="Correlation"
)

top_features = (
    horizon_correlation.abs()
    .max(axis=1)
    .nlargest(20)
    .index
)

plt.figure(figsize=(9, 11))

sns.heatmap(
    horizon_correlation.loc[top_features],
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title("Feature Correlation across Forecast Horizons")
plt.xlabel("Forecast horizon (days)")
plt.ylabel("Engineered feature")

save_figure("12_multi_horizon_feature_heatmap.png")

# ------------------------------------------------------------
# 40. Final completion message
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 04 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nMaster dataset shape:",
      master.reset_index().shape)

print("Total input features:",
      len(FEATURE_COLUMNS))

print("Complete feature rows:",
      feature_ready.sum())

print("Incomplete feature rows:",
      (~feature_ready).sum())

print("\n--- FINAL FORECASTING DATASETS ---")

for horizon, data in horizon_datasets.items():

    print(
        f"H{horizon} dataset shape:",
        data.reset_index().shape
    )

print("\nFigures generated:",
      len(generated_figures))

print("Tables generated: 9")

print("\nMaster dataset saved at:")
print(MASTER_PATH)

print("\nModel-ready datasets saved in:")
print(PROCESSED)

print("\nFigures saved in:")
print(FIGURES)

print("\nTables saved in:")
print(TABLES)

print("\nOriginal and preprocessed datasets unchanged.")

print("\nNext stage:")
print("Persistence baseline forecasting")
