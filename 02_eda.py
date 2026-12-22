
# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 02: Exploratory Data Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import skew, kurtosis

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

DATA_PATH = ROOT / "Karachi_Feature_Engineered_Dataset.csv"

OUTPUT = ROOT / "Karachi_CEP_Results"

FIGURES = OUTPUT / "figures" / "EDA"
TABLES = OUTPUT / "tables" / "EDA"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. Load dataset
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y"
)

df = df.sort_values("date").reset_index(drop=True)

df["split"] = df["split"].str.strip().str.lower()

# Use training data for model-development analysis

train = df[df["split"] == "train"].copy()

print("=" * 65)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 02 - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

print("\nComplete dataset:", df.shape)
print("Training dataset:", train.shape)

# ------------------------------------------------------------
# 3. Visualization configuration
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300
})

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ------------------------------------------------------------
# 4. Temporal feature extraction
# ------------------------------------------------------------

train["year"] = train["date"].dt.year
train["month"] = train["date"].dt.month
train["day_of_week"] = train["date"].dt.day_name()

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"

train["season"] = train["month"].apply(get_season)

# ------------------------------------------------------------
# 5. Reconstruct continuous daily training timeline
# ------------------------------------------------------------

daily = (
    train.set_index("date")
         .asfreq("D")
)

daily["missing"] = daily["pm25"].isna().astype(int)

print("\n--- TRAINING DATA AVAILABILITY ---")

print("Expected days:", len(daily))
print("Observed days:", daily["pm25"].notna().sum())
print("Missing days:", daily["pm25"].isna().sum())

# ------------------------------------------------------------
# 6. Distribution statistics
# ------------------------------------------------------------

pm25 = train["pm25"].dropna()

distribution_stats = pd.DataFrame({
    "Metric": [
        "Mean",
        "Median",
        "Standard deviation",
        "Minimum",
        "Maximum",
        "Skewness",
        "Excess kurtosis",
        "First quartile",
        "Third quartile"
    ],
    "Value": [
        pm25.mean(),
        pm25.median(),
        pm25.std(),
        pm25.min(),
        pm25.max(),
        skew(pm25),
        kurtosis(pm25),
        pm25.quantile(0.25),
        pm25.quantile(0.75)
    ]
})

print("\n--- PM2.5 DISTRIBUTION STATISTICS ---")
print(distribution_stats.to_string(index=False))

distribution_stats.to_csv(
    TABLES / "01_distribution_statistics.csv",
    index=False
)

# ------------------------------------------------------------
# 7. Figure 1 - PM2.5 probability distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    pm25,
    bins=30,
    kde=True,
    color="#1565C0"
)

plt.axvline(
    pm25.mean(),
    color="red",
    linestyle="--",
    label=f"Mean = {pm25.mean():.2f}"
)

plt.axvline(
    pm25.median(),
    color="green",
    linestyle="--",
    label=f"Median = {pm25.median():.2f}"
)

plt.title("Distribution of Karachi PM2.5")
plt.xlabel("PM2.5 (source units)")
plt.ylabel("Frequency")
plt.legend()

save_figure("01_pm25_distribution.png")

# ------------------------------------------------------------
# 8. Annual pollution statistics
# ------------------------------------------------------------

annual = train.groupby("year")["pm25"].agg(
    ["mean", "median", "std", "min", "max", "count"]
)

print("\n--- ANNUAL POLLUTION STATISTICS ---")
print(annual.round(2))

annual.to_csv(TABLES / "02_annual_statistics.csv")

# Figure 2 - Annual pollution levels

plt.figure(figsize=(10, 6))

bars = plt.bar(
    annual.index.astype(str),
    annual["mean"],
    color="#1565C0",
    edgecolor="black"
)

plt.bar_label(bars, fmt="%.1f", padding=4)

plt.title("Annual Mean PM2.5 Levels - Training Period")
plt.xlabel("Year")
plt.ylabel("Mean PM2.5 (source units)")
plt.ylim(0, annual["mean"].max() * 1.2)

save_figure("02_annual_pollution.png")

# ------------------------------------------------------------
# 9. Monthly pollution analysis
# ------------------------------------------------------------

monthly = train.groupby("month")["pm25"].agg(
    ["mean", "median", "std", "count"]
)

month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

print("\n--- MONTHLY POLLUTION STATISTICS ---")
print(monthly.round(2))

monthly.to_csv(TABLES / "03_monthly_statistics.csv")

# Figure 3 - Monthly pollution trend

plt.figure(figsize=(12, 6))

plt.plot(
    monthly.index,
    monthly["mean"],
    marker="o",
    linewidth=2.5,
    color="#1565C0"
)

plt.fill_between(
    monthly.index,
    monthly["mean"] - monthly["std"],
    monthly["mean"] + monthly["std"],
    alpha=0.15,
    color="#1565C0",
    label="Mean ± 1 standard deviation"
)

plt.xticks(range(1, 13), month_names)

plt.title("Monthly Variation of Karachi PM2.5")
plt.xlabel("Month")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("03_monthly_pollution.png")

# ------------------------------------------------------------
# 10. Figure 4 - Monthly boxplots
# ------------------------------------------------------------

plt.figure(figsize=(13, 6))

sns.boxplot(
    data=train,
    x="month",
    y="pm25",
    order=list(range(1, 13)),
    color="#64B5F6"
)

plt.xticks(range(12), month_names)

plt.title("Monthly PM2.5 Distribution")
plt.xlabel("Month")
plt.ylabel("PM2.5 (source units)")

save_figure("04_monthly_boxplots.png")

# ------------------------------------------------------------
# 11. Seasonal analysis
# ------------------------------------------------------------

season_order = [
    "Winter", "Spring", "Summer", "Autumn"
]

seasonal = train.groupby("season")["pm25"].agg(
    ["mean", "median", "std", "count"]
).reindex(season_order)

print("\n--- SEASONAL POLLUTION STATISTICS ---")
print(seasonal.round(2))

seasonal.to_csv(TABLES / "04_seasonal_statistics.csv")

# Figure 5 - Seasonal boxplot

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=train,
    x="season",
    y="pm25",
    order=season_order,
    color="#80CBC4"
)

plt.title("Seasonal Variation of Karachi PM2.5")
plt.xlabel("Season")
plt.ylabel("PM2.5 (source units)")

save_figure("05_seasonal_boxplot.png")

# ------------------------------------------------------------
# 12. Meteorological correlation analysis
# ------------------------------------------------------------

weather_features = [
    "T2M",
    "RH2M",
    "WS10M",
    "PRECTOTCORR",
    "PS",
    "T2MDEW",
    "QV2M"
]

# Encode wind direction as cyclical components

train["Wind_sin"] = np.sin(
    np.deg2rad(train["WD10M"])
)

train["Wind_cos"] = np.cos(
    np.deg2rad(train["WD10M"])
)

weather_features += ["Wind_sin", "Wind_cos"]

correlation_columns = ["pm25"] + weather_features

correlation = train[correlation_columns].corr()

print("\n--- WEATHER CORRELATION WITH PM2.5 ---")

print(
    correlation["pm25"]
    .drop("pm25")
    .sort_values(ascending=False)
    .round(4)
)

correlation.to_csv(
    TABLES / "05_correlation_matrix.csv"
)

# Figure 6 - Correlation heatmap

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5
)

plt.title("Meteorological Feature Correlation Matrix")

save_figure("06_correlation_heatmap.png")

# ------------------------------------------------------------
# 13. Figure 7 - Individual weather correlations
# ------------------------------------------------------------

weather_corr = (
    correlation["pm25"]
    .drop("pm25")
    .sort_values()
)

colors = [
    "#C62828" if x < 0 else "#1565C0"
    for x in weather_corr
]

plt.figure(figsize=(10, 6))

plt.barh(
    weather_corr.index,
    weather_corr.values,
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.title("Meteorological Correlations with PM2.5")
plt.xlabel("Pearson correlation coefficient")
plt.xlim(-1, 1)

save_figure("07_weather_correlations.png")

# ------------------------------------------------------------
# 14. Weather scatterplots
# ------------------------------------------------------------

selected_weather = {
    "T2M": "Temperature (°C)",
    "RH2M": "Relative humidity (%)",
    "WS10M": "Wind speed (m/s)",
    "PRECTOTCORR": "Precipitation (source units)"
}

for feature, label in selected_weather.items():

    plt.figure(figsize=(8, 6))

    sns.regplot(
        data=train,
        x=feature,
        y="pm25",
        scatter_kws={
            "alpha": 0.35,
            "s": 18,
            "color": "#1565C0"
        },
        line_kws={"color": "red"},
        ci=None
    )

    plt.title(f"PM2.5 versus {label}")
    plt.xlabel(label)
    plt.ylabel("PM2.5 (source units)")

    save_figure(f"08_scatter_{feature}.png")

# ------------------------------------------------------------
# 15. Outlier identification using IQR
# ------------------------------------------------------------

Q1 = pm25.quantile(0.25)
Q3 = pm25.quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = train[
    (train["pm25"] < lower_bound) |
    (train["pm25"] > upper_bound)
]

print("\n--- OUTLIER ANALYSIS ---")

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)
print("Potential outliers:", len(outliers))

print(
    "Outlier percentage:",
    round(len(outliers) / len(train) * 100, 2)
)

outliers[["date", "pm25"]].to_csv(
    TABLES / "06_potential_outliers.csv",
    index=False
)

# Figure 9 - Outlier visualization

plt.figure(figsize=(13, 6))

plt.scatter(
    train["date"],
    train["pm25"],
    color="#1565C0",
    s=10,
    alpha=0.5,
    label="Observations"
)

plt.scatter(
    outliers["date"],
    outliers["pm25"],
    color="red",
    s=30,
    label="Potential outliers"
)

plt.axhline(
    upper_bound,
    linestyle="--",
    color="orange",
    label="Upper IQR boundary"
)

plt.title("PM2.5 Potential Outlier Detection")
plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("09_outlier_detection.png")

# ------------------------------------------------------------
# 16. Autocorrelation analysis
# ------------------------------------------------------------

# Calculate correlations using actual calendar-day lags.
# Missing observations are excluded pairwise.

lags = range(1, 61)

autocorrelation = [
    daily["pm25"].corr(
        daily["pm25"].shift(lag)
    )
    for lag in lags
]

acf_table = pd.DataFrame({
    "Lag_Days": list(lags),
    "Autocorrelation": autocorrelation
})

print("\n--- SELECTED AUTOCORRELATIONS ---")

print(
    acf_table[
        acf_table["Lag_Days"].isin(
            [1, 2, 3, 7, 14, 30, 60]
        )
    ].round(4)
)

acf_table.to_csv(
    TABLES / "07_autocorrelation.csv",
    index=False
)

# Figure 10 - Autocorrelation plot

plt.figure(figsize=(12, 6))

plt.bar(
    list(lags),
    autocorrelation,
    color="#1565C0",
    width=0.7
)

plt.axhline(0, color="black")

plt.title("Calendar-Day PM2.5 Autocorrelation")
plt.xlabel("Lag (days)")
plt.ylabel("Correlation coefficient")
plt.ylim(-1, 1)

save_figure("10_autocorrelation.png")

# ------------------------------------------------------------
# 17. Rolling trend analysis
# ------------------------------------------------------------

daily["rolling_7"] = (
    daily["pm25"]
    .rolling(7, min_periods=4)
    .mean()
)

daily["rolling_30"] = (
    daily["pm25"]
    .rolling(30, min_periods=15)
    .mean()
)

plt.figure(figsize=(15, 6))

plt.plot(
    daily.index,
    daily["pm25"],
    color="gray",
    alpha=0.35,
    label="Daily PM2.5"
)

plt.plot(
    daily.index,
    daily["rolling_7"],
    color="#1565C0",
    linewidth=1.5,
    label="7-day rolling mean"
)

plt.plot(
    daily.index,
    daily["rolling_30"],
    color="#C62828",
    linewidth=2,
    label="30-day rolling mean"
)

plt.title("Short-Term and Long-Term PM2.5 Trends")
plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.legend()

save_figure("11_rolling_trends.png")

# ------------------------------------------------------------
# 18. Missing-data gap analysis
# ------------------------------------------------------------

missing = daily["pm25"].isna()

groups = missing.ne(missing.shift()).cumsum()

gap_lengths = missing[missing].groupby(
    groups[missing]
).size()

print("\n--- MISSING DATA GAP ANALYSIS ---")

print("Total missing days:", missing.sum())
print("Number of missing-data gaps:", len(gap_lengths))

if len(gap_lengths) > 0:

    print("Shortest gap:", gap_lengths.min())
    print("Longest gap:", gap_lengths.max())
    print("Average gap:", round(gap_lengths.mean(), 2))

gap_table = gap_lengths.value_counts().sort_index()

gap_table.index.name = "Gap_Length_Days"
gap_table.name = "Frequency"

gap_table.to_csv(
    TABLES / "08_missing_gap_distribution.csv"
)

# Figure 12 - Missing gap distribution

plt.figure(figsize=(10, 6))

plt.bar(
    gap_table.index.astype(str),
    gap_table.values,
    color="#EF6C00",
    edgecolor="black"
)

plt.title("Distribution of Missing-Data Gap Lengths")
plt.xlabel("Consecutive missing days")
plt.ylabel("Number of gaps")

save_figure("12_missing_gap_distribution.png")

# ------------------------------------------------------------
# 19. Monthly missing-data percentages
# ------------------------------------------------------------

monthly_missing = (
    daily["missing"]
    .groupby(daily.index.to_period("M"))
    .mean() * 100
)

monthly_missing.to_csv(
    TABLES / "09_monthly_missing_percentage.csv"
)

plt.figure(figsize=(15, 5))

plt.bar(
    monthly_missing.index.astype(str),
    monthly_missing.values,
    color="#C62828"
)

plt.xticks(rotation=90, fontsize=8)

plt.title("Monthly Missing-Data Percentage")
plt.xlabel("Year and month")
plt.ylabel("Missing observations (%)")
plt.ylim(0, 100)

save_figure("13_monthly_missing_percentage.png")

# ------------------------------------------------------------
# 20. Forecast horizon relationship
# ------------------------------------------------------------

horizon_results = []

for horizon in [1, 3, 7, 14, 30]:

    future_pm25 = daily["pm25"].shift(-horizon)

    valid = (
        daily["pm25"].notna() &
        future_pm25.notna()
    )

    correlation_value = daily.loc[
        valid, "pm25"
    ].corr(future_pm25[valid])

    horizon_results.append({
        "Horizon_Days": horizon,
        "Correlation": correlation_value,
        "Valid_Pairs": int(valid.sum())
    })

horizon_table = pd.DataFrame(horizon_results)

print("\n--- FORECAST HORIZON RELATIONSHIP ---")
print(horizon_table.round(4))

horizon_table.to_csv(
    TABLES / "10_forecast_horizon_correlation.csv",
    index=False
)

plt.figure(figsize=(9, 6))

plt.plot(
    horizon_table["Horizon_Days"],
    horizon_table["Correlation"],
    marker="o",
    linewidth=2.5,
    color="#00897B"
)

plt.title("Temporal Dependence across Forecast Horizons")
plt.xlabel("Forecast horizon (days)")
plt.ylabel("PM2.5 correlation")
plt.ylim(-1, 1)

save_figure("14_forecast_horizon_relationship.png")

# ------------------------------------------------------------
# 21. Completion message
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 02 COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFigures saved in:")
print(FIGURES)

print("\nTables saved in:")
print(TABLES)

print("\nFigures generated: 17")
print("Tables generated: 10")

print("\nOriginal dataset remains unchanged.")

print("\nNext stage:")
print("Missing-data imputation and preprocessing")
