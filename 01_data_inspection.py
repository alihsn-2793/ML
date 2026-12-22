# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 01: Dataset Inspection and Initial Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------
# 1. Define dataset and output paths
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

DATA_PATH = ROOT / "Karachi_Feature_Engineered_Dataset.csv"

OUTPUT = ROOT / "Karachi_CEP_Results"

FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)

# ------------------------------------------------------------
# 2. Load dataset
# ------------------------------------------------------------

print("=" * 65)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 01 - DATASET INSPECTION")
print("=" * 65)

print("\nDataset path:", DATA_PATH)
print("File exists:", DATA_PATH.exists())

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found at:\n{DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

# ------------------------------------------------------------
# 3. Basic dataset information
# ------------------------------------------------------------

print("\n--- DATASET DIMENSIONS ---")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- COLUMN NAMES ---")

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

print("\n--- DATA TYPES ---")
df.info()

# ------------------------------------------------------------
# 4. Convert and sort dates
# ------------------------------------------------------------

df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y"
)

df = df.sort_values("date").reset_index(drop=True)

print("\n--- DATE INFORMATION ---")

print("Starting date:", df["date"].min())
print("Ending date:", df["date"].max())

duration = df["date"].max() - df["date"].min()

print("Dataset duration:", duration.days, "days")

# ------------------------------------------------------------
# 5. Missing-value analysis
# ------------------------------------------------------------

missing_summary = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isna().sum().values,
    "Missing_Percentage": (
        df.isna().mean().values * 100
    )
})

print("\n--- MISSING VALUE ANALYSIS ---")

print(missing_summary.to_string(index=False))

print("\nTotal missing cells:",
      df.isna().sum().sum())

missing_summary.to_csv(
    TABLES / "01_missing_values.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Duplicate analysis
# ------------------------------------------------------------

print("\n--- DUPLICATE ANALYSIS ---")

duplicate_rows = df.duplicated().sum()
duplicate_dates = df["date"].duplicated().sum()

print("Duplicate rows:", duplicate_rows)
print("Duplicate dates:", duplicate_dates)

if duplicate_dates > 0:
    raise ValueError(
        "Duplicate dates detected. Resolve them before "
        "reconstructing the daily timeline."
    )

# ------------------------------------------------------------
# 7. Missing-date analysis
# ------------------------------------------------------------

complete_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

missing_dates = complete_dates.difference(df["date"])

expected_days = len(complete_dates)
available_days = df["date"].nunique()
missing_days = len(missing_dates)

availability = (
    available_days / expected_days
) * 100

missing_percentage = (
    missing_days / expected_days
) * 100

print("\n--- MISSING DATE ANALYSIS ---")

print("Expected daily observations:", expected_days)
print("Available daily observations:", available_days)
print("Missing dates:", missing_days)

print(f"Data availability: {availability:.2f}%")
print(f"Missing data percentage: {missing_percentage:.2f}%")

print(
    "Maximum observation interval:",
    df["date"].diff().max()
)

print("\nFirst 10 missing dates:")
print(missing_dates[:10])

pd.DataFrame({
    "Missing_Date": missing_dates
}).to_csv(
    TABLES / "02_missing_dates.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Statistical summary
# ------------------------------------------------------------

statistics = df.describe().T

print("\n--- STATISTICAL SUMMARY ---")
print(statistics)

statistics.to_csv(
    TABLES / "03_statistical_summary.csv"
)

print("\n--- PM2.5 STATISTICS ---")

print("Minimum:", df["pm25"].min())
print("Maximum:", df["pm25"].max())
print("Mean:", round(df["pm25"].mean(), 2))
print("Median:", round(df["pm25"].median(), 2))
print("Standard deviation:", round(df["pm25"].std(), 2))

# ------------------------------------------------------------
# 9. Existing dataset splits
# ------------------------------------------------------------

split_summary = df.groupby("split").agg(
    Observations=("date", "count"),
    Start_Date=("date", "min"),
    End_Date=("date", "max")
)

split_summary["Percentage"] = (
    split_summary["Observations"] / len(df)
) * 100

print("\n--- EXISTING DATASET SPLITS ---")
print(split_summary)

split_summary.to_csv(
    TABLES / "04_dataset_splits.csv"
)

# ------------------------------------------------------------
# 10. Target leakage inspection
# ------------------------------------------------------------

print("\n--- TARGET LEAKAGE CHECK ---")

for column in ["pm25", "pm25_imputed"]:

    identical = np.allclose(
        df[column],
        df["target"],
        equal_nan=True
    )

    print(f"{column} identical to target: {identical}")

    if identical:
        print(
            f"WARNING: Do not use same-day {column} "
            "as a forecasting input."
        )

# ------------------------------------------------------------
# 11. Inspect existing imputation information
# ------------------------------------------------------------

print("\n--- EXISTING IMPUTATION INFORMATION ---")

print("\nPM2.5 missing indicator:")
print(df["pm25_missing"].value_counts())

print("\nImputation methods:")
print(df["imputation_method"].value_counts())

# ------------------------------------------------------------
# 12. Reconstruct continuous daily timeline
# ------------------------------------------------------------

daily_df = (
    df.set_index("date")
      .reindex(complete_dates)
)

daily_df.index.name = "date"

daily_df["missing_observation"] = (
    daily_df["pm25"].isna().astype(int)
)

print("\n--- RECONSTRUCTED DAILY TIMELINE ---")

print("Original dataset shape:", df.shape)
print("Reconstructed dataset shape:", daily_df.shape)

print(
    "Missing PM2.5 observations:",
    daily_df["pm25"].isna().sum()
)

# ------------------------------------------------------------
# 13. Visualization settings
# ------------------------------------------------------------

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300
})

# ------------------------------------------------------------
# 14. Figure 1 - Historical PM2.5
# ------------------------------------------------------------

plt.figure(figsize=(14, 5))

plt.plot(
    daily_df.index,
    daily_df["pm25"],
    color="#1565C0",
    linewidth=0.9
)

plt.title("Historical PM2.5 Levels in Karachi")
plt.xlabel("Date")
plt.ylabel("PM2.5 (source units)")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURES / "01_historical_pm25.png",
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 15. Figure 2 - Data availability
# ------------------------------------------------------------

plt.figure(figsize=(7, 6))

plt.pie(
    [available_days, missing_days],
    labels=[
        "Available observations",
        "Missing dates"
    ],
    colors=["#1565C0", "#EF6C00"],
    autopct="%1.2f%%",
    startangle=90,
    explode=(0, 0.05),
    wedgeprops={"edgecolor": "white"}
)

plt.title("Karachi Air Quality Data Availability")
plt.tight_layout()

plt.savefig(
    FIGURES / "02_data_availability.png",
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 16. Figure 3 - Missing observations timeline
# ------------------------------------------------------------

plt.figure(figsize=(14, 4))

plt.fill_between(
    daily_df.index,
    0,
    daily_df["missing_observation"].to_numpy(),
    color="#C62828",
    alpha=0.8,
    step="mid"
)

plt.yticks([0, 1], ["Available", "Missing"])
plt.title("Temporal Distribution of Missing Observations")
plt.xlabel("Date")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "03_missing_observations.png",
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 17. Figure 4 - Dataset split distribution
# ------------------------------------------------------------

split_counts = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
    .value_counts()
    .reindex(
        ["train", "validation", "test"],
        fill_value=0
    )
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Training", "Validation", "Testing"],
    split_counts.values,
    color=["#1565C0", "#00897B", "#EF6C00"],
    edgecolor="black"
)

plt.bar_label(bars, padding=4)

plt.title("Chronological Dataset Distribution")
plt.ylabel("Number of Observations")
plt.ylim(0, max(1, split_counts.max() * 1.15))
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "04_dataset_distribution.png",
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 18. Figure 5 - PM2.5 distribution
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.hist(
    df["pm25"].dropna(),
    bins=30,
    color="#1565C0",
    edgecolor="white",
    alpha=0.85
)

plt.axvline(
    df["pm25"].mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f'Mean = {df["pm25"].mean():.2f}'
)

plt.title("Distribution of Karachi PM2.5 Observations")
plt.xlabel("PM2.5 (source units)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "05_pm25_distribution.png",
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 19. Save dataset overview
# ------------------------------------------------------------

overview = pd.DataFrame({
    "Parameter": [
        "Original observations",
        "Original columns",
        "Expected daily observations",
        "Missing dates",
        "Availability percentage",
        "Missing percentage",
        "Duplicate rows",
        "Duplicate dates",
        "Explicit missing cells",
        "Minimum PM2.5",
        "Maximum PM2.5",
        "Mean PM2.5",
        "PM2.5 standard deviation"
    ],
    "Value": [
        len(df),
        df.shape[1],
        expected_days,
        missing_days,
        round(availability, 2),
        round(missing_percentage, 2),
        duplicate_rows,
        duplicate_dates,
        df.isna().sum().sum(),
        df["pm25"].min(),
        df["pm25"].max(),
        round(df["pm25"].mean(), 2),
        round(df["pm25"].std(), 2)
    ]
})

overview.to_csv(
    TABLES / "05_dataset_overview.csv",
    index=False
)

# ------------------------------------------------------------
# 20. Completion message
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 01 COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFigures saved in:")
print(FIGURES)

print("\nTables saved in:")
print(TABLES)

print("\nTotal figures generated: 5")
print("Total tables generated: 5")

print("\nNext stage: Exploratory Data Analysis")

# Display all generated figures

plt.show()
