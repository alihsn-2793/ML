# ============================================================
# KARACHI PM2.5 FORECASTING CEP
# STAGE 10A - COMPREHENSIVE VALIDATION AUDIT
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

DATA = ROOT / "processed_data"
PRED = ROOT / "predictions"

TABLES = ROOT / "tables" / "Validation_Audit"
FIGURES = ROOT / "figures" / "Validation_Audit"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Persistence": "Persistence",
    "Ridge Regression": "Ridge",
    "Random Forest": "Random_Forest",
    "LSTM": "LSTM",
    "GARA-Net V2": "GARA_Net_V2"
}

EXPECTED_COUNTS = {
    "train": 1271,
    "validation": 304,
    "test": 230
}

AUDIT = []

print("=" * 75)
print("STAGE 10A - COMPREHENSIVE VALIDATION AUDIT")
print("=" * 75)


def check(name, condition, details=""):

    passed = bool(condition)

    AUDIT.append({
        "Check": name,
        "Status": "PASS" if passed else "FAIL",
        "Details": details
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{name}: {details}"
    )


def review(name, details):

    AUDIT.append({
        "Check": name,
        "Status": "REVIEW",
        "Details": details
    })

    print(f"[REVIEW] {name}: {details}")


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    nonzero = actual != 0

    return {
        "Samples": len(actual),

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual, predicted
            )
        ),

        "R2": r2_score(
            actual, predicted
        ),

        "MAPE": (
            100 * np.mean(
                np.abs(
                    error[nonzero]
                    / actual[nonzero]
                )
            )
            if nonzero.any()
            else np.nan
        ),

        "MBE": np.mean(error)
    }


# ============================================================
# 2. LOAD FINAL DATASETS
# ============================================================

df = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv"
)

master = pd.read_csv(
    DATA / "Karachi_Master_Feature_Dataset.csv"
)

preprocessed = pd.read_csv(
    DATA / "Karachi_Preprocessed_Dataset.csv"
)

features = pd.read_csv(
    DATA / "Feature_Columns.csv"
)["Feature"].tolist()

df["date"] = pd.to_datetime(df["date"])

df["target_date"] = pd.to_datetime(
    df["target_date"]
)

master["date"] = pd.to_datetime(
    master["date"]
)

preprocessed["date"] = pd.to_datetime(
    preprocessed["date"]
)

df = df.sort_values("date").reset_index(
    drop=True
)

df["split"] = (
    df["split"].astype(str).str.lower()
)

print("\n--- DATASET INTEGRITY ---")

check(
    "Total forecasting samples",
    len(df) == 1805,
    str(len(df))
)

check(
    "Total engineered features",
    len(features) == 107,
    str(len(features))
)

check(
    "Unique forecast origin dates",
    df["date"].is_unique
)

check(
    "Unique target dates",
    df["target_date"].is_unique
)

check(
    "One-day forecast horizon",
    (
        df["target_date"] - df["date"]
        == pd.Timedelta(days=1)
    ).all()
)

check(
    "No missing feature values",
    df[features].notna().all().all()
)

check(
    "All features are finite",
    np.isfinite(
        df[features].to_numpy(dtype=float)
    ).all()
)

check(
    "No missing forecasting targets",
    df["target"].notna().all()
)

check(
    "Unique feature names",
    len(features) == len(set(features))
)


# ============================================================
# 3. VERIFY DATA SPLITS
# ============================================================

print("\n--- CHRONOLOGICAL SPLIT AUDIT ---")

splits = {}

split_rows = []

for split, expected in EXPECTED_COUNTS.items():

    part = df[
        df["split"] == split
    ].copy()

    splits[split] = part

    check(
        f"{split} sample count",
        len(part) == expected,
        f"Actual={len(part)}, Expected={expected}"
    )

    split_rows.append({
        "Split": split,
        "Samples": len(part),

        "Percentage":
            100 * len(part) / len(df),

        "Origin_Start":
            part["date"].min(),

        "Origin_End":
            part["date"].max(),

        "Target_Start":
            part["target_date"].min(),

        "Target_End":
            part["target_date"].max(),

        "Target_Mean":
            part["target"].mean(),

        "Target_SD":
            part["target"].std(),

        "Target_Min":
            part["target"].min(),

        "Target_Max":
            part["target"].max()
    })

train = splits["train"]
validation = splits["validation"]
test = splits["test"]

check(
    "Training before validation",
    train["target_date"].max()
    < validation["date"].min()
)

check(
    "Validation before testing",
    validation["target_date"].max()
    < test["date"].min()
)

check(
    "No overlapping train-validation targets",
    set(train["target_date"]).isdisjoint(
        validation["target_date"]
    )
)

check(
    "No overlapping train-test targets",
    set(train["target_date"]).isdisjoint(
        test["target_date"]
    )
)

check(
    "No overlapping validation-test targets",
    set(validation["target_date"]).isdisjoint(
        test["target_date"]
    )
)

split_table = pd.DataFrame(split_rows)

split_table.to_csv(
    TABLES / "01_split_audit.csv",
    index=False
)

print(split_table.to_string(index=False))


# ============================================================
# 4. VERIFY GENUINE TARGET OBSERVATIONS
# ============================================================

print("\n--- TARGET INTEGRITY ---")

observed = preprocessed[[
    "date",
    "pm25_observed",
    "split"
]].rename(columns={
    "date": "target_date",
    "pm25_observed": "Genuine_Target",
    "split": "Original_Target_Split"
})

target_audit = df.merge(
    observed,
    on="target_date",
    how="left",
    validate="one_to_one"
)

check(
    "All targets genuinely observed",
    target_audit[
        "Genuine_Target"
    ].notna().all()
)

check(
    "Targets equal original observations",
    np.allclose(
        target_audit["target"],
        target_audit["Genuine_Target"],
        equal_nan=False
    )
)

check(
    "No cross-partition targets",
    (
        target_audit["split"]
        == target_audit[
            "Original_Target_Split"
        ].astype(str).str.lower()
    ).all()
)

target_audit[[
    "date",
    "target_date",
    "split",
    "target",
    "Genuine_Target",
    "Original_Target_Split"
]].to_csv(
    TABLES / "02_target_integrity.csv",
    index=False
)


# ============================================================
# 5. FEATURE LEAKAGE SCREENING
# ============================================================

print("\n--- FEATURE LEAKAGE SCREENING ---")

suspicious = [
    feature for feature in features
    if any(
        word in feature.lower()
        for word in [
            "target",
            "future",
            "lead",
            "tomorrow"
        ]
    )
]

check(
    "No explicitly future-labelled features",
    len(suspicious) == 0,
    str(suspicious)
)

check(
    "Target excluded from feature matrix",
    "target" not in features
)

check(
    "Target date excluded from features",
    "target_date" not in features
)

check(
    "Split label excluded from features",
    "split" not in features
)

# A feature-name check alone does not prove
# that feature engineering is leakage-free.

review(
    "Preprocessing source-code audit",
    "Verify causal imputation and training-only "
    "fitting directly in Stage 03 source code."
)

review(
    "Model-fitting source-code audit",
    "Verify fold-specific scalers, model fitting "
    "and hyperparameter selection in model scripts."
)


# ============================================================
# 6. RECONSTRUCT SELECTED CAUSAL FEATURES
# ============================================================

print("\n--- CAUSAL FEATURE RECONSTRUCTION ---")

calendar = master.set_index(
    "date"
).sort_index()

daily_index = pd.date_range(
    calendar.index.min(),
    calendar.index.max(),
    freq="D"
)

check(
    "Master dataset has daily calendar",
    calendar.index.equals(daily_index)
)

source = preprocessed.set_index(
    "date"
).sort_index()

pm = source["pm25_imputed"]

expected_features = {
    "pm25_current": pm
}

# Historical lag features

for lag in [1, 2, 3, 7, 14, 30]:

    expected_features[
        f"pm25_lag_{lag}"
    ] = pm.shift(lag)

# Trailing rolling statistics

for window in [3, 7, 14, 30]:

    rolling = pm.rolling(window)

    expected_features[
        f"pm25_roll_mean_{window}"
    ] = rolling.mean()

    expected_features[
        f"pm25_roll_min_{window}"
    ] = rolling.min()

    expected_features[
        f"pm25_roll_max_{window}"
    ] = rolling.max()

# Historical pollution changes

for lag in [1, 3, 7]:

    expected_features[
        f"pm25_change_{lag}"
    ] = pm - pm.shift(lag)

# Missing-data indicators

missing = source["pm25_missing"]

expected_features[
    "pm25_missing_current"
] = missing

expected_features[
    "gap_age_current"
] = source["gap_age"]

for lag in [1, 2, 3, 7, 14, 30]:

    expected_features[
        f"pm25_missing_lag_{lag}"
    ] = missing.shift(lag)

# Historical observation reliability

for window in [3, 7, 14, 30]:

    expected_features[
        f"observed_fraction_{window}"
    ] = (
        1 - missing.rolling(window).mean()
    )

feature_rows = []

for feature, expected in expected_features.items():

    if feature not in features:

        continue

    actual = df[feature].to_numpy(
        dtype=float
    )

    reconstructed = expected.reindex(
        df["date"]
    ).to_numpy(dtype=float)

    matched = np.allclose(
        actual,
        reconstructed,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=False
    )

    max_difference = np.nanmax(
        np.abs(
            actual - reconstructed
        )
    )

    feature_rows.append({
        "Feature": feature,
        "Matched": matched,
        "Maximum_Difference":
            max_difference
    })

    check(
        f"Causal reconstruction: {feature}",
        matched,
        f"Max difference={max_difference:.8f}"
    )

feature_audit = pd.DataFrame(feature_rows)

feature_audit.to_csv(
    TABLES / "03_causal_feature_audit.csv",
    index=False
)


# ============================================================
# 7. RECONSTRUCT FIVE CHRONOLOGICAL FOLDS
# ============================================================

print("\n--- EXPANDING-WINDOW VALIDATION ---")

training_calendar = pd.date_range(
    train["date"].min(),
    train["date"].max(),
    freq="D"
)

blocks = np.array_split(
    training_calendar.to_numpy(),
    6
)

fold_rows = []
fold_datasets = {}

for fold in range(1, 6):

    fold_start = pd.Timestamp(
        blocks[fold][0]
    )

    fold_end = pd.Timestamp(
        blocks[fold][-1]
    )

    fold_train = train[
        train["target_date"] < fold_start
    ].copy()

    fold_val = train[
        (train["date"] >= fold_start)
        & (
            train["target_date"]
            <= fold_end
        )
    ].copy()

    fold_datasets[fold] = (
        fold_train,
        fold_val
    )

    temporal_valid = (
        fold_train["target_date"].max()
        < fold_val["date"].min()
    )

    check(
        f"Fold {fold} chronological separation",
        temporal_valid,
        f"Train={len(fold_train)}, "
        f"Validation={len(fold_val)}"
    )

    fold_rows.append({
        "Fold": fold,

        "Train_Samples":
            len(fold_train),

        "Validation_Samples":
            len(fold_val),

        "Train_Start":
            fold_train["date"].min(),

        "Train_Target_End":
            fold_train["target_date"].max(),

        "Validation_Start":
            fold_val["date"].min(),

        "Validation_End":
            fold_val["target_date"].max(),

        "Temporal_Separation":
            temporal_valid
    })

fold_table = pd.DataFrame(fold_rows)

fold_table.to_csv(
    TABLES / "04_reconstructed_folds.csv",
    index=False
)

expected_train = [
    228, 435, 669, 842, 1039
]

expected_val = [
    206, 233, 172, 196, 231
]

check(
    "Original training fold counts reproduced",
    fold_table[
        "Train_Samples"
    ].tolist() == expected_train
)

check(
    "Original validation fold counts reproduced",
    fold_table[
        "Validation_Samples"
    ].tolist() == expected_val
)

print(fold_table.to_string(index=False))


# ============================================================
# 8. LOAD SAVED MODEL PREDICTIONS
# ============================================================

def load_predictions(model, split):

    prefix = MODEL_FILES[model]

    candidates = [
        PRED / (
            f"{prefix}_H1_{split}_Predictions.csv"
        ),

        PRED / (
            f"{prefix}_H1_All_Predictions.csv"
        )
    ]

    path = next(
        (
            p for p in candidates
            if p.exists()
        ),
        None
    )

    if path is None:

        raise FileNotFoundError(
            f"Missing predictions: "
            f"{model}, {split}"
        )

    data = pd.read_csv(path)

    if "split" in data.columns:

        data = data[
            data["split"]
            .astype(str)
            .str.lower()
            .eq(split)
        ].copy()

    data["date"] = pd.to_datetime(
        data["date"]
    )

    data["target_date"] = pd.to_datetime(
        data["target_date"]
    )

    return data[[
        "date",
        "target_date",
        "Actual",
        "Predicted"
    ]].sort_values(
        "target_date"
    ).reset_index(drop=True)


# ============================================================
# 9. VERIFY IDENTICAL EVALUATION SAMPLES
# ============================================================

print("\n--- MODEL PREDICTION ALIGNMENT ---")

aligned_datasets = {}

metric_rows = []

for split in ["validation", "test"]:

    expected = splits[split][[
        "date",
        "target_date",
        "target"
    ]].rename(columns={
        "target": "Actual"
    })

    aligned = expected.copy()

    for model in MODEL_FILES:

        prediction = load_predictions(
            model,
            split
        )

        check(
            f"{model}: {split} sample count",
            len(prediction)
            == EXPECTED_COUNTS[split],
            str(len(prediction))
        )

        check(
            f"{model}: {split} unique dates",
            prediction["target_date"].is_unique
        )

        prediction = prediction.rename(
            columns={
                "Actual": "Model_Actual",
                "Predicted": model
            }
        )

        aligned = aligned.merge(
            prediction,
            on=["date", "target_date"],
            how="left",
            validate="one_to_one"
        )

        check(
            f"{model}: {split} date alignment",
            aligned[model].notna().all()
        )

        check(
            f"{model}: {split} actual alignment",
            np.allclose(
                aligned["Actual"],
                aligned["Model_Actual"],
                equal_nan=False
            )
        )

        aligned = aligned.drop(
            columns="Model_Actual"
        )

        if aligned[model].notna().all():

            metric_rows.append({
                "Model": model,
                "Split": split,

                **calculate_metrics(
                    aligned["Actual"],
                    aligned[model]
                )
            })

    aligned_datasets[split] = aligned

    aligned.to_csv(
        TABLES / (
            f"05_aligned_{split}.csv"
        ),
        index=False
    )

performance = pd.DataFrame(metric_rows)

performance.to_csv(
    TABLES / "06_verified_performance.csv",
    index=False
)

print("\n--- VERIFIED MODEL PERFORMANCE ---")

print(
    performance.round(4)
    .to_string(index=False)
)


# ============================================================
# 10. PERSISTENCE CROSS-VALIDATION
# ============================================================

print("\n--- PERSISTENCE CV REPRODUCTION ---")

persistence_rows = []

for fold, (_, fold_val) in fold_datasets.items():

    persistence_rows.append({
        "Model": "Persistence",
        "Fold": fold,

        **calculate_metrics(
            fold_val["target"],
            fold_val["pm25_current"]
        )
    })

persistence_cv = pd.DataFrame(
    persistence_rows
)

persistence_cv.to_csv(
    TABLES / "07_persistence_cv.csv",
    index=False
)

print(
    persistence_cv.round(4)
    .to_string(index=False)
)


# ============================================================
# 11. INVENTORY EXISTING CROSS-VALIDATION FILES
# ============================================================

print("\n--- EXISTING CROSS-VALIDATION FILES ---")

# Discover existing files rather than assuming
# that every earlier script used identical names.

inventory_rows = []

for folder in [
    ROOT / "tables",
    ROOT / "predictions"
]:

    for path in sorted(
        folder.rglob("*.csv")
    ):

        if TABLES in path.parents:

            continue

        relative = str(
            path.relative_to(ROOT)
        )

        name = relative.lower()

        excluded = [
            "upsampling",
            "fusion",
            "delta",
            "gara_net_v3",
            "gara_net_v4",
            "gara_net_v5",
            "marf"
        ]

        if any(
            item in name
            for item in excluded
        ):

            continue

        if not any(
            item in path.name.lower()
            for item in [
                "cv",
                "fold",
                "search",
                "oof",
                "overview",
                "ablation",
                "computational"
            ]
        ):

            continue

        try:

            content = pd.read_csv(path)

            fold_columns = [
                c for c in content.columns
                if "fold" in c.lower()
            ]

            rmse_columns = [
                c for c in content.columns
                if "rmse" in c.lower()
            ]

            inventory_rows.append({
                "File": relative,

                "Rows": len(content),

                "Fold_Columns":
                    ", ".join(fold_columns),

                "RMSE_Columns":
                    ", ".join(rmse_columns),

                "All_Columns":
                    ", ".join(content.columns)
            })

        except Exception as exc:

            print(
                f"Could not inspect "
                f"{path.name}: {exc}"
            )

inventory = pd.DataFrame(
    inventory_rows
)

inventory.to_csv(
    TABLES / "08_existing_cv_inventory.csv",
    index=False
)

print(
    f"Relevant saved files found: "
    f"{len(inventory)}"
)

if not inventory.empty:

    print(
        inventory[[
            "File",
            "Rows",
            "Fold_Columns",
            "RMSE_Columns"
        ]].to_string(index=False)
    )


# ============================================================
# 12. PRELIMINARY CROSS-VALIDATION SUMMARY
# ============================================================

# These values are from previous model-development
# outputs, not newly recalculated results.
#
# Their evaluation samples are not necessarily
# identical. They must not be treated as a
# fully matched comparison.

cv_summary = pd.DataFrame([
    {
        "Model": "Persistence",
        "CV_Folds": 5,
        "Mean_RMSE":
            persistence_cv["RMSE"].mean(),
        "RMSE_SD":
            persistence_cv["RMSE"].std(ddof=1),
        "Status": "Recalculated"
    },

    {
        "Model": "Ridge Regression",
        "CV_Folds": 5,
        "Mean_RMSE": 23.2673,
        "RMSE_SD": np.nan,
        "Status": "Previously reported"
    },

    {
        "Model": "Random Forest",
        "CV_Folds": 5,
        "Mean_RMSE": 23.2929,
        "RMSE_SD": np.nan,
        "Status": "Previously reported"
    },

    {
        "Model": "LSTM",
        "CV_Folds": 5,
        "Mean_RMSE": 26.5997,
        "RMSE_SD": np.nan,
        "Status": "Previously reported"
    },

    {
        "Model": "GARA-Net V2",
        "CV_Folds": 4,
        "Mean_RMSE": 22.793371,
        "RMSE_SD": 3.776547,
        "Status": "Previously reported meta-CV"
    }
])

cv_summary.to_csv(
    TABLES / "09_preliminary_cv_summary.csv",
    index=False
)

review(
    "GARA-Net V2 repeated evaluation",
    "Four meta-validation folds reported. "
    "At least five comparable evaluations "
    "are required for assignment compliance."
)

review(
    "Matched cross-validation comparison",
    "Base-model and meta-model fold scores "
    "must be evaluated on common dates."
)

review(
    "Cross-validation model-selection bias",
    "Previously selected hyperparameters may "
    "make development CV results optimistic."
)

review(
    "Independent holdout status",
    "Validation and test results have already "
    "been inspected during model development."
)

review(
    "Measurement units",
    "Verify whether PM2.5 represents "
    "concentration or AQI."
)

print("\n--- PRELIMINARY CV SUMMARY ---")

print(
    cv_summary.round(4)
    .to_string(index=False)
)


# ============================================================
# 13. VISUALIZE DATA SPLITS
# ============================================================

colors = [
    "#2563EB",
    "#D97706",
    "#059669"
]

plt.figure(figsize=(10, 5))

bars = plt.bar(
    split_table["Split"],
    split_table["Samples"],
    color=colors
)

for bar in bars:

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 15,
        str(int(bar.get_height())),
        ha="center"
    )

plt.ylabel("Forecasting Samples")
plt.title("Chronological Dataset Partition")
plt.ylim(0, 1450)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "01_dataset_partition.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. VISUALIZE CHRONOLOGICAL SPLITS
# ============================================================

plt.figure(figsize=(15, 6))

for (split, part), color in zip(
    splits.items(),
    colors
):

    plt.plot(
        part["target_date"],
        part["target"],
        label=split.title(),
        color=color,
        linewidth=0.8
    )

plt.xlabel("Target Date")
plt.ylabel("PM2.5 Dataset Value")
plt.title("Chronological Training, Validation and Test Sets")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "02_chronological_split.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. VISUALIZE EXPANDING-WINDOW FOLDS
# ============================================================

import matplotlib.dates as mdates

fig, ax = plt.subplots(
    figsize=(14, 6)
)

for _, row in fold_table.iterrows():

    fold = int(row["Fold"])

    train_start = mdates.date2num(
        row["Train_Start"]
    )

    train_end = mdates.date2num(
        row["Train_Target_End"]
    )

    val_start = mdates.date2num(
        row["Validation_Start"]
    )

    val_end = mdates.date2num(
        row["Validation_End"]
    )

    ax.barh(
        fold,
        train_end - train_start + 1,
        left=train_start,
        height=0.55,
        color="#2563EB",
        label="Training" if fold == 1 else ""
    )

    ax.barh(
        fold,
        val_end - val_start + 1,
        left=val_start,
        height=0.55,
        color="#D97706",
        label="Validation" if fold == 1 else ""
    )

ax.set_yticks(
    range(1, 6)
)

ax.set_yticklabels([
    f"Fold {i}"
    for i in range(1, 6)
])

ax.invert_yaxis()

ax.xaxis_date()

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%b %Y")
)

ax.set_xlabel("Calendar Time")

ax.set_title(
    "Five-Fold Expanding-Window Cross-Validation"
)

ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.autofmt_xdate()
plt.tight_layout()

plt.savefig(
    FIGURES / "03_expanding_window_cv.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. VISUALIZE VERIFIED PERFORMANCE
# ============================================================

for metric in ["RMSE", "R2"]:

    plot_data = performance.pivot(
        index="Model",
        columns="Split",
        values=metric
    ).reindex(MODEL_FILES.keys())

    plot_data[[
        "validation",
        "test"
    ]].plot(
        kind="bar",
        figsize=(12, 6),
        color=[
            "#2563EB",
            "#D97706"
        ]
    )

    plt.ylabel(metric)
    plt.xlabel("")

    plt.title(
        f"Verified Validation and Test {metric}"
    )

    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES / (
            f"04_verified_{metric}.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# 17. SAVE COMPLETE AUDIT
# ============================================================

audit_table = pd.DataFrame(AUDIT)

audit_table.to_csv(
    TABLES / "10_complete_validation_audit.csv",
    index=False
)

counts = audit_table[
    "Status"
].value_counts()

passed = int(counts.get("PASS", 0))
failed = int(counts.get("FAIL", 0))
pending = int(counts.get("REVIEW", 0))

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Passed", "Failed", "Requires Review"],
    [passed, failed, pending],
    color=[
        "#059669",
        "#DC2626",
        "#D97706"
    ]
)

for bar in bars:

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        str(int(bar.get_height())),
        ha="center"
    )

plt.ylabel("Number of Checks")
plt.title("Validation Audit Status")
plt.tight_layout()

plt.savefig(
    FIGURES / "05_audit_status.png",
    dpi=300
)

plt.close()


# ============================================================
# 18. FINAL AUDIT OVERVIEW
# ============================================================

runtime = (
    time.perf_counter() - START
)

overview = pd.DataFrame([{
    "Total_Checks": len(audit_table),
    "Passed": passed,
    "Failed": failed,
    "Requires_Review": pending,
    "Forecast_Horizon": 1,
    "Total_Samples": len(df),
    "Training_Samples": len(train),
    "Validation_Samples": len(validation),
    "Test_Samples": len(test),
    "Features": len(features),
    "Runtime_Seconds": runtime
}])

overview.to_csv(
    TABLES / "11_final_audit_overview.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL VALIDATION AUDIT")
print("=" * 75)

print("Total checks:", len(audit_table))
print("Passed:", passed)
print("Failed:", failed)
print("Requires review:", pending)

if failed:

    print("\n--- FAILED CHECKS ---")

    print(
        audit_table[
            audit_table["Status"] == "FAIL"
        ].to_string(index=False)
    )

print("\n--- ITEMS REQUIRING REVIEW ---")

print(
    audit_table[
        audit_table["Status"] == "REVIEW"
    ].to_string(index=False)
)

print("\n--- VERIFIED PERFORMANCE ---")

print(
    performance.round(4)
    .to_string(index=False)
)

print("\n--- PRELIMINARY CV RESULTS ---")

print(
    cv_summary.round(4)
    .to_string(index=False)
)

print(
    "\nRuntime:",
    round(runtime, 2),
    "seconds"
)

print("\nTables saved to:", TABLES)
print("Figures saved to:", FIGURES)

print("\nNo models retrained.")
print("Original datasets unchanged.")
print("Original predictions unchanged.")

if failed == 0:

    print(
        "\nAUTOMATED VALIDATION CHECKS PASSED."
    )

    print(
        "Manual review and repeated evaluation "
        "are still required."
    )

else:

    print(
        "\nAUDIT COMPLETED WITH FAILED CHECKS."
    )

    print(
        "Resolve discrepancies before "
        "proceeding to Stage 10B."
    )