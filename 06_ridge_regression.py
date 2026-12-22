
# ============================================================
# MACHINE LEARNING - COMPLEX ENGINEERING PROBLEM
# Project: Karachi Air Quality (PM2.5) Forecasting
# Stage 06: Ridge Regression - One-Day Horizon
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from time import perf_counter

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import pearsonr

# ------------------------------------------------------------
# 1. Project paths and configuration
# ------------------------------------------------------------

ROOT = Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")

OUTPUT = ROOT / "Karachi_CEP_Results"

PROCESSED = OUTPUT / "processed_data"

DATA_PATH = PROCESSED / "Karachi_Forecasting_H1.csv"

FEATURE_PATH = PROCESSED / "Feature_Columns.csv"

DICTIONARY_PATH = (
    OUTPUT / "tables" / "Feature_Engineering"
    / "01_feature_dictionary.csv"
)

BASELINE_PATH = (
    OUTPUT / "predictions"
    / "Persistence_H1_All_Predictions.csv"
)

CV_PATH = (
    OUTPUT / "tables" / "Persistence"
    / "07_expanding_window_cv.csv"
)

FIGURES = OUTPUT / "figures" / "Ridge"
TABLES = OUTPUT / "tables" / "Ridge"
PREDICTIONS = OUTPUT / "predictions"
MODELS = OUTPUT / "models"

for folder in [FIGURES, TABLES, PREDICTIONS, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Ridge Regression"

HORIZON = 1

SPLITS = ["train", "validation", "test"]

ALPHAS = [
    0.001, 0.01, 0.1, 0.5,
    1, 5, 10, 25, 50,
    100, 250, 500, 1000
]

# ------------------------------------------------------------
# 2. Load datasets
# ------------------------------------------------------------

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 06 - RIDGE REGRESSION")
print("FORECAST HORIZON: 1 DAY")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df["target_date"] = pd.to_datetime(
    df["target_date"]
)

df = df.sort_values("date").reset_index(drop=True)

feature_columns = pd.read_csv(
    FEATURE_PATH
)["Feature"].tolist()

feature_dictionary = pd.read_csv(
    DICTIONARY_PATH
)

baseline = pd.read_csv(BASELINE_PATH)

baseline["date"] = pd.to_datetime(
    baseline["date"]
)

baseline["target_date"] = pd.to_datetime(
    baseline["target_date"]
)

baseline = baseline.sort_values(
    "date"
).reset_index(drop=True)

cv_boundaries = pd.read_csv(CV_PATH)

for column in [
    "Validation_Start",
    "Validation_End",
    "Train_Target_End"
]:

    cv_boundaries[column] = pd.to_datetime(
        cv_boundaries[column]
    )

print("\nForecasting dataset shape:", df.shape)

print("Available input features:",
      len(feature_columns))

# ------------------------------------------------------------
# 3. Verify data integrity
# ------------------------------------------------------------

assert len(feature_columns) == 107

assert len(feature_columns) == len(
    set(feature_columns)
)

assert df["date"].is_monotonic_increasing

assert not df["date"].duplicated().any()

assert not df["target_date"].duplicated().any()

assert df["target"].notna().all()

assert np.isfinite(
    df[feature_columns].to_numpy(dtype=float)
).all()

assert (
    df["target_date"] - df["date"]
    == pd.Timedelta(days=1)
).all()

for column in feature_columns:

    assert not column.startswith("target")

    assert column not in [
        "date",
        "split",
        "pm25_observed",
        "feature_ready"
    ]

# Confirm exact alignment with persistence predictions

assert len(df) == len(baseline)

assert df["date"].equals(baseline["date"])

assert df["target_date"].equals(
    baseline["target_date"]
)

assert df["split"].equals(baseline["split"])

np.testing.assert_allclose(
    df["target"],
    baseline["Actual"]
)

print("Persistence alignment: PASSED")

# ------------------------------------------------------------
# 4. Chronological dataset partitions
# ------------------------------------------------------------

train = df.loc[
    df["split"] == "train"
].copy()

validation = df.loc[
    df["split"] == "validation"
].copy()

test = df.loc[
    df["split"] == "test"
].copy()

assert train["target_date"].max() < (
    validation["date"].min()
)

assert validation["target_date"].max() < (
    test["date"].min()
)

print("\n--- DATASET DISTRIBUTION ---")

print("Training samples:", len(train))

print("Validation samples:", len(validation))

print("Testing samples:", len(test))

# ------------------------------------------------------------
# 5. Define feature configurations
# ------------------------------------------------------------

def get_features(categories):

    selected = feature_dictionary.loc[
        feature_dictionary["Category"].isin(
            categories
        ),
        "Feature"
    ].tolist()

    return [
        column for column in feature_columns
        if column in selected
    ]


F1 = get_features([
    "PM2.5 History"
])

F2 = get_features([
    "PM2.5 History",
    "Rolling Statistics",
    "Pollution Dynamics"
])

F3 = get_features([
    "PM2.5 History",
    "Rolling Statistics",
    "Pollution Dynamics",
    "Cyclical Time"
])

F4 = get_features([
    "PM2.5 History",
    "Rolling Statistics",
    "Pollution Dynamics",
    "Cyclical Time",
    "Current Weather"
])

excluded_categories = [
    "Missing-Data Indicators",
    "Data Reliability"
]

excluded_features = get_features(
    excluded_categories
)

F5 = [
    column for column in feature_columns
    if column not in excluded_features
]

F6 = feature_columns.copy()

FEATURE_SETS = {
    "F1": F1,
    "F2": F2,
    "F3": F3,
    "F4": F4,
    "F5": F5,
    "F6": F6
}

FEATURE_DESCRIPTIONS = {
    "F1": "PM2.5 history",
    "F2": "History + rolling + dynamics",
    "F3": "F2 + cyclical time",
    "F4": "F3 + current weather",
    "F5": "All except missing-data features",
    "F6": "All features"
}

feature_set_records = []

print("\n--- FEATURE CONFIGURATIONS ---")

for name, columns in FEATURE_SETS.items():

    print(
        name,
        ":",
        len(columns),
        "features -",
        FEATURE_DESCRIPTIONS[name]
    )

    assert len(columns) > 0

    feature_set_records.append({
        "Feature_Set": name,
        "Description": FEATURE_DESCRIPTIONS[name],
        "Feature_Count": len(columns),
        "Features": ", ".join(columns)
    })

pd.DataFrame(feature_set_records).to_csv(
    TABLES / "01_feature_configurations.csv",
    index=False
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
        (actual - actual.mean()) ** 2
    )

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 and n > 1
        else np.nan
    )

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

    smape = np.mean(
        np.divide(
            2 * np.abs(errors),
            denominator,
            out=np.zeros_like(errors),
            where=denominator != 0
        )
    ) * 100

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


def forecast_skill(model_rmse, baseline_rmse):

    if baseline_rmse > 0:

        return 1 - model_rmse / baseline_rmse

    return np.nan


# ------------------------------------------------------------
# 7. Define Ridge Regression pipeline
# ------------------------------------------------------------

def build_model(alpha):

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "ridge",
            Ridge(
                alpha=float(alpha),
                fit_intercept=True,
                solver="svd"
            )
        )
    ])


# StandardScaler is fitted independently inside
# each chronological training fold.

# ------------------------------------------------------------
# 8. Reconstruct identical CV folds from Stage 5
# ------------------------------------------------------------

folds = []

print("\n--- CHRONOLOGICAL CV FOLDS ---")

for _, row in cv_boundaries.iterrows():

    fold_number = int(row["Fold"])

    fold_start = row["Validation_Start"]

    fold_end = row["Validation_End"]

    fold_train = train.loc[
        train["target_date"] < fold_start
    ].copy()

    fold_validation = train.loc[
        (train["date"] >= fold_start)
        & (train["target_date"] <= fold_end)
    ].copy()

    assert len(fold_train) == int(
        row["Train_Samples"]
    )

    assert len(fold_validation) == int(
        row["Samples"]
    )

    assert (
        fold_train["target_date"].max()
        < fold_validation["date"].min()
    )

    folds.append({
        "Fold": fold_number,
        "Train": fold_train,
        "Validation": fold_validation,
        "Baseline_RMSE": float(row["RMSE"]),
        "Baseline_MAE": float(row["MAE"])
    })

    print(
        f"Fold {fold_number}: "
        f"Train={len(fold_train)}, "
        f"Validation={len(fold_validation)}"
    )

assert len(folds) == 5

# ------------------------------------------------------------
# 9. Hyperparameter and feature-set search
# ------------------------------------------------------------

print("\n--- RIDGE HYPERPARAMETER OPTIMIZATION ---")

print(
    "Total configurations:",
    len(FEATURE_SETS) * len(ALPHAS)
)

print(
    "Total CV model fits:",
    len(FEATURE_SETS) * len(ALPHAS) * len(folds)
)

search_records = []

fold_records = []

search_start = perf_counter()

for feature_set, columns in FEATURE_SETS.items():

    print("\nTesting feature set:", feature_set)

    for alpha in ALPHAS:

        current_fold_metrics = []

        for fold in folds:

            fold_train = fold["Train"]

            fold_validation = fold["Validation"]

            X_train = fold_train[columns]

            y_train = fold_train["target"]

            X_val = fold_validation[columns]

            y_val = fold_validation["target"]

            model = build_model(alpha)

            start = perf_counter()

            model.fit(X_train, y_train)

            fit_time = perf_counter() - start

            predicted = model.predict(X_val)

            metrics = calculate_metrics(
                y_val,
                predicted
            )

            record = {
                "Feature_Set": feature_set,
                "Feature_Count": len(columns),
                "Alpha": alpha,
                "Fold": fold["Fold"],
                "Train_Samples": len(fold_train),
                **metrics,
                "Baseline_RMSE": fold["Baseline_RMSE"],
                "Forecast_Skill": forecast_skill(
                    metrics["RMSE"],
                    fold["Baseline_RMSE"]
                ),
                "Training_Time_Seconds": fit_time
            }

            fold_records.append(record)

            current_fold_metrics.append(record)

        fold_df = pd.DataFrame(
            current_fold_metrics
        )

        search_records.append({
            "Feature_Set": feature_set,
            "Feature_Count": len(columns),
            "Alpha": alpha,
            "Mean_CV_MAE": fold_df["MAE"].mean(),
            "Mean_CV_RMSE": fold_df["RMSE"].mean(),
            "Std_CV_RMSE": fold_df["RMSE"].std(),
            "Mean_CV_R2": fold_df["R2"].mean(),
            "Mean_CV_MAPE": fold_df["MAPE"].mean(),
            "Mean_CV_Skill": (
                fold_df["Forecast_Skill"].mean()
            ),
            "Mean_Training_Time_Seconds": (
                fold_df["Training_Time_Seconds"].mean()
            )
        })

        print(
            f"  Alpha={alpha:<8} "
            f"Mean CV RMSE="
            f"{fold_df['RMSE'].mean():.4f}"
        )

search_time = perf_counter() - search_start

search_results = pd.DataFrame(
    search_records
).sort_values([
    "Mean_CV_RMSE",
    "Feature_Count",
    "Alpha"
]).reset_index(drop=True)

search_results.insert(
    0,
    "Rank",
    np.arange(1, len(search_results) + 1)
)

all_fold_results = pd.DataFrame(fold_records)

search_results.to_csv(
    TABLES / "02_hyperparameter_search.csv",
    index=False
)

all_fold_results.to_csv(
    TABLES / "03_all_cv_fold_results.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Select best configuration using CV only
# ------------------------------------------------------------

best = search_results.iloc[0]

BEST_SET = str(best["Feature_Set"])

BEST_ALPHA = float(best["Alpha"])

SELECTED_FEATURES = FEATURE_SETS[BEST_SET]

print("\n--- TOP 10 RIDGE CONFIGURATIONS ---")

print(
    search_results[[
        "Rank",
        "Feature_Set",
        "Feature_Count",
        "Alpha",
        "Mean_CV_MAE",
        "Mean_CV_RMSE",
        "Std_CV_RMSE",
        "Mean_CV_R2"
    ]]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n--- SELECTED CONFIGURATION ---")

print("Feature set:", BEST_SET)

print("Description:",
      FEATURE_DESCRIPTIONS[BEST_SET])

print("Number of features:",
      len(SELECTED_FEATURES))

print("Optimal alpha:", BEST_ALPHA)

print(
    "Mean CV RMSE:",
    round(best["Mean_CV_RMSE"], 4)
)

print(
    "CV RMSE standard deviation:",
    round(best["Std_CV_RMSE"], 4)
)

print(
    "Hyperparameter search time:",
    round(search_time, 4),
    "seconds"
)

pd.DataFrame({
    "Feature": SELECTED_FEATURES
}).to_csv(
    TABLES / "04_selected_features.csv",
    index=False
)

# ------------------------------------------------------------
# 11. Best configuration for each feature set
# ------------------------------------------------------------

best_by_set = (
    search_results
    .sort_values("Mean_CV_RMSE")
    .groupby("Feature_Set", as_index=False)
    .first()
    .sort_values("Feature_Set")
)

best_by_set["Description"] = (
    best_by_set["Feature_Set"]
    .map(FEATURE_DESCRIPTIONS)
)

best_by_set.to_csv(
    TABLES / "05_feature_set_comparison.csv",
    index=False
)

print("\n--- FEATURE SET COMPARISON ---")

print(
    best_by_set[[
        "Feature_Set",
        "Feature_Count",
        "Alpha",
        "Mean_CV_MAE",
        "Mean_CV_RMSE",
        "Mean_CV_R2"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 12. Preliminary missing-data feature ablation
# ------------------------------------------------------------

f5_best = best_by_set.loc[
    best_by_set["Feature_Set"] == "F5"
].iloc[0]

f6_best = best_by_set.loc[
    best_by_set["Feature_Set"] == "F6"
].iloc[0]

ablation_records = []

# Compare both separately optimized configurations
# and configurations using identical alpha values.

for alpha in ALPHAS:

    f5 = search_results.loc[
        (search_results["Feature_Set"] == "F5")
        & (search_results["Alpha"] == alpha)
    ].iloc[0]

    f6 = search_results.loc[
        (search_results["Feature_Set"] == "F6")
        & (search_results["Alpha"] == alpha)
    ].iloc[0]

    ablation_records.append({
        "Alpha": alpha,
        "Without_Missing_Features_RMSE": (
            f5["Mean_CV_RMSE"]
        ),
        "With_Missing_Features_RMSE": (
            f6["Mean_CV_RMSE"]
        ),
        "RMSE_Reduction_Percentage": (
            1 - f6["Mean_CV_RMSE"]
            / f5["Mean_CV_RMSE"]
        ) * 100
    })

ablation = pd.DataFrame(ablation_records)

ablation.to_csv(
    TABLES / "06_missing_feature_ablation.csv",
    index=False
)

print("\n--- PRELIMINARY MISSING-FEATURE ABLATION ---")

print(
    "Best CV RMSE without missing-data features:",
    round(f5_best["Mean_CV_RMSE"], 4)
)

print(
    "Best CV RMSE with missing-data features:",
    round(f6_best["Mean_CV_RMSE"], 4)
)

print(
    "Optimized RMSE reduction:",
    round(
        (
            1 - f6_best["Mean_CV_RMSE"]
            / f5_best["Mean_CV_RMSE"]
        ) * 100,
        4
    ),
    "%"
)

# ------------------------------------------------------------
# 13. Selected configuration CV performance
# ------------------------------------------------------------

selected_cv = all_fold_results.loc[
    (all_fold_results["Feature_Set"] == BEST_SET)
    & (all_fold_results["Alpha"] == BEST_ALPHA)
].copy()

selected_cv = selected_cv.sort_values("Fold")

selected_cv.to_csv(
    TABLES / "07_selected_model_cv.csv",
    index=False
)

cv_summary = selected_cv[[
    "MAE",
    "RMSE",
    "R2",
    "MAPE",
    "MBE",
    "Forecast_Skill"
]].agg(["mean", "std"]).T

cv_summary.columns = [
    "Mean",
    "Standard_Deviation"
]

cv_summary.to_csv(
    TABLES / "08_cross_validation_summary.csv"
)

print("\n--- SELECTED MODEL CV PERFORMANCE ---")

print(
    selected_cv[[
        "Fold",
        "Train_Samples",
        "Samples",
        "MAE",
        "RMSE",
        "R2",
        "Baseline_RMSE",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\nCross-validation summary:")

print(cv_summary.round(4))

# ------------------------------------------------------------
# 14. Train final Ridge Regression model
# ------------------------------------------------------------

# Model configuration is now locked.
# Fit on original training data only.

final_model = build_model(BEST_ALPHA)

X_train = train[SELECTED_FEATURES]

y_train = train["target"]

start = perf_counter()

final_model.fit(X_train, y_train)

training_time = perf_counter() - start

print("\n--- FINAL MODEL TRAINING ---")

print("Training samples:", len(X_train))

print("Selected features:",
      len(SELECTED_FEATURES))

print("Selected alpha:", BEST_ALPHA)

print(
    "Final model training time:",
    round(training_time, 6),
    "seconds"
)

# ------------------------------------------------------------
# 15. Generate final predictions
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

start = perf_counter()

results["Predicted"] = final_model.predict(
    df[SELECTED_FEATURES]
)

prediction_time = perf_counter() - start

results["Model"] = MODEL_NAME

results["Horizon_Days"] = HORIZON

results["Persistence_Predicted"] = (
    baseline["Predicted"].to_numpy()
)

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

results["Persistence_Residual"] = (
    results["Persistence_Predicted"]
    - results["Actual"]
)

results["Persistence_Absolute_Error"] = (
    results["Persistence_Residual"].abs()
)

results["Persistence_Squared_Error"] = (
    results["Persistence_Residual"] ** 2
)

results["Origin_Status"] = np.where(
    results["pm25_missing_current"] == 0,
    "Observed",
    "Imputed"
)

# ------------------------------------------------------------
# 16. Evaluate all dataset partitions
# ------------------------------------------------------------

performance_records = []

comparison_records = []

for split in SPLITS:

    subset = results.loc[
        results["split"] == split
    ]

    metrics = calculate_metrics(
        subset["Actual"],
        subset["Predicted"]
    )

    baseline_metrics = calculate_metrics(
        subset["Actual"],
        subset["Persistence_Predicted"]
    )

    skill = forecast_skill(
        metrics["RMSE"],
        baseline_metrics["RMSE"]
    )

    performance_records.append({
        "Model": MODEL_NAME,
        "Horizon_Days": HORIZON,
        "Split": split,
        **metrics,
        "Forecast_Skill": skill
    })

    comparison_records.append({
        "Split": split,
        "Samples": len(subset),
        "Persistence_MAE": baseline_metrics["MAE"],
        "Ridge_MAE": metrics["MAE"],
        "Persistence_RMSE": baseline_metrics["RMSE"],
        "Ridge_RMSE": metrics["RMSE"],
        "Persistence_R2": baseline_metrics["R2"],
        "Ridge_R2": metrics["R2"],
        "MAE_Reduction_Percentage": (
            1 - metrics["MAE"]
            / baseline_metrics["MAE"]
        ) * 100,
        "RMSE_Reduction_Percentage": skill * 100,
        "Forecast_Skill": skill
    })

performance = pd.DataFrame(
    performance_records
)

comparison = pd.DataFrame(
    comparison_records
)

performance.to_csv(
    TABLES / "09_ridge_performance.csv",
    index=False
)

comparison.to_csv(
    TABLES / "10_persistence_comparison.csv",
    index=False
)

print("\n--- RIDGE REGRESSION PERFORMANCE ---")

print(
    performance[[
        "Split",
        "Samples",
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
        "sMAPE",
        "MBE",
        "Pearson_r",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

print("\n--- RIDGE VS PERSISTENCE ---")

print(
    comparison[[
        "Split",
        "Persistence_RMSE",
        "Ridge_RMSE",
        "RMSE_Reduction_Percentage",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 17. Coefficient-based explainability
# ------------------------------------------------------------

ridge = final_model.named_steps["ridge"]

scaler = final_model.named_steps["scaler"]

coefficients = pd.DataFrame({
    "Feature": SELECTED_FEATURES,
    "Standardized_Coefficient": ridge.coef_,
    "Absolute_Coefficient": np.abs(ridge.coef_),
    "Original_Scale_Coefficient": (
        ridge.coef_ / scaler.scale_
    )
})

coefficients = coefficients.merge(
    feature_dictionary[[
        "Feature",
        "Category",
        "Description"
    ]],
    on="Feature",
    how="left"
)

coefficients = coefficients.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

coefficients.to_csv(
    TABLES / "11_ridge_coefficients.csv",
    index=False
)

category_importance = (
    coefficients.groupby("Category")[
        "Absolute_Coefficient"
    ]
    .agg(["sum", "mean", "count"])
    .reset_index()
    .rename(columns={
        "sum": "Total_Absolute_Coefficient",
        "mean": "Mean_Absolute_Coefficient",
        "count": "Feature_Count"
    })
)

total_importance = category_importance[
    "Total_Absolute_Coefficient"
].sum()

category_importance["Relative_Percentage"] = (
    category_importance[
        "Total_Absolute_Coefficient"
    ]
    / total_importance * 100
    if total_importance > 0
    else 0.0
)

category_importance.to_csv(
    TABLES / "12_category_coefficients.csv",
    index=False
)

print("\n--- TOP 15 RIDGE COEFFICIENTS ---")

print(
    coefficients[[
        "Feature",
        "Standardized_Coefficient",
        "Category"
    ]]
    .head(15)
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 18. Missing-data robustness
# ------------------------------------------------------------

def subgroup_comparison(subset):

    model_metrics = calculate_metrics(
        subset["Actual"],
        subset["Predicted"]
    )

    baseline_metrics = calculate_metrics(
        subset["Actual"],
        subset["Persistence_Predicted"]
    )

    return {
        **model_metrics,
        "Persistence_MAE": baseline_metrics["MAE"],
        "Persistence_RMSE": baseline_metrics["RMSE"],
        "Forecast_Skill": forecast_skill(
            model_metrics["RMSE"],
            baseline_metrics["RMSE"]
        )
    }


robustness_records = []

for split in SPLITS:

    for status in ["Observed", "Imputed"]:

        subset = results.loc[
            (results["split"] == split)
            & (results["Origin_Status"] == status)
        ]

        robustness_records.append({
            "Split": split,
            "Origin_Status": status,
            **subgroup_comparison(subset)
        })

robustness = pd.DataFrame(
    robustness_records
)

robustness.to_csv(
    TABLES / "13_missing_data_robustness.csv",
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
        "Persistence_RMSE",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 19. Historical reliability analysis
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

        reliability_records.append({
            "Split": split,
            "Reliability_Group": group,
            **subgroup_comparison(subset)
        })

reliability = pd.DataFrame(
    reliability_records
)

reliability.to_csv(
    TABLES / "14_reliability_performance.csv",
    index=False
)

print("\n--- HISTORICAL RELIABILITY ANALYSIS ---")

print(
    reliability[[
        "Split",
        "Reliability_Group",
        "Samples",
        "RMSE",
        "Persistence_RMSE",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 20. Seasonal forecasting performance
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

        seasonal_records.append({
            "Split": split,
            "Season": season,
            **subgroup_comparison(subset)
        })

seasonal = pd.DataFrame(seasonal_records)

seasonal.to_csv(
    TABLES / "15_seasonal_performance.csv",
    index=False
)

print("\n--- SEASONAL PERFORMANCE ---")

print(
    seasonal[[
        "Split",
        "Season",
        "Samples",
        "MAE",
        "RMSE",
        "Persistence_RMSE",
        "Forecast_Skill"
    ]]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 21. Monthly forecasting performance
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

        monthly_records.append({
            "Split": split,
            "Month": month,
            **subgroup_comparison(subset)
        })

monthly = pd.DataFrame(monthly_records)

monthly.to_csv(
    TABLES / "16_monthly_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 22. Residual statistical analysis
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
        )
    })

residual_summary = pd.DataFrame(
    residual_records
)

residual_summary.to_csv(
    TABLES / "17_residual_statistics.csv",
    index=False
)

# ------------------------------------------------------------
# 23. Computational cost analysis
# ------------------------------------------------------------

test_input = test[SELECTED_FEATURES]

# Warm-up

final_model.predict(test_input)

timing_runs = []

for _ in range(100):

    start = perf_counter()

    final_model.predict(test_input)

    timing_runs.append(
        perf_counter() - start
    )

median_test_time = np.median(timing_runs)

learnable_parameters = (
    len(ridge.coef_) + 1
)

# Ridge coefficients plus intercept.
# Scaler statistics are not included in this count.

computational_cost = pd.DataFrame({
    "Parameter": [
        "Model",
        "Input_Features",
        "Learnable_Parameters",
        "Alpha",
        "Training_Time_Seconds",
        "Hyperparameter_Search_Time_Seconds",
        "All_Prediction_Time_Seconds",
        "Test_Batch_Median_Time_Seconds",
        "Median_Time_Per_Sample_ms",
        "Test_Batch_Samples",
        "Timing_Repetitions",
        "CV_Model_Fits"
    ],
    "Value": [
        MODEL_NAME,
        len(SELECTED_FEATURES),
        learnable_parameters,
        BEST_ALPHA,
        training_time,
        search_time,
        prediction_time,
        median_test_time,
        median_test_time / len(test_input) * 1000,
        len(test_input),
        100,
        len(FEATURE_SETS) * len(ALPHAS) * len(folds)
    ]
})

computational_cost.to_csv(
    TABLES / "18_computational_cost.csv",
    index=False
)

print("\n--- COMPUTATIONAL COST ---")

print("Learnable parameters:",
      learnable_parameters)

print("Training time:",
      round(training_time, 6),
      "seconds")

print(
    "Median test batch inference time:",
    round(median_test_time * 1000, 6),
    "ms"
)

print(
    "Median inference time per sample:",
    round(
        median_test_time
        / len(test_input) * 1000,
        8
    ),
    "ms"
)

# ------------------------------------------------------------
# 24. Save prediction files
# ------------------------------------------------------------

results.to_csv(
    PREDICTIONS / "Ridge_H1_All_Predictions.csv",
    index=False
)

for split in SPLITS:

    results.loc[
        results["split"] == split
    ].to_csv(
        PREDICTIONS
        / f"Ridge_H1_{split}_Predictions.csv",
        index=False
    )

# ------------------------------------------------------------
# 25. Save trained model
# ------------------------------------------------------------

MODEL_PATH = MODELS / "Ridge_H1_Model.joblib"

model_artifact = {
    "model": final_model,
    "feature_columns": SELECTED_FEATURES,
    "feature_set": BEST_SET,
    "alpha": BEST_ALPHA,
    "horizon_days": HORIZON,
    "model_name": MODEL_NAME,
    "training_target_end": (
        train["target_date"].max()
    )
}

joblib.dump(
    model_artifact,
    MODEL_PATH
)

model_size_kb = (
    MODEL_PATH.stat().st_size / 1024
)

print("\nSaved model size:",
      round(model_size_kb, 4),
      "KB")

# ------------------------------------------------------------
# 26. Test residual autocorrelation
# ------------------------------------------------------------

test_results = results.loc[
    results["split"] == "test"
].copy()

daily_residual = (
    test_results.set_index("target_date")[
        "Residual"
    ].asfreq("D")
)

daily_baseline_residual = (
    test_results.set_index("target_date")[
        "Persistence_Residual"
    ].asfreq("D")
)

acf_records = []

for lag in range(1, 31):

    record = {"Lag_Days": lag}

    for name, series in [
        ("Ridge", daily_residual),
        ("Persistence", daily_baseline_residual)
    ]:

        shifted = series.shift(lag)

        valid = (
            series.notna()
            & shifted.notna()
        )

        record[f"{name}_ACF"] = (
            series[valid].corr(shifted[valid])
            if valid.sum() > 2
            else np.nan
        )

        record[f"{name}_Valid_Pairs"] = (
            valid.sum()
        )

    acf_records.append(record)

residual_acf = pd.DataFrame(acf_records)

residual_acf.to_csv(
    TABLES / "19_residual_autocorrelation.csv",
    index=False
)

# ------------------------------------------------------------
# 27. Largest test forecasting errors
# ------------------------------------------------------------

largest_errors = (
    test_results.nlargest(
        20,
        "Absolute_Error"
    )[[
        "date",
        "target_date",
        "Actual",
        "Predicted",
        "Persistence_Predicted",
        "Residual",
        "Absolute_Error",
        "Persistence_Absolute_Error",
        "Origin_Status"
    ]]
)

largest_errors.to_csv(
    TABLES / "20_largest_test_errors.csv",
    index=False
)

# ------------------------------------------------------------
# 28. Visualization configuration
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
# 29. Figure 1 - Hyperparameter optimization curves
# ------------------------------------------------------------

plt.figure(figsize=(12, 7))

for feature_set in FEATURE_SETS:

    subset = search_results.loc[
        search_results["Feature_Set"] == feature_set
    ].sort_values("Alpha")

    plt.semilogx(
        subset["Alpha"],
        subset["Mean_CV_RMSE"],
        marker="o",
        markersize=4,
        label=feature_set
    )

plt.scatter(
    BEST_ALPHA,
    best["Mean_CV_RMSE"],
    marker="*",
    s=220,
    color="#C62828",
    label="Selected configuration",
    zorder=5
)

plt.title("Ridge Regularization Parameter Optimization")
plt.xlabel("Alpha (logarithmic scale)")
plt.ylabel("Mean cross-validation RMSE")
plt.legend(ncol=2)

save_figure("01_alpha_optimization.png")

# ------------------------------------------------------------
# 30. Figure 2 - Hyperparameter search heatmap
# ------------------------------------------------------------

search_heatmap = search_results.pivot(
    index="Feature_Set",
    columns="Alpha",
    values="Mean_CV_RMSE"
)

plt.figure(figsize=(16, 6))

sns.heatmap(
    search_heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu_r",
    linewidths=0.4
)

plt.title("Ridge Hyperparameter Search Results")
plt.xlabel("Regularization parameter alpha")
plt.ylabel("Feature configuration")

save_figure("02_hyperparameter_heatmap.png")

# ------------------------------------------------------------
# 31. Figure 3 - Feature configuration comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

colors = [
    "#00897B" if name == BEST_SET
    else "#1565C0"
    for name in best_by_set["Feature_Set"]
]

bars = plt.bar(
    best_by_set["Feature_Set"],
    best_by_set["Mean_CV_RMSE"],
    yerr=best_by_set["Std_CV_RMSE"],
    capsize=4,
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=4
)

plt.title("Optimized Feature Configuration Comparison")
plt.xlabel("Feature configuration")
plt.ylabel("Mean CV RMSE")

save_figure("03_feature_set_comparison.png")

# ------------------------------------------------------------
# 32. Figure 4 - Missing-data feature ablation
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogx(
    ablation["Alpha"],
    ablation["Without_Missing_Features_RMSE"],
    marker="o",
    label="Without missing-data features"
)

plt.semilogx(
    ablation["Alpha"],
    ablation["With_Missing_Features_RMSE"],
    marker="s",
    label="With missing-data features"
)

plt.title("Missing-Data Feature Ablation Experiment")
plt.xlabel("Alpha")
plt.ylabel("Mean CV RMSE")
plt.legend()

save_figure("04_missing_feature_ablation.png")

# ------------------------------------------------------------
# 33. Figure 5 - CV comparison against persistence
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    selected_cv["Fold"],
    selected_cv["RMSE"],
    marker="o",
    linewidth=2,
    label="Ridge Regression"
)

plt.plot(
    selected_cv["Fold"],
    selected_cv["Baseline_RMSE"],
    marker="s",
    linewidth=2,
    label="Persistence"
)

plt.xticks(range(1, 6))

plt.title("Five-Fold Chronological Model Comparison")
plt.xlabel("Validation fold")
plt.ylabel("RMSE")
plt.legend()

save_figure("05_cross_validation_comparison.png")

# ------------------------------------------------------------
# 34. Figures 6-8 - Actual versus predicted
# ------------------------------------------------------------

for number, split in enumerate(SPLITS, start=6):

    subset = results.loc[
        results["split"] == split
    ]

    plot_data = (
        subset.set_index("target_date")[[
            "Actual",
            "Predicted",
            "Persistence_Predicted"
        ]]
        .asfreq("D")
    )

    plt.figure(figsize=(16, 6))

    plt.plot(
        plot_data.index,
        plot_data["Actual"],
        color="black",
        linewidth=1.5,
        label="Actual PM2.5"
    )

    plt.plot(
        plot_data.index,
        plot_data["Predicted"],
        color="#1565C0",
        linewidth=1.3,
        label="Ridge Regression"
    )

    plt.plot(
        plot_data.index,
        plot_data["Persistence_Predicted"],
        color="#EF6C00",
        linestyle="--",
        alpha=0.6,
        label="Persistence"
    )

    plt.title(
        f"One-Day Forecasting - "
        f"{split.capitalize()} Dataset"
    )

    plt.xlabel("Target date")
    plt.ylabel("PM2.5 (source units)")
    plt.legend()

    save_figure(
        f"{number:02d}_actual_vs_predicted_{split}.png"
    )

# ------------------------------------------------------------
# 35. Figure 9 - Test prediction scatterplot
# ------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    test_results["Actual"],
    test_results["Predicted"],
    color="#1565C0",
    alpha=0.65,
    edgecolors="white",
    linewidths=0.4
)

lower = min(
    test_results["Actual"].min(),
    test_results["Predicted"].min()
)

upper = max(
    test_results["Actual"].max(),
    test_results["Predicted"].max()
)

plt.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="#C62828",
    label="Perfect prediction"
)

plt.gca().set_aspect(
    "equal",
    adjustable="box"
)

plt.title("Ridge Regression Test Prediction Scatterplot")
plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.legend()

save_figure("09_test_prediction_scatter.png")

# ------------------------------------------------------------
# 36. Figure 10 - Residual distribution
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

sns.histplot(
    test_results["Persistence_Residual"],
    bins=25,
    stat="density",
    alpha=0.35,
    color="#EF6C00",
    label="Persistence"
)

sns.histplot(
    test_results["Residual"],
    bins=25,
    stat="density",
    alpha=0.45,
    color="#1565C0",
    label="Ridge Regression"
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.title("Test Residual Distribution Comparison")
plt.xlabel("Residual (predicted minus actual)")
plt.legend()

save_figure("10_residual_distribution.png")

# ------------------------------------------------------------
# 37. Figure 11 - Residual time series
# ------------------------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    daily_baseline_residual.index,
    daily_baseline_residual,
    alpha=0.5,
    color="#EF6C00",
    label="Persistence"
)

plt.plot(
    daily_residual.index,
    daily_residual,
    color="#1565C0",
    label="Ridge Regression"
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.title("Test Forecasting Residuals over Time")
plt.xlabel("Target date")
plt.ylabel("Residual")
plt.legend()

save_figure("11_residual_time_series.png")

# ------------------------------------------------------------
# 38. Figure 12 - Residual versus predicted
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    test_results["Predicted"],
    test_results["Residual"],
    color="#00897B",
    alpha=0.6
)

plt.axhline(
    0,
    color="#C62828",
    linestyle="--"
)

plt.title("Ridge Residuals versus Predicted PM2.5")
plt.xlabel("Predicted PM2.5")
plt.ylabel("Residual")

save_figure("12_residual_vs_prediction.png")

# ------------------------------------------------------------
# 39. Figure 13 - RMSE comparison
# ------------------------------------------------------------

rmse_plot = comparison.melt(
    id_vars="Split",
    value_vars=[
        "Persistence_RMSE",
        "Ridge_RMSE"
    ],
    var_name="Model",
    value_name="RMSE"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=rmse_plot,
    x="Split",
    y="RMSE",
    hue="Model",
    palette=["#EF6C00", "#1565C0"]
)

plt.title("Ridge versus Persistence RMSE")
plt.xlabel("Dataset partition")

save_figure("13_rmse_comparison.png")

# ------------------------------------------------------------
# 40. Figure 14 - MAE comparison
# ------------------------------------------------------------

mae_plot = comparison.melt(
    id_vars="Split",
    value_vars=[
        "Persistence_MAE",
        "Ridge_MAE"
    ],
    var_name="Model",
    value_name="MAE"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=mae_plot,
    x="Split",
    y="MAE",
    hue="Model",
    palette=["#EF6C00", "#1565C0"]
)

plt.title("Ridge versus Persistence MAE")
plt.xlabel("Dataset partition")

save_figure("14_mae_comparison.png")

# ------------------------------------------------------------
# 41. Figure 15 - R-squared comparison
# ------------------------------------------------------------

r2_plot = comparison.melt(
    id_vars="Split",
    value_vars=[
        "Persistence_R2",
        "Ridge_R2"
    ],
    var_name="Model",
    value_name="R2"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=r2_plot,
    x="Split",
    y="R2",
    hue="Model",
    palette=["#EF6C00", "#1565C0"]
)

plt.axhline(0, color="black")

plt.title("Coefficient of Determination Comparison")
plt.xlabel("Dataset partition")
plt.ylabel("R-squared")

save_figure("15_r2_comparison.png")

# ------------------------------------------------------------
# 42. Figure 16 - Forecast skill
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

skill_colors = [
    "#00897B" if value >= 0
    else "#C62828"
    for value in comparison["Forecast_Skill"]
]

bars = plt.bar(
    comparison["Split"],
    comparison["Forecast_Skill"] * 100,
    color=skill_colors
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

plt.axhline(
    0,
    color="black"
)

plt.title("Ridge Forecast Skill relative to Persistence")
plt.ylabel("RMSE reduction (%)")

save_figure("16_forecast_skill.png")

# ------------------------------------------------------------
# 43. Figure 17 - Standardized Ridge coefficients
# ------------------------------------------------------------

top_coefficients = (
    coefficients.head(20)
    .sort_values("Standardized_Coefficient")
)

coefficient_colors = [
    "#C62828" if value < 0
    else "#1565C0"
    for value in top_coefficients[
        "Standardized_Coefficient"
    ]
]

plt.figure(figsize=(12, 9))

plt.barh(
    top_coefficients["Feature"],
    top_coefficients[
        "Standardized_Coefficient"
    ],
    color=coefficient_colors
)

plt.axvline(0, color="black")

plt.title("Largest Standardized Ridge Coefficients")
plt.xlabel("Coefficient")

save_figure("17_standardized_coefficients.png")

# ------------------------------------------------------------
# 44. Figure 18 - Category coefficient magnitudes
# ------------------------------------------------------------

category_plot = category_importance.sort_values(
    "Total_Absolute_Coefficient"
)

plt.figure(figsize=(11, 7))

plt.barh(
    category_plot["Category"],
    category_plot["Relative_Percentage"],
    color="#00897B"
)

plt.title("Coefficient Magnitudes by Feature Category")
plt.xlabel("Share of absolute coefficient magnitude (%)")

save_figure("18_category_coefficients.png")

# ------------------------------------------------------------
# 45. Figure 19 - Seasonal comparison
# ------------------------------------------------------------

seasonal_test = seasonal.loc[
    (seasonal["Split"] == "test")
    & (seasonal["Samples"] > 0)
]

seasonal_plot = seasonal_test.melt(
    id_vars="Season",
    value_vars=[
        "Persistence_RMSE",
        "RMSE"
    ],
    var_name="Model",
    value_name="Error"
)

seasonal_plot["Model"] = (
    seasonal_plot["Model"].replace({
        "Persistence_RMSE": "Persistence",
        "RMSE": "Ridge Regression"
    })
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=seasonal_plot,
    x="Season",
    y="Error",
    hue="Model",
    order=[
        "Winter",
        "Spring",
        "Summer",
        "Autumn"
    ],
    palette=["#EF6C00", "#1565C0"]
)

plt.title("Seasonal Test Forecasting Comparison")
plt.ylabel("RMSE")

save_figure("19_seasonal_comparison.png")

# ------------------------------------------------------------
# 46. Figure 20 - Missing-data robustness
# ------------------------------------------------------------

robustness_test = robustness.loc[
    (robustness["Split"] == "test")
    & (robustness["Samples"] > 0)
]

robustness_plot = robustness_test.melt(
    id_vars="Origin_Status",
    value_vars=[
        "Persistence_RMSE",
        "RMSE"
    ],
    var_name="Model",
    value_name="Error"
)

robustness_plot["Model"] = (
    robustness_plot["Model"].replace({
        "Persistence_RMSE": "Persistence",
        "RMSE": "Ridge Regression"
    })
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=robustness_plot,
    x="Origin_Status",
    y="Error",
    hue="Model",
    palette=["#EF6C00", "#1565C0"]
)

plt.title("Test Performance under Missing Observations")
plt.xlabel("Forecast-origin status")
plt.ylabel("RMSE")

save_figure("20_missing_data_robustness.png")

# ------------------------------------------------------------
# 47. Figure 21 - Historical reliability
# ------------------------------------------------------------

reliability_test = reliability.loc[
    (reliability["Split"] == "test")
    & (reliability["Samples"] > 0)
]

reliability_plot = reliability_test.melt(
    id_vars="Reliability_Group",
    value_vars=[
        "Persistence_RMSE",
        "RMSE"
    ],
    var_name="Model",
    value_name="Error"
)

reliability_plot["Model"] = (
    reliability_plot["Model"].replace({
        "Persistence_RMSE": "Persistence",
        "RMSE": "Ridge Regression"
    })
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=reliability_plot,
    x="Reliability_Group",
    y="Error",
    hue="Model",
    order=[
        "Low",
        "Moderate",
        "Fully Observed"
    ],
    palette=["#EF6C00", "#1565C0"]
)

plt.title("Forecasting Performance by Historical Reliability")
plt.ylabel("RMSE")

save_figure("21_reliability_comparison.png")

# ------------------------------------------------------------
# 48. Figure 22 - Monthly test performance
# ------------------------------------------------------------

monthly_test = monthly.loc[
    monthly["Split"] == "test"
].sort_values("Month")

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_test["Month"],
    monthly_test["Persistence_RMSE"],
    marker="o",
    label="Persistence"
)

plt.plot(
    monthly_test["Month"],
    monthly_test["RMSE"],
    marker="s",
    label="Ridge Regression"
)

plt.xticks(
    range(1, 13),
    [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]
)

plt.title("Monthly Test RMSE Comparison")
plt.xlabel("Month")
plt.ylabel("RMSE")
plt.legend()

save_figure("22_monthly_comparison.png")

# ------------------------------------------------------------
# 49. Figure 23 - Residual autocorrelation
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))

plt.plot(
    residual_acf["Lag_Days"],
    residual_acf["Persistence_ACF"],
    marker="o",
    markersize=3,
    label="Persistence"
)

plt.plot(
    residual_acf["Lag_Days"],
    residual_acf["Ridge_ACF"],
    marker="s",
    markersize=3,
    label="Ridge Regression"
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.title("Calendar-Aware Residual Autocorrelation")
plt.xlabel("Lag (calendar days)")
plt.ylabel("Autocorrelation")
plt.legend()

save_figure("23_residual_autocorrelation.png")

# ------------------------------------------------------------
# 50. Figure 24 - Absolute error comparison
# ------------------------------------------------------------

error_plot = test_results[[
    "Absolute_Error",
    "Persistence_Absolute_Error"
]].rename(columns={
    "Absolute_Error": "Ridge Regression",
    "Persistence_Absolute_Error": "Persistence"
}).melt(
    var_name="Model",
    value_name="Absolute_Error"
)

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=error_plot,
    x="Model",
    y="Absolute_Error",
    color="#64B5F6"
)

plt.title("Test Absolute Error Distribution")
plt.ylabel("Absolute error")

save_figure("24_absolute_error_comparison.png")

# ------------------------------------------------------------
# 51. Figure 25 - Cumulative error distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for column, label in [
    (
        "Persistence_Absolute_Error",
        "Persistence"
    ),
    (
        "Absolute_Error",
        "Ridge Regression"
    )
]:

    errors = np.sort(
        test_results[column].to_numpy()
    )

    cumulative = (
        np.arange(1, len(errors) + 1)
        / len(errors) * 100
    )

    plt.step(
        errors,
        cumulative,
        where="post",
        linewidth=2,
        label=label
    )

plt.title("Cumulative Test Forecasting Error Distribution")
plt.xlabel("Absolute error")
plt.ylabel("Percentage of forecasts (%)")
plt.legend()

save_figure("25_cumulative_error_distribution.png")

# ------------------------------------------------------------
# 52. Final overview table
# ------------------------------------------------------------

test_metrics = performance.loc[
    performance["Split"] == "test"
].iloc[0]

test_comparison = comparison.loc[
    comparison["Split"] == "test"
].iloc[0]

overview = pd.DataFrame({
    "Parameter": [
        "Model",
        "Forecast_Horizon_Days",
        "Selected_Feature_Set",
        "Selected_Features",
        "Optimal_Alpha",
        "Total_Configurations",
        "CV_Model_Fits",
        "Training_Samples",
        "Validation_Samples",
        "Testing_Samples",
        "Mean_CV_RMSE",
        "CV_RMSE_Standard_Deviation",
        "Test_MAE",
        "Test_MSE",
        "Test_RMSE",
        "Test_R2",
        "Test_MAPE",
        "Test_sMAPE",
        "Test_MBE",
        "Test_Pearson_r",
        "Test_Forecast_Skill",
        "Test_RMSE_Reduction_Percentage",
        "Learnable_Parameters",
        "Training_Time_Seconds",
        "Model_Size_KB",
        "Figures_Generated"
    ],
    "Value": [
        MODEL_NAME,
        HORIZON,
        BEST_SET,
        len(SELECTED_FEATURES),
        BEST_ALPHA,
        len(search_results),
        len(all_fold_results),
        len(train),
        len(validation),
        len(test),
        best["Mean_CV_RMSE"],
        best["Std_CV_RMSE"],
        test_metrics["MAE"],
        test_metrics["MSE"],
        test_metrics["RMSE"],
        test_metrics["R2"],
        test_metrics["MAPE"],
        test_metrics["sMAPE"],
        test_metrics["MBE"],
        test_metrics["Pearson_r"],
        test_metrics["Forecast_Skill"],
        test_comparison["RMSE_Reduction_Percentage"],
        learnable_parameters,
        training_time,
        model_size_kb,
        len(generated_figures)
    ]
})

overview.to_csv(
    TABLES / "21_ridge_overview.csv",
    index=False
)

# ------------------------------------------------------------
# 53. Final data integrity checks
# ------------------------------------------------------------

assert len(search_results) == 78

assert len(all_fold_results) == 390

assert len(selected_cv) == 5

assert len(results) == len(df)

assert results["Predicted"].notna().all()

assert np.isfinite(
    results["Predicted"]
).all()

assert (
    results["target_date"] - results["date"]
    == pd.Timedelta(days=1)
).all()

assert not results["target_date"].duplicated().any()

np.testing.assert_allclose(
    results["Actual"],
    baseline["Actual"]
)

np.testing.assert_allclose(
    results["Persistence_Predicted"],
    baseline["Predicted"]
)

# Verify final scaler statistics match training data only.

np.testing.assert_allclose(
    scaler.mean_,
    train[SELECTED_FEATURES].mean().to_numpy(),
    rtol=1e-10,
    atol=1e-10
)

assert np.all(
    np.asarray(scaler.n_samples_seen_)
    == len(train)
)

# Verify saved model reproduces identical predictions.

loaded_artifact = joblib.load(MODEL_PATH)

loaded_model = loaded_artifact["model"]

loaded_predictions = loaded_model.predict(
    test[loaded_artifact["feature_columns"]]
)

np.testing.assert_allclose(
    loaded_predictions,
    test_results["Predicted"].to_numpy()
)

print("\n--- DATA INTEGRITY CHECKS ---")

print("All 78 configurations evaluated: PASSED")

print("All 390 CV fits completed: PASSED")

print("Five chronological folds: PASSED")

print("Training-only scaler verification: PASSED")

print("Prediction alignment: PASSED")

print("One-day target alignment: PASSED")

print("Genuine target preservation: PASSED")

print("Persistence prediction alignment: PASSED")

print("Finite predictions: PASSED")

print("Saved model reproducibility: PASSED")

# ------------------------------------------------------------
# 54. Final completion message
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 06 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nModel: Ridge Regression")

print("Forecast horizon: 1 day")

print("Selected feature set:", BEST_SET)

print("Selected input features:",
      len(SELECTED_FEATURES))

print("Optimal alpha:", BEST_ALPHA)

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

print("\n--- IMPROVEMENT OVER PERSISTENCE ---")

print(
    "Persistence test RMSE:",
    round(
        test_comparison["Persistence_RMSE"],
        4
    )
)

print(
    "Ridge test RMSE:",
    round(test_metrics["RMSE"], 4)
)

print(
    "RMSE reduction:",
    round(
        test_comparison[
            "RMSE_Reduction_Percentage"
        ],
        4
    ),
    "%"
)

print(
    "MAE reduction:",
    round(
        test_comparison[
            "MAE_Reduction_Percentage"
        ],
        4
    ),
    "%"
)

print(
    "\nMean CV RMSE:",
    round(best["Mean_CV_RMSE"], 4)
)

print(
    "CV RMSE standard deviation:",
    round(best["Std_CV_RMSE"], 4)
)

print("\nFigures generated:",
      len(generated_figures))

print("Tables generated: 21")

print("Prediction files generated: 4")

print("Trained model files generated: 1")

print("\nModel saved at:")
print(MODEL_PATH)

print("\nFigures saved in:")
print(FIGURES)

print("\nTables saved in:")
print(TABLES)

print("\nPredictions saved in:")
print(PREDICTIONS)

print("\nOriginal forecasting dataset unchanged.")

print("\nNext stage:")
print("Random Forest - One-Day Forecasting")
