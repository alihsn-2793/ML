
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 11A - COMPREHENSIVE MODEL COMPARISON
# ============================================================

from pathlib import Path
import time
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

SOURCE_TABLES = ROOT / "tables"

STAT = SOURCE_TABLES / "Statistical_Significance"
REPEATED = SOURCE_TABLES / "Repeated_Evaluation"
ROBUST = SOURCE_TABLES / "Robustness_Sensitivity"

TABLES = SOURCE_TABLES / "Comprehensive_Comparison"

FIGURES = (
    ROOT / "figures" / "Comprehensive_Comparison"
)

ARCHIVE = TABLES / "Supporting_Evidence"

for folder in [TABLES, FIGURES, ARCHIVE]:
    folder.mkdir(parents=True, exist_ok=True)

MODELS = [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V2"
]

PROPOSED = "GARA-Net V2"

SHORT = {
    "Persistence": "Persistence",
    "Ridge Regression": "Ridge",
    "Random Forest": "RF",
    "LSTM": "LSTM",
    "GARA-Net V2": "GARA-Net V2"
}

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#DC2626"
}

SEED = 42

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 85)
print("STAGE 11A - COMPREHENSIVE MODEL COMPARISON")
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


def load_required(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

    return pd.read_csv(path)


def regression_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    nonzero = np.abs(actual) > 1e-12

    return {

        "Samples": len(actual),

        "MAE": np.mean(np.abs(error)),

        "MSE": np.mean(error ** 2),

        "RMSE": np.sqrt(np.mean(error ** 2)),

        "R2": r2_score(actual, predicted),

        "MAPE": (
            100 * np.mean(
                np.abs(
                    error[nonzero] / actual[nonzero]
                )
            )
            if nonzero.any()
            else np.nan
        ),

        "MBE": np.mean(error),

        "Median_Absolute_Error":
            np.median(np.abs(error)),

        "P95_Absolute_Error":
            np.percentile(np.abs(error), 95),

        "Maximum_Absolute_Error":
            np.max(np.abs(error)),

        "Error_SD":
            np.std(error, ddof=1)
    }


# ============================================================
# 3. LOAD VERIFIED PREDICTIONS
# ============================================================

predictions = {}

for split, expected_n in [
    ("validation", 304),
    ("test", 230)
]:

    path = (
        STAT /
        f"01_aligned_{split}_predictions.csv"
    )

    frame = load_required(path)

    frame["date"] = pd.to_datetime(
        frame["date"]
    )

    frame["target_date"] = pd.to_datetime(
        frame["target_date"]
    )

    frame = frame.sort_values(
        "date"
    ).reset_index(drop=True)

    required = [
        "date", "target_date", "Actual"
    ] + MODELS

    missing = [
        col for col in required
        if col not in frame.columns
    ]

    if missing:

        raise ValueError(
            f"{split}: missing columns {missing}"
        )

    assert len(frame) == expected_n

    assert frame["date"].is_unique

    assert frame["target_date"].is_unique

    assert (
        frame["target_date"] - frame["date"]
    ).eq(pd.Timedelta(days=1)).all()

    assert np.isfinite(
        frame[["Actual"] + MODELS]
        .to_numpy(dtype=float)
    ).all()

    predictions[split] = frame

    print(
        f"Loaded {split}: {len(frame)} samples"
    )

assert (
    predictions["validation"]["target_date"].max()
    <
    predictions["test"]["target_date"].min()
)

# ============================================================
# 4. COMPLETE REGRESSION PERFORMANCE
# ============================================================

rows = []

for split, frame in predictions.items():

    actual = frame["Actual"].to_numpy()

    for model in MODELS:

        predicted = frame[model].to_numpy()

        rows.append({

            "Split": split,

            "Model": model,

            **regression_metrics(
                actual, predicted
            )
        })

performance = pd.DataFrame(rows)

performance["RMSE_Rank"] = (

    performance.groupby("Split")["RMSE"]
    .rank(method="min")
    .astype(int)
)

performance["MAE_Rank"] = (

    performance.groupby("Split")["MAE"]
    .rank(method="min")
    .astype(int)
)

performance["R2_Rank"] = (

    performance.groupby("Split")["R2"]
    .rank(
        method="min",
        ascending=False
    )
    .astype(int)
)

performance["MAPE_Rank"] = (

    performance.groupby("Split")["MAPE"]
    .rank(method="min")
    .astype(int)
)

save_table(
    performance,
    "01_complete_regression_performance.csv"
)

print("\n--- COMPLETE REGRESSION PERFORMANCE ---")

print(
    performance[[
        "Split", "Model", "Samples",
        "MAE", "RMSE", "R2",
        "MAPE", "MBE", "RMSE_Rank"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 5. VERIFY AGAINST ORIGINAL RESULTS
# ============================================================

expected_rmse = {

    "validation": {
        "Persistence": 20.9902,
        "Ridge Regression": 18.5816,
        "Random Forest": 18.5755,
        "LSTM": 21.0558,
        "GARA-Net V2": 17.7576
    },

    "test": {
        "Persistence": 23.8003,
        "Ridge Regression": 20.3717,
        "Random Forest": 19.3280,
        "LSTM": 20.9263,
        "GARA-Net V2": 19.2949
    }
}

verification_rows = []

for _, row in performance.iterrows():

    expected = expected_rmse[
        row["Split"]
    ][row["Model"]]

    difference = abs(
        row["RMSE"] - expected
    )

    verification_rows.append({

        "Split": row["Split"],

        "Model": row["Model"],

        "Expected_RMSE": expected,

        "Recomputed_RMSE": row["RMSE"],

        "Absolute_Difference": difference,

        "Status": (
            "PASS"
            if difference <= 0.005
            else "FAIL"
        )
    })

verification = pd.DataFrame(
    verification_rows
)

save_table(
    verification,
    "02_original_result_verification.csv"
)

assert verification["Status"].eq("PASS").all()

# ============================================================
# 6. VALIDATION VS TEST GENERALIZATION
# ============================================================

validation = performance[
    performance["Split"].eq("validation")
].copy()

test = performance[
    performance["Split"].eq("test")
].copy()

generalization = validation.merge(

    test,

    on="Model",

    suffixes=("_Validation", "_Test"),

    validate="one_to_one"
)

generalization["RMSE_Change"] = (

    generalization["RMSE_Test"]
    - generalization["RMSE_Validation"]
)

generalization["RMSE_Change_Percent"] = (

    100 * generalization["RMSE_Change"]
    / generalization["RMSE_Validation"]
)

generalization["R2_Change"] = (

    generalization["R2_Test"]
    - generalization["R2_Validation"]
)

generalization["MAE_Change_Percent"] = (

    100 * (
        generalization["MAE_Test"]
        - generalization["MAE_Validation"]
    )
    / generalization["MAE_Validation"]
)

save_table(
    generalization,
    "03_validation_test_generalization.csv"
)

# ============================================================
# 7. FORECASTING SKILL RELATIVE TO PERSISTENCE
# ============================================================

skill_rows = []

for split, group in performance.groupby(
    "Split"
):

    baseline = group[
        group["Model"].eq("Persistence")
    ].iloc[0]

    for _, row in group.iterrows():

        skill_rows.append({

            "Split": split,

            "Model": row["Model"],

            "RMSE": row["RMSE"],

            "MAE": row["MAE"],

            "RMSE_Skill_Score": (
                1 - row["RMSE"]
                / baseline["RMSE"]
            ),

            "RMSE_Reduction_Percent": (
                100 * (
                    1 - row["RMSE"]
                    / baseline["RMSE"]
                )
            ),

            "MSE_Skill_Score": (
                1 - row["MSE"]
                / baseline["MSE"]
            ),

            "MAE_Reduction_Percent": (
                100 * (
                    1 - row["MAE"]
                    / baseline["MAE"]
                )
            )
        })

skill = pd.DataFrame(skill_rows)

save_table(
    skill,
    "04_forecasting_skill_scores.csv"
)

# ============================================================
# 8. PROPOSED MODEL VS EVERY REFERENCE
# ============================================================

comparison_rows = []

for split, group in performance.groupby(
    "Split"
):

    proposed = group[
        group["Model"].eq(PROPOSED)
    ].iloc[0]

    for _, reference in group.iterrows():

        if reference["Model"] == PROPOSED:
            continue

        comparison_rows.append({

            "Split": split,

            "Reference_Model":
                reference["Model"],

            "Reference_RMSE":
                reference["RMSE"],

            "GARA_RMSE":
                proposed["RMSE"],

            "RMSE_Improvement_Percent": (
                100 * (
                    reference["RMSE"]
                    - proposed["RMSE"]
                )
                / reference["RMSE"]
            ),

            "MAE_Improvement_Percent": (
                100 * (
                    reference["MAE"]
                    - proposed["MAE"]
                )
                / reference["MAE"]
            ),

            "MSE_Improvement_Percent": (
                100 * (
                    reference["MSE"]
                    - proposed["MSE"]
                )
                / reference["MSE"]
            ),

            "R2_Absolute_Improvement": (
                proposed["R2"]
                - reference["R2"]
            )
        })

comparison = pd.DataFrame(
    comparison_rows
)

save_table(
    comparison,
    "05_GARA_vs_reference_models.csv"
)

print("\n--- GARA-NET V2 IMPROVEMENTS ---")

print(
    comparison.round(4)
    .to_string(index=False)
)

# ============================================================
# 9. LOAD FIVE-SEED EVALUATION
# ============================================================

repeated = load_required(

    REPEATED /
    "06_repeated_evaluation_summary.csv"
)

seed_metrics = load_required(

    REPEATED /
    "04_all_run_metrics.csv"
)

save_table(
    repeated,
    "06_five_seed_stability_summary.csv"
)

save_table(
    seed_metrics,
    "07_five_seed_individual_results.csv"
)

# Recompute seed summary from individual runs
# to avoid dependence on summary column names.

seed_columns = {
    str(c).lower().strip(): c
    for c in seed_metrics.columns
}

required_seed_columns = [
    "model", "rmse", "mae", "r2"
]

for name in required_seed_columns:

    if name not in seed_columns:

        raise ValueError(
            f"Repeated evaluation missing {name}"
        )

seed_data = seed_metrics.rename(
    columns={
        seed_columns[name]: name
        for name in required_seed_columns
    }
)

if "split" in seed_columns:

    split_col = seed_columns["split"]

    seed_data = seed_data[
        seed_data[split_col]
        .astype(str)
        .str.lower()
        .eq("validation")
    ].copy()

stability = (

    seed_data.groupby("model", as_index=False)

    .agg(

        Runs=("rmse", "size"),

        Mean_RMSE=("rmse", "mean"),

        SD_RMSE=("rmse", "std"),

        Mean_MAE=("mae", "mean"),

        SD_MAE=("mae", "std"),

        Mean_R2=("r2", "mean"),

        SD_R2=("r2", "std"),

        Best_RMSE=("rmse", "min"),

        Worst_RMSE=("rmse", "max")
    )

    .rename(columns={"model": "Model"})
)

assert set(stability["Model"]) == set(MODELS)

assert stability["Runs"].eq(5).all()

stability["RMSE_CV_Percent"] = (

    100 * stability["SD_RMSE"]
    / stability["Mean_RMSE"]
)

stability["Mean_RMSE_Rank"] = (

    stability["Mean_RMSE"]
    .rank(method="min")
    .astype(int)
)

save_table(
    stability,
    "08_recomputed_training_stability.csv"
)

# ============================================================
# 10. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

cv_files = {

    "Persistence":
        SOURCE_TABLES / "Persistence" /
        "07_expanding_window_cv.csv",

    "Ridge Regression":
        SOURCE_TABLES / "Ridge" /
        "07_selected_model_cv.csv",

    "Random Forest":
        SOURCE_TABLES / "Random_Forest" /
        "05_selected_cv.csv",

    "LSTM":
        SOURCE_TABLES / "LSTM" /
        "09_selected_cv_results.csv"
}

cv_rows = []
cv_detail = []

for model, path in cv_files.items():

    frame = load_required(path)

    assert "RMSE" in frame.columns
    assert "Fold" in frame.columns

    assert len(frame) == 5

    for _, row in frame.iterrows():

        cv_detail.append({

            "Model": model,

            "Fold": row["Fold"],

            "RMSE": row["RMSE"]
        })

    cv_rows.append({

        "Model": model,

        "Folds": len(frame),

        "Mean_CV_RMSE": frame["RMSE"].mean(),

        "SD_CV_RMSE": frame["RMSE"].std(ddof=1),

        "Protocol": "Expanding-window CV"
    })

cv_summary = pd.DataFrame(cv_rows)

cv_detail = pd.DataFrame(cv_detail)

# GARA-Net V2 has four original meta-validation
# folds rather than five identical base-model folds.
# Preserve its original protocol separately.

gara_cv = pd.DataFrame([{

    "Model": PROPOSED,

    "Folds": 4,

    "Mean_CV_RMSE": 22.793371,

    "SD_CV_RMSE": 3.776547,

    "Protocol": (
        "Original meta-validation folds 2-5"
    )
}])

cv_summary = pd.concat(

    [cv_summary, gara_cv],

    ignore_index=True
)

save_table(
    cv_summary,
    "09_chronological_cv_summary.csv"
)

save_table(
    cv_detail,
    "10_reference_cv_fold_results.csv"
)

# ============================================================
# 11. LOAD STATISTICAL EVIDENCE
# ============================================================

statistical = load_required(

    STAT /
    "11_final_statistical_summary.csv"
)

stat_sensitivity = load_required(

    STAT /
    "12_statistical_sensitivity.csv"
)

save_table(
    statistical,
    "11_statistical_significance_summary.csv"
)

save_table(
    stat_sensitivity,
    "12_statistical_sensitivity_summary.csv"
)

# ============================================================
# 12. LOAD ROBUSTNESS EVIDENCE
# ============================================================

robustness = load_required(

    ROBUST /
    "07_complete_robustness_summary.csv"
)

robust_ranking = load_required(

    ROBUST /
    "13_overall_robustness_ranking.csv"
)

natural = load_required(

    ROBUST /
    "11_natural_condition_performance.csv"
)

robust_comparison = load_required(

    ROBUST /
    "12_GARA_vs_RF_robustness.csv"
)

assert len(robustness) == 80

assert len(robust_comparison) == 16

assert set(
    robust_ranking["Model"]
) == set(MODELS)

save_table(
    robustness,
    "13_robustness_scenario_results.csv"
)

save_table(
    robust_ranking,
    "14_robustness_ranking.csv"
)

save_table(
    natural,
    "15_natural_condition_performance.csv"
)

save_table(
    robust_comparison,
    "16_GARA_vs_RF_robustness.csv"
)

# ============================================================
# 13. PRIMARY OPERATIONAL PERFORMANCE
# ============================================================
#
# These are the verified primary Stage 10C results.
# Event threshold: training P90 = 170.
# Cost ratio: false negative / false positive = 5.
#
# Values are recorded from the completed Stage 10C
# terminal results, not estimated from new experiments.
# ============================================================

operational = pd.DataFrame([

    {
        "Model": "Persistence",
        "Validation_Cost": 43,
        "Test_Cost": 38,
        "Test_Precision": 0.5357,
        "Test_Recall": 0.7500,
        "Test_F1": 0.6250,
        "Test_ROC_AUC": 0.9468
    },

    {
        "Model": "Ridge Regression",
        "Validation_Cost": 51,
        "Test_Cost": 41,
        "Test_Precision": 0.4324,
        "Test_Recall": 0.8000,
        "Test_F1": 0.5614,
        "Test_ROC_AUC": 0.9510
    },

    {
        "Model": "Random Forest",
        "Validation_Cost": 52,
        "Test_Cost": 29,
        "Test_Precision": 0.5484,
        "Test_Recall": 0.8500,
        "Test_F1": 0.6667,
        "Test_ROC_AUC": 0.9574
    },

    {
        "Model": "LSTM",
        "Validation_Cost": 63,
        "Test_Cost": 48,
        "Test_Precision": 0.3400,
        "Test_Recall": 0.8500,
        "Test_F1": 0.4857,
        "Test_ROC_AUC": 0.9495
    },

    {
        "Model": PROPOSED,
        "Validation_Cost": 50,
        "Test_Cost": 30,
        "Test_Precision": 0.6154,
        "Test_Recall": 0.8000,
        "Test_F1": 0.6957,
        "Test_ROC_AUC": 0.9555
    }
])

operational["Event_Threshold"] = 170

operational["False_Negative_Cost"] = 5

operational["False_Positive_Cost"] = 1

operational["Test_Cost_Rank"] = (

    operational["Test_Cost"]
    .rank(method="min")
    .astype(int)
)

operational["Validation_Cost_Rank"] = (

    operational["Validation_Cost"]
    .rank(method="min")
    .astype(int)
)

operational["Test_F1_Rank"] = (

    operational["Test_F1"]
    .rank(
        method="min",
        ascending=False
    )
    .astype(int)
)

operational["Source"] = (
    "Verified Stage 10C terminal summary"
)

save_table(
    operational,
    "17_primary_operational_performance.csv"
)

# ============================================================
# 14. ARCHIVE SUPPORTING EVIDENCE
# ============================================================
#
# Preserve original source tables without modifying them.
# Cost/risk directory is discovered from existing names.
# ============================================================

evidence_directories = [
    STAT,
    REPEATED,
    ROBUST
]

cost_directories = [

    folder

    for folder in SOURCE_TABLES.iterdir()

    if folder.is_dir()

    and folder != TABLES

    and (
        "cost" in folder.name.lower()
        or "risk" in folder.name.lower()
    )
]

evidence_directories.extend(
    cost_directories
)

inventory_rows = []

for source in evidence_directories:

    destination = ARCHIVE / source.name

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in sorted(source.glob("*.csv")):

        target = destination / path.name

        shutil.copy2(path, target)

        inventory_rows.append({

            "Category": source.name,

            "File": path.name,

            "Original_Path": str(path),

            "Archived_Path": str(target),

            "Size_Bytes": path.stat().st_size
        })

inventory = pd.DataFrame(inventory_rows)

save_table(
    inventory,
    "18_supporting_evidence_inventory.csv"
)

if not cost_directories:

    print(
        "WARNING: Cost/risk source directory "
        "not automatically identified. "
        "Operational table uses verified "
        "terminal summary."
    )

# ============================================================
# 15. MASTER MODEL COMPARISON
# ============================================================

master_rows = []

for model in MODELS:

    v = validation[
        validation["Model"].eq(model)
    ].iloc[0]

    t = test[
        test["Model"].eq(model)
    ].iloc[0]

    s = stability[
        stability["Model"].eq(model)
    ].iloc[0]

    r = robust_ranking[
        robust_ranking["Model"].eq(model)
    ].iloc[0]

    o = operational[
        operational["Model"].eq(model)
    ].iloc[0]

    sk = skill[
        skill["Model"].eq(model)
        & skill["Split"].eq("test")
    ].iloc[0]

    master_rows.append({

        "Model": model,

        "Validation_RMSE": v["RMSE"],

        "Validation_MAE": v["MAE"],

        "Validation_R2": v["R2"],

        "Validation_MAPE": v["MAPE"],

        "Test_RMSE": t["RMSE"],

        "Test_MAE": t["MAE"],

        "Test_R2": t["R2"],

        "Test_MAPE": t["MAPE"],

        "Test_MBE": t["MBE"],

        "Test_RMSE_Rank": t["RMSE_Rank"],

        "Test_RMSE_Skill":
            sk["RMSE_Skill_Score"],

        "Five_Seed_Mean_RMSE":
            s["Mean_RMSE"],

        "Five_Seed_SD_RMSE":
            s["SD_RMSE"],

        "Robustness_Mean_Rank":
            r["Mean_Rank"],

        "Robustness_Scenario_Wins":
            r["Scenario_Wins"],

        "Robustness_Mean_Degradation":
            r["Mean_Degradation"],

        "Validation_Operational_Cost":
            o["Validation_Cost"],

        "Test_Operational_Cost":
            o["Test_Cost"],

        "Test_F1": o["Test_F1"],

        "Test_Precision":
            o["Test_Precision"],

        "Test_Recall": o["Test_Recall"],

        "Test_ROC_AUC":
            o["Test_ROC_AUC"]
    })

master = pd.DataFrame(master_rows)

master = master.sort_values(
    "Test_RMSE"
).reset_index(drop=True)

save_table(
    master,
    "19_master_model_comparison.csv"
)

# ============================================================
# 16. MULTIDIMENSIONAL MODEL RANKINGS
# ============================================================
#
# R2 is not included separately in the composite rank
# because it is mathematically redundant with RMSE
# when evaluated on the same targets.
#
# Equal weighting is descriptive, not an optimized
# deployment decision rule.
# ============================================================

rankings = master[["Model"]].copy()

rank_metrics = {

    "Validation_RMSE_Rank":
        ("Validation_RMSE", True),

    "Test_RMSE_Rank":
        ("Test_RMSE", True),

    "Test_MAE_Rank":
        ("Test_MAE", True),

    "Test_MAPE_Rank":
        ("Test_MAPE", True),

    "Repeated_Evaluation_Rank":
        ("Five_Seed_Mean_RMSE", True),

    "Robustness_Rank":
        ("Robustness_Mean_Rank", True),

    "Operational_Cost_Rank":
        ("Test_Operational_Cost", True),

    "Warning_F1_Rank":
        ("Test_F1", False)
}

for rank_name, (
    metric_name, ascending
) in rank_metrics.items():

    rankings[rank_name] = (

        master[metric_name].rank(

            method="average",

            ascending=ascending
        )
    )

rank_columns = list(
    rank_metrics.keys()
)

rankings["Mean_Descriptive_Rank"] = (

    rankings[rank_columns]
    .mean(axis=1)
)

rankings["First_Place_Count"] = (

    rankings[rank_columns]
    .eq(1)
    .sum(axis=1)
)

rankings = rankings.sort_values(
    "Mean_Descriptive_Rank"
)

save_table(
    rankings,
    "20_multidimensional_rankings.csv"
)

# ============================================================
# 17. DAILY FORECAST COMPARISON
# ============================================================

daily_rows = []

for split, frame in predictions.items():

    for model in MODELS:

        error = (

            frame[model].to_numpy()

            - frame["Actual"].to_numpy()
        )

        daily_rows.append(
            pd.DataFrame({

                "Split": split,

                "Model": model,

                "Forecast_Origin":
                    frame["date"],

                "Target_Date":
                    frame["target_date"],

                "Actual": frame["Actual"],

                "Predicted": frame[model],

                "Residual": error,

                "Absolute_Error":
                    np.abs(error),

                "Squared_Error":
                    error ** 2
            })
        )

daily = pd.concat(
    daily_rows,
    ignore_index=True
)

save_table(
    daily,
    "21_daily_forecast_comparison.csv"
)

# ============================================================
# 18. MONTHLY FORECASTING PERFORMANCE
# ============================================================

daily["Month"] = (

    daily["Target_Date"]
    .dt.to_period("M")
    .astype(str)
)

monthly_rows = []

for keys, group in daily.groupby([

    "Split", "Month", "Model"
]):

    split, month, model = keys

    error = group["Residual"].to_numpy()

    monthly_rows.append({

        "Split": split,

        "Month": month,

        "Model": model,

        "Samples": len(group),

        "RMSE":
            np.sqrt(np.mean(error ** 2)),

        "MAE":
            np.mean(np.abs(error)),

        "MBE":
            np.mean(error)
    })

monthly = pd.DataFrame(monthly_rows)

save_table(
    monthly,
    "22_monthly_model_comparison.csv"
)

# ============================================================
# 19. PAIRWISE DAILY MODEL WINS
# ============================================================

pairwise_rows = []

for split, frame in predictions.items():

    errors = frame[MODELS].sub(
        frame["Actual"],
        axis=0
    ).abs()

    for model_a in MODELS:

        for model_b in MODELS:

            if model_a == model_b:
                continue

            difference = (

                errors[model_b]

                - errors[model_a]
            )

            wins = int(
                (difference > 1e-8).sum()
            )

            losses = int(
                (difference < -1e-8).sum()
            )

            ties = len(frame) - wins - losses

            pairwise_rows.append({

                "Split": split,

                "Model_A": model_a,

                "Model_B": model_b,

                "Samples": len(frame),

                "A_Wins": wins,

                "A_Losses": losses,

                "Ties": ties,

                "A_Win_Percent":
                    100 * wins / len(frame)
            })

pairwise = pd.DataFrame(pairwise_rows)

save_table(
    pairwise,
    "23_pairwise_daily_model_wins.csv"
)

# ============================================================
# 20. FIGURE - REGRESSION METRIC COMPARISON
# ============================================================

x = np.arange(len(MODELS))

width = 0.36

for metric in ["RMSE", "MAE", "R2", "MAPE"]:

    v = validation.set_index(
        "Model"
    ).loc[MODELS, metric]

    t = test.set_index(
        "Model"
    ).loc[MODELS, metric]

    plt.figure(figsize=(11, 6))

    b1 = plt.bar(

        x - width / 2,

        v,

        width,

        label="Validation",

        color="#2563EB"
    )

    b2 = plt.bar(

        x + width / 2,

        t,

        width,

        label="Test",

        color="#DC2626"
    )

    plt.bar_label(
        b1,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    plt.bar_label(
        b2,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    plt.xticks(
        x,
        [SHORT[m] for m in MODELS]
    )

    plt.ylabel(
        "MAPE (%)" if metric == "MAPE"
        else metric
    )

    plt.title(
        f"Validation and Test {metric} Comparison"
    )

    if metric == "R2":
        plt.ylim(0, 1.05)
    else:
        plt.ylim(
            0,
            max(v.max(), t.max()) * 1.20
        )

    plt.legend()

    save_figure(
        f"01_comparison_{metric}.png"
    )

# ============================================================
# 21. FIGURE - FORECASTING SKILL
# ============================================================

plt.figure(figsize=(11, 6))

for i, split in enumerate([
    "validation", "test"
]):

    group = skill[
        skill["Split"].eq(split)
    ].set_index("Model").loc[MODELS]

    bars = plt.bar(

        x + (i - 0.5) * width,

        group["RMSE_Reduction_Percent"],

        width,

        label=split.title(),

        color=[
            "#2563EB", "#059669"
        ][i]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

plt.axhline(0, color="black")

plt.xticks(
    x,
    [SHORT[m] for m in MODELS]
)

plt.ylabel("RMSE Reduction (%)")

plt.title(
    "Forecasting Improvement Relative to Persistence"
)

plt.legend()

save_figure("02_forecasting_skill.png")

# ============================================================
# 22. FIGURE - GARA VS REFERENCE MODELS
# ============================================================

references = [
    model for model in MODELS
    if model != PROPOSED
]

for split in ["validation", "test"]:

    group = comparison[
        comparison["Split"].eq(split)
    ].set_index(
        "Reference_Model"
    ).loc[references]

    plt.figure(figsize=(10, 6))

    bars = plt.barh(

        references,

        group["RMSE_Improvement_Percent"],

        color=np.where(

            group["RMSE_Improvement_Percent"] >= 0,

            "#059669",

            "#DC2626"
        )
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    plt.axvline(0, color="black")

    plt.xlabel(
        "RMSE Improvement of GARA-Net V2 (%)"
    )

    plt.title(
        f"GARA-Net V2 vs Reference Models: "
        f"{split.title()}"
    )

    plt.margins(x=0.18)

    save_figure(
        f"03_GARA_improvement_{split}.png"
    )

# ============================================================
# 23. FIGURE - GENERALIZATION
# ============================================================

group = generalization.set_index(
    "Model"
).loc[MODELS]

plt.figure(figsize=(11, 6))

bars = plt.bar(

    [SHORT[m] for m in MODELS],

    group["RMSE_Change_Percent"],

    color=[COLORS[m] for m in MODELS]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

plt.axhline(0, color="black")

plt.ylabel(
    "Test vs Validation RMSE Change (%)"
)

plt.title(
    "Temporal Generalization Performance"
)

plt.margins(y=0.20)

save_figure("04_generalization_gap.png")

# ============================================================
# 24. FIGURE - FIVE-SEED STABILITY
# ============================================================

group = stability.set_index(
    "Model"
).loc[MODELS]

plt.figure(figsize=(11, 6))

bars = plt.bar(

    [SHORT[m] for m in MODELS],

    group["Mean_RMSE"],

    yerr=group["SD_RMSE"],

    capsize=5,

    color=[COLORS[m] for m in MODELS],

    alpha=0.9
)

plt.bar_label(
    bars,
    fmt="%.3f",
    padding=8
)

plt.ylabel("Mean Validation RMSE")

plt.title(
    "Training Stability Across Five Random Seeds"
)

plt.ylim(
    0,
    group["Mean_RMSE"].max() * 1.22
)

save_figure("05_five_seed_stability.png")

plt.figure(figsize=(11, 6))

for i, model in enumerate(MODELS):

    values = seed_data.loc[

        seed_data["model"].eq(model),

        "rmse"
    ].to_numpy()

    offsets = np.linspace(
        -0.08, 0.08, len(values)
    )

    plt.scatter(

        i + offsets,

        values,

        s=55,

        color=COLORS[model],

        edgecolor="white",

        zorder=3
    )

plt.xticks(
    x,
    [SHORT[m] for m in MODELS]
)

plt.ylabel("Validation RMSE")

plt.title(
    "Individual Results Across Five Training Runs"
)

save_figure("06_individual_seed_results.png")

# ============================================================
# 25. FIGURE - ACTUAL VS PREDICTED TIME SERIES
# ============================================================

for split, frame in predictions.items():

    plt.figure(figsize=(17, 7))

    plt.plot(

        frame["target_date"],

        frame["Actual"],

        color="#111827",

        linewidth=2,

        label="Actual",

        zorder=5
    )

    for model in MODELS:

        plt.plot(

            frame["target_date"],

            frame[model],

            color=COLORS[model],

            linewidth=(
                1.8 if model == PROPOSED
                else 0.9
            ),

            alpha=(
                0.95 if model == PROPOSED
                else 0.55
            ),

            label=model
        )

    plt.xlabel("Target Date")

    plt.ylabel("PM2.5 Dataset Value")

    plt.title(
        f"Actual and Predicted PM2.5: "
        f"{split.title()} Period"
    )

    plt.legend(ncol=3)

    save_figure(
        f"07_all_forecasts_{split}.png"
    )

# ============================================================
# 26. FIGURE - PROPOSED MODEL FORECAST
# ============================================================

for split, frame in predictions.items():

    plt.figure(figsize=(16, 6))

    plt.plot(

        frame["target_date"],

        frame["Actual"],

        color="#111827",

        linewidth=1.8,

        label="Actual"
    )

    plt.plot(

        frame["target_date"],

        frame[PROPOSED],

        color=COLORS[PROPOSED],

        linewidth=1.6,

        label=PROPOSED
    )

    plt.xlabel("Target Date")

    plt.ylabel("PM2.5 Dataset Value")

    plt.title(
        f"GARA-Net V2 One-Day Forecast: "
        f"{split.title()}"
    )

    plt.legend()

    save_figure(
        f"08_GARA_forecast_{split}.png"
    )

# ============================================================
# 27. FIGURE - ACTUAL VS PREDICTED SCATTER
# ============================================================

frame = predictions["test"]

lower = frame[
    ["Actual"] + MODELS
].min().min()

upper = frame[
    ["Actual"] + MODELS
].max().max()

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.ravel()

for i, model in enumerate(MODELS):

    ax = axes[i]

    ax.scatter(

        frame["Actual"],

        frame[model],

        color=COLORS[model],

        alpha=0.65,

        s=24,

        edgecolors="none"
    )

    ax.plot(

        [lower, upper],

        [lower, upper],

        linestyle="--",

        color="black",

        linewidth=1
    )

    row = test[
        test["Model"].eq(model)
    ].iloc[0]

    ax.set_title(

        f"{model}\n"

        f"RMSE = {row['RMSE']:.3f}, "

        f"R² = {row['R2']:.3f}"
    )

    ax.set_xlabel("Actual")

    ax.set_ylabel("Predicted")

    ax.set_xlim(lower, upper)

    ax.set_ylim(lower, upper)

    ax.set_aspect("equal", adjustable="box")

axes[5].axis("off")

fig.suptitle(
    "Actual vs Predicted Values: Test Dataset",
    fontsize=17
)

save_figure("09_actual_predicted_scatter.png")

# ============================================================
# 28. FIGURE - RESIDUAL DISTRIBUTION
# ============================================================

for split, frame in predictions.items():

    errors = [

        frame[model].to_numpy()

        - frame["Actual"].to_numpy()

        for model in MODELS
    ]

    plt.figure(figsize=(11, 6))

    bp = plt.boxplot(

        errors,

        patch_artist=True,

        showmeans=True,

        widths=0.55
    )

    for patch, model in zip(
        bp["boxes"], MODELS
    ):

        patch.set_facecolor(
            COLORS[model]
        )

        patch.set_alpha(0.65)

    plt.xticks(

        np.arange(1, len(MODELS) + 1),

        [SHORT[m] for m in MODELS]
    )

    plt.axhline(

        0,

        color="black",

        linestyle="--"
    )

    plt.ylabel(
        "Residual (Predicted - Actual)"
    )

    plt.title(
        f"Residual Distribution: {split.title()}"
    )

    save_figure(
        f"10_residual_distribution_{split}.png"
    )

# ============================================================
# 29. FIGURE - MONTHLY PERFORMANCE
# ============================================================

for split in ["validation", "test"]:

    group = monthly[
        monthly["Split"].eq(split)
    ]

    plt.figure(figsize=(14, 6))

    for model in MODELS:

        values = group[
            group["Model"].eq(model)
        ].sort_values("Month")

        plt.plot(

            values["Month"],

            values["RMSE"],

            marker="o",

            linewidth=2,

            color=COLORS[model],

            label=model
        )

    plt.xticks(rotation=40)

    plt.ylabel("Monthly RMSE")

    plt.title(
        f"Monthly Forecasting Performance: "
        f"{split.title()}"
    )

    plt.legend()

    save_figure(
        f"11_monthly_performance_{split}.png"
    )

# ============================================================
# 30. FIGURE - ROBUSTNESS COMPARISON
# ============================================================

group = robust_ranking.sort_values(
    "Mean_Rank"
)

plt.figure(figsize=(10, 6))

bars = plt.barh(

    group["Model"],

    group["Mean_Rank"],

    color=[
        COLORS[m] for m in group["Model"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

plt.gca().invert_yaxis()

plt.xlim(0, 5.5)

plt.xlabel("Mean Rank - Lower is Better")

plt.title(
    "Overall Robustness Across 16 Stress Scenarios"
)

save_figure("12_robustness_ranking.png")

group = robust_ranking.set_index(
    "Model"
).loc[MODELS]

plt.figure(figsize=(11, 6))

bars = plt.bar(

    [SHORT[m] for m in MODELS],

    group["Scenario_Wins"],

    color=[COLORS[m] for m in MODELS]
)

plt.bar_label(
    bars,
    fmt="%.0f",
    padding=4
)

plt.ylim(0, 16)

plt.ylabel("Number of Scenario Wins")

plt.title(
    "Lowest Disturbed RMSE Across 16 Scenarios"
)

save_figure("13_robustness_scenario_wins.png")

# ============================================================
# 31. FIGURE - OPERATIONAL COST
# ============================================================

group = operational.set_index(
    "Model"
).loc[MODELS]

plt.figure(figsize=(11, 6))

b1 = plt.bar(

    x - width / 2,

    group["Validation_Cost"],

    width,

    color="#2563EB",

    label="Validation"
)

b2 = plt.bar(

    x + width / 2,

    group["Test_Cost"],

    width,

    color="#DC2626",

    label="Test"
)

plt.bar_label(b1, padding=3)

plt.bar_label(b2, padding=3)

plt.xticks(
    x,
    [SHORT[m] for m in MODELS]
)

plt.ylabel("Operational Cost Units")

plt.title(
    "Optimized Warning Cost: P90 Event, 5:1 Risk Ratio"
)

plt.legend()

save_figure("14_operational_cost.png")

# ============================================================
# 32. FIGURE - WARNING CLASSIFICATION
# ============================================================

plt.figure(figsize=(12, 6))

bar_width = 0.24

for i, metric in enumerate([

    "Test_Precision",

    "Test_Recall",

    "Test_F1"
]):

    bars = plt.bar(

        x + (i - 1) * bar_width,

        group[metric],

        bar_width,

        color=[
            "#2563EB",
            "#059669",
            "#DC2626"
        ][i],

        label=metric.replace(
            "Test_", ""
        )
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=2,
        fontsize=8
    )

plt.xticks(
    x,
    [SHORT[m] for m in MODELS]
)

plt.ylim(0, 1.05)

plt.ylabel("Classification Score")

plt.title(
    "High-Pollution Warning Performance"
)

plt.legend()

save_figure("15_warning_classification.png")

# ============================================================
# 33. FIGURE - MULTIDIMENSIONAL RANK HEATMAP
# ============================================================

rank_matrix = rankings.set_index(
    "Model"
)[rank_columns]

values = rank_matrix.to_numpy()

plt.figure(figsize=(14, 6))

plt.imshow(

    values,

    cmap="RdYlGn_r",

    vmin=1,

    vmax=5,

    aspect="auto"
)

plt.colorbar(label="Rank")

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        plt.text(

            j, i,

            f"{values[i, j]:.1f}",

            ha="center",

            va="center",

            fontweight="bold"
        )

plt.yticks(

    range(len(rank_matrix.index)),

    rank_matrix.index
)

plt.xticks(

    range(len(rank_columns)),

    [
        name.replace("_Rank", "")
        .replace("_", " ")

        for name in rank_columns
    ],

    rotation=35,

    ha="right"
)

plt.title(
    "Multidimensional Model Comparison"
)

save_figure("16_model_rank_heatmap.png")

# ============================================================
# 34. FIGURE - DESCRIPTIVE OVERALL RANK
# ============================================================

plt.figure(figsize=(10, 6))

bars = plt.barh(

    rankings["Model"],

    rankings["Mean_Descriptive_Rank"],

    color=[
        COLORS[m] for m in rankings["Model"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

plt.gca().invert_yaxis()

plt.xlim(0, 5.5)

plt.xlabel("Mean Descriptive Rank")

plt.title(
    "Equal-Weight Multidimensional Ranking"
)

save_figure("17_overall_descriptive_rank.png")

# ============================================================
# 35. FIGURE - PAIRWISE DAILY WIN HEATMAP
# ============================================================

for split in ["validation", "test"]:

    group = pairwise[
        pairwise["Split"].eq(split)
    ]

    matrix = group.pivot(

        index="Model_A",

        columns="Model_B",

        values="A_Win_Percent"

    ).reindex(

        index=MODELS,

        columns=MODELS
    )

    values = matrix.to_numpy()

    plt.figure(figsize=(9, 7))

    plt.imshow(

        values,

        cmap="RdYlGn",

        vmin=0,

        vmax=100
    )

    plt.colorbar(
        label="Row Model Win Percentage"
    )

    for i in range(len(MODELS)):

        for j in range(len(MODELS)):

            label = (

                "-"

                if np.isnan(values[i, j])

                else f"{values[i, j]:.1f}%"
            )

            plt.text(

                j, i,

                label,

                ha="center",

                va="center"
            )

    plt.xticks(

        range(len(MODELS)),

        [SHORT[m] for m in MODELS],

        rotation=25
    )

    plt.yticks(

        range(len(MODELS)),

        [SHORT[m] for m in MODELS]
    )

    plt.title(
        f"Pairwise Daily Absolute-Error Wins: "
        f"{split.title()}"
    )

    save_figure(
        f"18_pairwise_wins_{split}.png"
    )

# ============================================================
# 36. FIGURE - ACCURACY VS OPERATIONAL COST
# ============================================================

plt.figure(figsize=(10, 7))

for _, row in master.iterrows():

    model = row["Model"]

    plt.scatter(

        row["Test_RMSE"],

        row["Test_Operational_Cost"],

        s=150,

        color=COLORS[model],

        edgecolor="white",

        linewidth=1
    )

    plt.annotate(

        SHORT[model],

        (
            row["Test_RMSE"],

            row["Test_Operational_Cost"]
        ),

        xytext=(8, 8),

        textcoords="offset points"
    )

plt.xlabel("Test RMSE")

plt.ylabel("Test Operational Cost")

plt.title(
    "Accuracy and Operational Risk Trade-Off"
)

plt.margins(x=0.15, y=0.15)

save_figure("19_accuracy_cost_tradeoff.png")

# ============================================================
# 37. FIGURE - ACCURACY VS ROBUSTNESS
# ============================================================

plt.figure(figsize=(10, 7))

for _, row in master.iterrows():

    model = row["Model"]

    plt.scatter(

        row["Test_RMSE"],

        row["Robustness_Mean_Rank"],

        s=150,

        color=COLORS[model],

        edgecolor="white",

        linewidth=1
    )

    plt.annotate(

        SHORT[model],

        (
            row["Test_RMSE"],

            row["Robustness_Mean_Rank"]
        ),

        xytext=(8, 8),

        textcoords="offset points"
    )

plt.xlabel("Test RMSE")

plt.ylabel("Mean Robustness Rank")

plt.title(
    "Forecasting Accuracy and Robustness Trade-Off"
)

plt.margins(x=0.15, y=0.15)

save_figure("20_accuracy_robustness_tradeoff.png")

# ============================================================
# 38. INTEGRITY CHECKS
# ============================================================

checks = []


def check(name, condition):

    checks.append({

        "Check": name,

        "Status": (
            "PASS" if condition else "FAIL"
        )
    })


check(

    "Validation sample count",

    len(predictions["validation"]) == 304
)

check(

    "Test sample count",

    len(predictions["test"]) == 230
)

check(

    "All original RMSE results reproduced",

    verification["Status"].eq("PASS").all()
)

check(

    "Five finalized models included",

    set(master["Model"]) == set(MODELS)
)

check(

    "Ten regression evaluations",

    len(performance) == 10
)

check(

    "Five repeated runs per model",

    stability["Runs"].eq(5).all()
)

check(

    "Sixteen robustness scenarios",

    robustness.groupby([
        "Experiment", "Level"
    ]).ngroups == 16
)

check(

    "All five models evaluated in every stress scenario",

    robustness.groupby([
        "Experiment", "Level"
    ])["Model"].nunique().eq(5).all()
)

check(

    "Five operational evaluations",

    len(operational) == 5
)

check(

    "Daily comparison sample count",

    len(daily) == (304 + 230) * 5
)

check(

    "No duplicate daily model predictions",

    not daily.duplicated([

        "Split",

        "Model",

        "Target_Date"

    ]).any()
)

check(

    "No overlapping validation and test targets",

    set(
        predictions["validation"]["target_date"]
    ).isdisjoint(

        predictions["test"]["target_date"]
    )
)

check(

    "Pairwise comparisons complete",

    len(pairwise) == 2 * 5 * 4
)

check(

    "Pairwise wins losses and ties consistent",

    (
        pairwise["A_Wins"]

        + pairwise["A_Losses"]

        + pairwise["Ties"]

    ).eq(pairwise["Samples"]).all()
)

check(

    "Master comparison contains finite metrics",

    np.isfinite(

        master.select_dtypes(
            include=np.number
        ).to_numpy()

    ).all()
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "24_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all()

# ============================================================
# 39. FINAL TERMINAL RESULTS
# ============================================================

print("\n" + "=" * 85)

print("MASTER REGRESSION COMPARISON")

print("=" * 85)

print(

    master[[

        "Model",

        "Validation_RMSE",

        "Validation_R2",

        "Test_RMSE",

        "Test_R2",

        "Test_MAE",

        "Test_MAPE",

        "Test_RMSE_Rank"

    ]].round(4).to_string(index=False)
)

print("\n--- GENERALIZATION PERFORMANCE ---")

print(

    generalization[[

        "Model",

        "RMSE_Validation",

        "RMSE_Test",

        "RMSE_Change_Percent",

        "R2_Change"

    ]].round(4).to_string(index=False)
)

print("\n--- CHRONOLOGICAL CV ---")

print(
    cv_summary.round(4)
    .to_string(index=False)
)

print("\n--- FIVE-SEED STABILITY ---")

print(

    stability.sort_values(
        "Mean_RMSE"
    ).round(4).to_string(index=False)
)

print("\n--- STATISTICAL SIGNIFICANCE ---")

print(
    statistical.round(4)
    .to_string(index=False)
)

print("\n--- OPERATIONAL PERFORMANCE ---")

print(

    operational[[

        "Model",

        "Validation_Cost",

        "Test_Cost",

        "Test_Precision",

        "Test_Recall",

        "Test_F1",

        "Test_ROC_AUC",

        "Test_Cost_Rank"

    ]].round(4).to_string(index=False)
)

print("\n--- ROBUSTNESS PERFORMANCE ---")

print(
    robust_ranking.round(4)
    .to_string(index=False)
)

print("\n--- MULTIDIMENSIONAL RANKINGS ---")

print(
    rankings.round(4)
    .to_string(index=False)
)

# ============================================================
# 40. FINAL OVERVIEW
# ============================================================

gara_test = test[
    test["Model"].eq(PROPOSED)
].iloc[0]

gara_validation = validation[
    validation["Model"].eq(PROPOSED)
].iloc[0]

gara_skill = skill[

    skill["Model"].eq(PROPOSED)

    & skill["Split"].eq("test")

].iloc[0]

gara_robust = robust_ranking[
    robust_ranking["Model"].eq(PROPOSED)
].iloc[0]

gara_operational = operational[
    operational["Model"].eq(PROPOSED)
].iloc[0]

runtime = time.perf_counter() - START

overview = pd.DataFrame([{

    "Forecast_Horizon_Days": 1,

    "Models_Compared": len(MODELS),

    "Validation_Samples": 304,

    "Test_Samples": 230,

    "Best_Validation_RMSE_Model":

        validation.loc[
            validation["RMSE"].idxmin(),
            "Model"
        ],

    "Best_Test_RMSE_Model":

        test.loc[
            test["RMSE"].idxmin(),
            "Model"
        ],

    "GARA_Validation_RMSE":
        gara_validation["RMSE"],

    "GARA_Validation_R2":
        gara_validation["R2"],

    "GARA_Test_RMSE":
        gara_test["RMSE"],

    "GARA_Test_R2":
        gara_test["R2"],

    "GARA_Test_RMSE_Reduction_vs_Persistence":

        gara_skill["RMSE_Reduction_Percent"],

    "GARA_Robustness_Mean_Rank":

        gara_robust["Mean_Rank"],

    "GARA_Robustness_Scenario_Wins":

        gara_robust["Scenario_Wins"],

    "GARA_Test_Operational_Cost":

        gara_operational["Test_Cost"],

    "GARA_Test_Operational_Cost_Rank":

        gara_operational["Test_Cost_Rank"],

    "Best_Descriptive_Overall_Rank":

        rankings.iloc[0]["Model"],

    "Supporting_Tables_Archived":

        len(inventory),

    "Cost_Source_Directories_Found":

        len(cost_directories),

    "Comparison_Tables": 25,

    "Figures_Generated":

        len(list(FIGURES.glob("*.png"))),

    "Integrity_Checks_Passed":

        int(integrity["Status"].eq("PASS").sum()),

    "Models_Retrained": False,

    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "25_final_comparison_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 11A COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print(
    "\nRuntime:",
    round(runtime, 2),
    "seconds"
)

print("Tables saved to:", TABLES)

print("Figures saved to:", FIGURES)

print("Supporting evidence:", ARCHIVE)

print("\nSCIENTIFIC NOTES:")

print(
    "1. All original predictions and models "
    "remain unchanged."
)

print(
    "2. Validation and test metrics were "
    "recomputed from verified predictions."
)

print(
    "3. GARA-Net V2 original CV used four "
    "meta-validation folds."
)

print(
    "4. Five-seed stability and chronological "
    "CV measure different properties."
)

print(
    "5. Operational costs were transcribed "
    "from verified Stage 10C results."
)

print(
    "6. Composite rankings use descriptive "
    "equal weighting of selected metrics."
)

print(
    "7. Ranking differences do not establish "
    "statistical significance."
)

print(
    "8. Validation-test differences may reflect "
    "temporal distribution shift."
)

print(
    "9. PM2.5 measurement units remain "
    "unverified; no physical units are assumed."
)

print(
    "10. Previously inspected test results "
    "are retrospective evidence."
)
