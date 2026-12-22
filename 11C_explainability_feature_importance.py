
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 11C - EXPLAINABILITY AND FEATURE IMPORTANCE
# ============================================================

from pathlib import Path
import ast
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.special import softmax
from scipy.stats import spearmanr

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

SCRIPT_DIR = Path(__file__).resolve().parent

DATA = ROOT / "processed_data"
MODELS = ROOT / "models"
PRED = ROOT / "predictions"

TABLES = ROOT / "tables" / "Explainability"
FIGURES = ROOT / "figures" / "Explainability"

for folder in [TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

PERMUTATION_REPEATS = 5

BLOCK_SIZE = 7

TOP_FEATURES = 20

RUN_SHAP = True

SHAP_SAMPLES = 100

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
print("STAGE 11C - EXPLAINABILITY AND FEATURE IMPORTANCE")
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


def rmse(actual, predicted):

    return np.sqrt(
        np.mean(
            (
                np.asarray(actual)
                - np.asarray(predicted)
            ) ** 2
        )
    )


def mae(actual, predicted):

    return np.mean(
        np.abs(
            np.asarray(actual)
            - np.asarray(predicted)
        )
    )


def season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


# ============================================================
# 3. LOAD DATASET
# ============================================================

dataset = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv",
    parse_dates=["date", "target_date"]
)

features = pd.read_csv(
    DATA / "Feature_Columns.csv"
)["Feature"].tolist()

dataset = dataset.sort_values(
    "date"
).reset_index(drop=True)

train = dataset.loc[
    dataset["split"].eq("train")
].copy().reset_index(drop=True)

validation = dataset.loc[
    dataset["split"].eq("validation")
].copy().reset_index(drop=True)

test = dataset.loc[
    dataset["split"].eq("test")
].copy().reset_index(drop=True)

assert len(train) == 1271
assert len(validation) == 304
assert len(test) == 230
assert len(features) == 107

assert dataset["date"].is_unique

assert np.isfinite(
    dataset[features].to_numpy(dtype=float)
).all()

print("\nTraining samples:", len(train))
print("Validation samples:", len(validation))
print("Test samples:", len(test))
print("Engineered features:", len(features))

# ============================================================
# 4. LOAD ORIGINAL TRAINED MODELS
# ============================================================

rf_artifact = joblib.load(
    MODELS / "Random_Forest_H1_Model.joblib"
)

ridge_artifact = joblib.load(
    MODELS / "Ridge_H1_Model.joblib"
)

gara_artifact = joblib.load(
    MODELS / "GARA_Net_V2_H1_Model.joblib"
)

rf_model = rf_artifact["model"]

rf_features = rf_artifact["feature_columns"]

ridge_model = ridge_artifact["model"]

ridge_features = ridge_artifact["feature_columns"]

experts = gara_artifact["Experts"]

meta_model = gara_artifact["Meta_Model"]

config = gara_artifact["Configuration"]

expert_names = meta_model["Experts"]

ALPHA = float(config["Alpha"])
BETA = float(config["Beta"])
TEMPERATURE = float(config["Temperature"])

assert expert_names == ["RF", "Ridge"]

assert np.isclose(ALPHA, 0.75)
assert np.isclose(BETA, 0.25)
assert np.isclose(TEMPERATURE, 2.0)

print("\nRandom Forest features:", len(rf_features))
print("Ridge features:", len(ridge_features))
print("GARA-Net V2 experts:", expert_names)

# ============================================================
# 5. REUSE EXACT STAGE 9B INFERENCE FUNCTIONS
# ============================================================
#
# Extract only the required definitions.
# Do not import or execute the full training script.
# ============================================================

source_path = SCRIPT_DIR / "09_gara_net.py"

if not source_path.exists():

    raise FileNotFoundError(
        f"Original Stage 9B script not found: {source_path}"
    )

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required_functions = {
    "gate_context",
    "meta_components",
    "combine"
}

required_constants = {
    "CONTEXT",
    "RELIABILITY"
}

selected_nodes = []

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in required_functions:
            selected_nodes.append(node)

    elif isinstance(node, ast.Assign):

        names = {
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        }

        if names & required_constants:
            selected_nodes.append(node)

namespace = {
    "np": np,
    "pd": pd,
    "softmax": softmax
}

module = ast.Module(
    body=selected_nodes,
    type_ignores=[]
)

exec(
    compile(
        ast.fix_missing_locations(module),
        str(source_path),
        "exec"
    ),
    namespace
)

for name in required_functions | required_constants:

    assert name in namespace, (
        f"Could not recover Stage 9B definition: {name}"
    )

meta_components = namespace["meta_components"]

combine = namespace["combine"]

CONTEXT = namespace["CONTEXT"]

RELIABILITY = namespace["RELIABILITY"]

print("\nOriginal inference functions recovered.")

# ============================================================
# 6. MODEL PREDICTION FUNCTIONS
# ============================================================

def predict_rf(frame):

    return rf_model.predict(
        frame[rf_features]
    )


def predict_ridge(frame):

    return ridge_model.predict(
        frame[ridge_features]
    )


def predict_gara(frame, details=False):

    work = frame.copy()

    work["Persistence"] = work["pm25_current"]

    for name in expert_names:

        artifact = experts[name]

        work[name] = artifact["Model"].predict(
            work[artifact["Features"]]
        )

    components = meta_components(
        meta_model,
        work
    )

    prediction, weights = combine(
        components,
        config["Gate"],
        TEMPERATURE,
        ALPHA,
        BETA
    )

    if details:

        return prediction, weights, components, work

    return prediction


PREDICTORS = {
    "Random Forest": predict_rf,
    "Ridge Regression": predict_ridge,
    "GARA-Net V2": predict_gara
}

# ============================================================
# 7. VERIFY ORIGINAL PREDICTION REPRODUCTION
# ============================================================

reproduction_rows = []

for split, frame in [
    ("validation", validation),
    ("test", test)
]:

    reference = pd.read_csv(
        ROOT / "tables"
        / "Statistical_Significance"
        / f"01_aligned_{split}_predictions.csv",
        parse_dates=["date", "target_date"]
    )

    reference = reference.set_index(
        ["date", "target_date"]
    ).loc[
        pd.MultiIndex.from_frame(
            frame[["date", "target_date"]]
        )
    ].reset_index()

    np.testing.assert_allclose(
        reference["Actual"],
        frame["target"],
        atol=1e-8,
        rtol=0
    )

    for name, predictor in PREDICTORS.items():

        predicted = predictor(frame)

        difference = np.max(
            np.abs(
                predicted - reference[name]
            )
        )

        passed = np.allclose(
            predicted,
            reference[name],
            atol=1e-5,
            rtol=1e-7
        )

        reproduction_rows.append({
            "Split": split,
            "Model": name,
            "Samples": len(frame),
            "Reconstructed_RMSE": rmse(
                frame["target"],
                predicted
            ),
            "Original_RMSE": rmse(
                frame["target"],
                reference[name]
            ),
            "Maximum_Prediction_Difference":
                difference,
            "Status": "PASS" if passed else "FAIL"
        })

reproduction = pd.DataFrame(
    reproduction_rows
)

save_table(
    reproduction,
    "01_prediction_reproduction.csv"
)

print("\n--- PREDICTION REPRODUCTION ---")

print(
    reproduction.round(8).to_string(index=False)
)

assert reproduction["Status"].eq("PASS").all(), (
    "Original predictions not reproduced. "
    "Stop before explainability analysis."
)

# ============================================================
# 8. FEATURE CATEGORY MAPPING
# ============================================================

dictionary = pd.read_csv(
    ROOT / "tables"
    / "Feature_Engineering"
    / "01_feature_dictionary.csv"
)

assert {"Feature", "Category"}.issubset(
    dictionary.columns
)

assert dictionary["Feature"].is_unique

category_map = dictionary.set_index(
    "Feature"
)["Category"].to_dict()

assert all(
    feature in category_map
    for feature in features
)

def broad_category(feature):

    if (
        "missing" in feature
        or "gap_age" in feature
        or "observed_fraction" in feature
    ):
        return "Monitoring reliability"

    if feature.startswith(
        (
            "month_",
            "day_of_year_",
            "day_of_week_"
        )
    ):
        return "Calendar and seasonality"

    if feature.startswith("pm25_"):
        return "PM2.5 history and dynamics"

    return "Meteorology"

broad_map = {
    feature: broad_category(feature)
    for feature in features
}

feature_groups = {}

for feature in features:

    group = broad_map[feature]

    feature_groups.setdefault(
        group, []
    ).append(feature)

save_table(
    pd.DataFrame([
        {
            "Feature": f,
            "Original_Category": category_map[f],
            "Broad_Category": broad_map[f]
        }
        for f in features
    ]),
    "02_feature_categories.csv"
)

# ============================================================
# 9. RANDOM FOREST IMPURITY IMPORTANCE
# ============================================================

rf_importance = pd.DataFrame({
    "Feature": rf_features,
    "Importance": rf_model.feature_importances_
})

rf_importance["Category"] = (
    rf_importance["Feature"].map(broad_map)
)

rf_importance["Importance_Percent"] = (
    100 * rf_importance["Importance"]
)

rf_importance = rf_importance.sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)

rf_importance["Rank"] = (
    np.arange(len(rf_importance)) + 1
)

save_table(
    rf_importance,
    "03_RF_impurity_importance.csv"
)

rf_group = rf_importance.groupby(
    "Category",
    as_index=False
)["Importance_Percent"].sum()

rf_group = rf_group.sort_values(
    "Importance_Percent",
    ascending=False
)

save_table(
    rf_group,
    "04_RF_grouped_importance.csv"
)

top = rf_importance.head(
    TOP_FEATURES
).sort_values("Importance_Percent")

plt.figure(figsize=(11, 9))

plt.barh(
    top["Feature"],
    top["Importance_Percent"],
    color="#2563EB"
)

plt.xlabel("Impurity importance (%)")
plt.title("Random Forest: Top Feature Importances")

save_figure("01_RF_feature_importance.png")

plt.figure(figsize=(9, 5))

bars = plt.barh(
    rf_group["Category"],
    rf_group["Importance_Percent"],
    color="#2563EB"
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

plt.xlabel("Total impurity importance (%)")
plt.title("Random Forest: Feature Group Importance")
plt.margins(x=0.2)

save_figure("02_RF_group_importance.png")

# ============================================================
# 10. RIDGE STANDARDIZED COEFFICIENTS
# ============================================================

ridge_estimator = ridge_model.steps[-1][1]

coefficients = np.asarray(
    ridge_estimator.coef_
).reshape(-1)

assert len(coefficients) == len(ridge_features)

ridge_importance = pd.DataFrame({
    "Feature": ridge_features,
    "Coefficient": coefficients,
    "Absolute_Coefficient": np.abs(coefficients)
})

ridge_importance["Category"] = (
    ridge_importance["Feature"].map(broad_map)
)

ridge_importance["Direction"] = np.where(
    ridge_importance["Coefficient"] >= 0,
    "Positive",
    "Negative"
)

ridge_importance = ridge_importance.sort_values(
    "Absolute_Coefficient",
    ascending=False
).reset_index(drop=True)

ridge_importance["Rank"] = (
    np.arange(len(ridge_importance)) + 1
)

save_table(
    ridge_importance,
    "05_Ridge_standardized_coefficients.csv"
)

ridge_group = ridge_importance.groupby(
    "Category",
    as_index=False
)["Absolute_Coefficient"].sum()

ridge_group["Coefficient_Share_Percent"] = (
    100
    * ridge_group["Absolute_Coefficient"]
    / ridge_group["Absolute_Coefficient"].sum()
)

save_table(
    ridge_group,
    "06_Ridge_grouped_coefficients.csv"
)

top = ridge_importance.head(
    TOP_FEATURES
).sort_values("Coefficient")

plt.figure(figsize=(11, 9))

plt.barh(
    top["Feature"],
    top["Coefficient"],
    color=np.where(
        top["Coefficient"] >= 0,
        "#2563EB",
        "#DC2626"
    )
)

plt.axvline(0, color="black", linewidth=1)

plt.xlabel("Coefficient per standardized input unit")
plt.title("Ridge Regression: Standardized Coefficients")

save_figure("03_Ridge_coefficients.png")

# ============================================================
# 11. BLOCK PERMUTATION FUNCTION
# ============================================================
#
# Shuffle consecutive blocks of evaluated observations.
#
# This preserves some short-range temporal structure,
# unlike fully independent random permutation.
#
# Blocks contain evaluated rows, not calendar days.
# ============================================================

def block_permutation(n, rng, block_size=7):

    blocks = [
        np.arange(i, min(i + block_size, n))
        for i in range(0, n, block_size)
    ]

    order = rng.permutation(len(blocks))

    return np.concatenate([
        blocks[i] for i in order
    ])


def permutation_analysis(
    frame,
    predictor,
    groups,
    model_name,
    split_name
):

    actual = frame["target"].to_numpy()

    baseline = rmse(
        actual,
        predictor(frame)
    )

    rng = np.random.default_rng(SEED)

    permutations = [
        block_permutation(
            len(frame),
            rng,
            BLOCK_SIZE
        )
        for _ in range(PERMUTATION_REPEATS)
    ]

    rows = []

    for name, columns in groups.items():

        for repeat, indices in enumerate(
            permutations, start=1
        ):

            modified = frame.copy()

            modified[columns] = (
                frame[columns]
                .iloc[indices]
                .to_numpy()
            )

            predicted = predictor(modified)

            score = rmse(
                actual,
                predicted
            )

            rows.append({
                "Model": model_name,
                "Split": split_name,
                "Feature_or_Group": name,
                "Features_Permuted": len(columns),
                "Repeat": repeat,
                "Baseline_RMSE": baseline,
                "Permuted_RMSE": score,
                "RMSE_Increase": score - baseline,
                "RMSE_Increase_Percent":
                    100 * (score - baseline)
                    / baseline
            })

    return pd.DataFrame(rows)


def summarize_permutation(raw):

    summary = raw.groupby(
        [
            "Model",
            "Split",
            "Feature_or_Group",
            "Features_Permuted"
        ],
        as_index=False
    ).agg(
        Mean_RMSE_Increase=(
            "RMSE_Increase", "mean"
        ),
        SD_RMSE_Increase=(
            "RMSE_Increase", "std"
        ),
        Mean_Increase_Percent=(
            "RMSE_Increase_Percent", "mean"
        ),
        Repeats=(
            "Repeat", "count"
        )
    )

    summary["Rank"] = summary.groupby(
        ["Model", "Split"]
    )["Mean_RMSE_Increase"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    return summary.sort_values(
        ["Model", "Split", "Rank"]
    )


# ============================================================
# 12. INDIVIDUAL PERMUTATION IMPORTANCE
# ============================================================
#
# Use validation for the primary explanation.
#
# Include all inputs actually used by each model.
# ============================================================

gara_features = set(CONTEXT)

if meta_model["Use_Reliability"]:

    gara_features.update(RELIABILITY)

gara_features.add("pm25_current")

for name in expert_names:

    gara_features.update(
        experts[name]["Features"]
    )

gara_features = [
    f for f in features
    if f in gara_features
]

used_features = {
    "Random Forest": rf_features,
    "Ridge Regression": ridge_features,
    "GARA-Net V2": gara_features
}

permutation_frames = []

print("\n--- INDIVIDUAL PERMUTATION IMPORTANCE ---")

for name, predictor in PREDICTORS.items():

    print(
        f"Analyzing {name}: "
        f"{len(used_features[name])} features",
        flush=True
    )

    groups = {
        feature: [feature]
        for feature in used_features[name]
    }

    result = permutation_analysis(
        validation,
        predictor,
        groups,
        name,
        "validation"
    )

    permutation_frames.append(result)

    print("Completed:", name, flush=True)

permutation_raw = pd.concat(
    permutation_frames,
    ignore_index=True
)

permutation_summary = summarize_permutation(
    permutation_raw
)

save_table(
    permutation_raw,
    "07_individual_permutation_raw.csv"
)

save_table(
    permutation_summary,
    "08_individual_permutation_summary.csv"
)

# ============================================================
# 13. INDIVIDUAL PERMUTATION FIGURES
# ============================================================

for name in PREDICTORS:

    group = permutation_summary.loc[
        permutation_summary["Model"].eq(name)
    ].head(TOP_FEATURES)

    group = group.sort_values(
        "Mean_RMSE_Increase"
    )

    plt.figure(figsize=(11, 9))

    plt.barh(
        group["Feature_or_Group"],
        group["Mean_RMSE_Increase"],
        xerr=group["SD_RMSE_Increase"],
        capsize=3,
        color=np.where(
            group["Mean_RMSE_Increase"] >= 0,
            "#059669",
            "#DC2626"
        )
    )

    plt.axvline(0, color="black", linewidth=1)

    plt.xlabel("Mean increase in validation RMSE")

    plt.title(
        f"{name}: Block Permutation Importance"
    )

    save_figure(
        "04_permutation_"
        + name.replace(" ", "_")
        + ".png"
    )

# ============================================================
# 14. GROUPED PERMUTATION IMPORTANCE
# ============================================================
#
# Permute all features in a category together.
# Use the same row permutation for the entire group.
#
# Evaluate both validation and test retrospectively.
# ============================================================

group_frames = []

print("\n--- GROUPED PERMUTATION IMPORTANCE ---")

for split_name, frame in [
    ("validation", validation),
    ("test", test)
]:

    for name, predictor in PREDICTORS.items():

        groups = {}

        for category, columns in feature_groups.items():

            relevant = [
                f for f in columns
                if f in used_features[name]
            ]

            if relevant:
                groups[category] = relevant

        result = permutation_analysis(
            frame,
            predictor,
            groups,
            name,
            split_name
        )

        group_frames.append(result)

        print(
            "Completed:",
            split_name,
            name,
            flush=True
        )

group_raw = pd.concat(
    group_frames,
    ignore_index=True
)

group_summary = summarize_permutation(
    group_raw
)

save_table(
    group_raw,
    "09_grouped_permutation_raw.csv"
)

save_table(
    group_summary,
    "10_grouped_permutation_summary.csv"
)

for split_name in ["validation", "test"]:

    group = group_summary.loc[
        group_summary["Split"].eq(split_name)
    ]

    pivot = group.pivot(
        index="Feature_or_Group",
        columns="Model",
        values="Mean_RMSE_Increase"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 7),
        color=[
            "#059669",
            "#2563EB",
            "#D97706"
        ]
    )

    ax.axhline(0, color="black", linewidth=1)

    plt.ylabel("Mean RMSE increase")

    plt.title(
        f"Grouped Permutation Importance: "
        f"{split_name.title()}"
    )

    plt.xticks(rotation=20, ha="right")

    save_figure(
        f"05_grouped_importance_{split_name}.png"
    )

# ============================================================
# 15. GARA-NET V2 FORECAST DECOMPOSITION
# ============================================================
#
# Effective RF weight:
# (1 - alpha) + alpha * gate_RF
#
# Effective Ridge weight:
# alpha * gate_Ridge
#
# Final forecast:
# Effective_RF * RF
# + Effective_Ridge * Ridge
# + beta * residual
# + nonnegative clipping adjustment
# ============================================================

decomposition_frames = []

for split_name, frame in [
    ("validation", validation),
    ("test", test)
]:

    prediction, weights, components, work = (
        predict_gara(frame, details=True)
    )

    output = frame[[
        "date",
        "target_date",
        "target",
        "pm25_current",
        "pm25_missing_current",
        "gap_age_current",
        "observed_fraction_7",
        "observed_fraction_30"
    ]].copy()

    output["Split"] = split_name

    output = output.rename(
        columns={"target": "Actual"}
    )

    output["Season"] = (
        output["target_date"].dt.month.map(season)
    )

    output["Origin_Status"] = np.where(
        output["pm25_missing_current"].eq(1),
        "Imputed",
        "Observed"
    )

    output["RF_Prediction"] = work["RF"]

    output["Ridge_Prediction"] = work["Ridge"]

    output["Gate_RF_Weight"] = weights[:, 0]

    output["Gate_Ridge_Weight"] = weights[:, 1]

    output["Effective_RF_Weight"] = (
        1 - ALPHA
        + ALPHA * weights[:, 0]
    )

    output["Effective_Ridge_Weight"] = (
        ALPHA * weights[:, 1]
    )

    output["RF_Contribution"] = (
        output["Effective_RF_Weight"]
        * output["RF_Prediction"]
    )

    output["Ridge_Contribution"] = (
        output["Effective_Ridge_Weight"]
        * output["Ridge_Prediction"]
    )

    output["Before_Residual"] = (
        output["RF_Contribution"]
        + output["Ridge_Contribution"]
    )

    output["Raw_Residual_Estimate"] = (
        components["Residual"]
    )

    output["Residual_Correction"] = (
        BETA * components["Residual"]
    )

    output["Unclipped_Prediction"] = (
        output["Before_Residual"]
        + output["Residual_Correction"]
    )

    output["Clipping_Adjustment"] = (
        prediction
        - output["Unclipped_Prediction"]
    )

    output["Predicted"] = prediction

    output["Absolute_Error"] = np.abs(
        prediction - output["Actual"]
    )

    output["Expert_Disagreement"] = np.abs(
        output["RF_Prediction"]
        - output["Ridge_Prediction"]
    )

    output["Error_Before_Residual"] = np.abs(
        np.maximum(
            output["Before_Residual"], 0
        ) - output["Actual"]
    )

    output["Residual_Error_Improvement"] = (
        output["Error_Before_Residual"]
        - output["Absolute_Error"]
    )

    decomposition_frames.append(output)

decomposition = pd.concat(
    decomposition_frames,
    ignore_index=True
)

save_table(
    decomposition,
    "11_complete_forecast_decomposition.csv"
)

# ============================================================
# 16. EXPERT WEIGHT SUMMARY
# ============================================================

weight_columns = [
    "Gate_RF_Weight",
    "Gate_Ridge_Weight",
    "Effective_RF_Weight",
    "Effective_Ridge_Weight"
]

weight_summary = decomposition.groupby(
    "Split"
)[weight_columns].agg(
    ["mean", "std", "min", "max"]
)

weight_summary.columns = [
    f"{column}_{stat}"
    for column, stat in weight_summary.columns
]

weight_summary = weight_summary.reset_index()

save_table(
    weight_summary,
    "12_expert_weight_summary.csv"
)

plt.figure(figsize=(10, 6))

for split_name, color in [
    ("validation", "#2563EB"),
    ("test", "#D97706")
]:

    group = decomposition.loc[
        decomposition["Split"].eq(split_name)
    ]

    plt.hist(
        group["Effective_RF_Weight"],
        bins=np.linspace(0.25, 1, 31),
        alpha=0.55,
        color=color,
        label=split_name.title()
    )

plt.xlabel("Effective Random Forest weight")
plt.ylabel("Number of forecasts")
plt.title("Distribution of Effective RF Weights")
plt.legend()

save_figure("06_effective_RF_weight_distribution.png")

for split_name in ["validation", "test"]:

    group = decomposition.loc[
        decomposition["Split"].eq(split_name)
    ]

    plt.figure(figsize=(14, 5))

    plt.plot(
        group["date"],
        group["Effective_RF_Weight"],
        color="#2563EB",
        label="Random Forest"
    )

    plt.plot(
        group["date"],
        group["Effective_Ridge_Weight"],
        color="#D97706",
        label="Ridge Regression"
    )

    plt.ylim(0, 1.02)

    plt.ylabel("Effective weight")
    plt.title(
        f"GARA-Net V2 Expert Weights: "
        f"{split_name.title()}"
    )

    plt.legend()

    save_figure(
        f"07_expert_weights_{split_name}.png"
    )

# ============================================================
# 17. RELIABILITY AND SEASONAL WEIGHT ANALYSIS
# ============================================================

def summarize_weights(frame, grouping):

    rows = []

    for key, group in frame.groupby(
        grouping,
        observed=True
    ):

        if not isinstance(key, tuple):
            key = (key,)

        row = dict(zip(grouping, key))

        row.update({
            "Samples": len(group),
            "Mean_Gate_RF_Weight":
                group["Gate_RF_Weight"].mean(),
            "Mean_Gate_Ridge_Weight":
                group["Gate_Ridge_Weight"].mean(),
            "Mean_Effective_RF_Weight":
                group["Effective_RF_Weight"].mean(),
            "Mean_Effective_Ridge_Weight":
                group["Effective_Ridge_Weight"].mean(),
            "Mean_Residual_Correction":
                group["Residual_Correction"].mean(),
            "Mean_Expert_Disagreement":
                group["Expert_Disagreement"].mean(),
            "RMSE": rmse(
                group["Actual"],
                group["Predicted"]
            )
        })

        rows.append(row)

    return pd.DataFrame(rows)


reliability_summary = summarize_weights(
    decomposition,
    ["Split", "Origin_Status"]
)

seasonal_summary = summarize_weights(
    decomposition,
    ["Split", "Season"]
)

decomposition["Reliability_Group"] = pd.cut(
    decomposition["observed_fraction_7"],
    bins=[-0.001, 0.5, 0.8, 0.999999, 1.000001],
    labels=[
        "Low",
        "Moderate",
        "High",
        "Complete"
    ]
)

reliability_groups = summarize_weights(
    decomposition,
    ["Split", "Reliability_Group"]
)

save_table(
    reliability_summary,
    "13_weights_by_origin_status.csv"
)

save_table(
    seasonal_summary,
    "14_weights_by_season.csv"
)

save_table(
    reliability_groups,
    "15_weights_by_reliability_group.csv"
)

for label, summary, group_col in [
    (
        "Origin_Status",
        reliability_summary,
        "Origin_Status"
    ),
    (
        "Season",
        seasonal_summary,
        "Season"
    ),
    (
        "Reliability",
        reliability_groups,
        "Reliability_Group"
    )
]:

    for split_name in ["validation", "test"]:

        group = summary.loc[
            summary["Split"].eq(split_name)
        ].copy()

        group["Label"] = (
            group[group_col].astype(str)
            + " (n="
            + group["Samples"].astype(str)
            + ")"
        )

        plot_data = group.set_index("Label")[[
            "Mean_Effective_RF_Weight",
            "Mean_Effective_Ridge_Weight"
        ]]

        plot_data.columns = [
            "Random Forest",
            "Ridge Regression"
        ]

        plot_data.plot(
            kind="bar",
            stacked=True,
            figsize=(10, 6),
            color=["#2563EB", "#D97706"]
        )

        plt.ylim(0, 1.05)
        plt.ylabel("Mean effective weight")

        plt.title(
            f"Expert Weights by {label}: "
            f"{split_name.title()}"
        )

        plt.xticks(rotation=20, ha="right")

        save_figure(
            f"08_weights_{label}_{split_name}.png"
        )

# ============================================================
# 18. WEIGHT-CONTEXT CORRELATIONS
# ============================================================

correlation_rows = []

context_variables = [
    "pm25_current",
    "gap_age_current",
    "pm25_missing_current",
    "observed_fraction_7",
    "observed_fraction_30",
    "Expert_Disagreement"
]

for split_name in ["validation", "test"]:

    group = decomposition.loc[
        decomposition["Split"].eq(split_name)
    ]

    for variable in context_variables:

        if (
            group[variable].nunique() < 2
            or group["Effective_RF_Weight"].nunique() < 2
        ):

            rho = np.nan

        else:

            rho = spearmanr(
                group[variable],
                group["Effective_RF_Weight"]
            ).statistic

        correlation_rows.append({
            "Split": split_name,
            "Variable": variable,
            "Samples": len(group),
            "Spearman_Rho": rho
        })

correlations = pd.DataFrame(
    correlation_rows
)

save_table(
    correlations,
    "16_weight_context_correlations.csv"
)

pivot = correlations.pivot(
    index="Variable",
    columns="Split",
    values="Spearman_Rho"
)

pivot.plot(
    kind="barh",
    figsize=(10, 6),
    color=["#D97706", "#2563EB"]
)

plt.axvline(0, color="black", linewidth=1)
plt.xlim(-1, 1)
plt.xlabel("Spearman rank correlation")
plt.title("Effective RF Weight and Forecast Context")

save_figure("09_weight_context_correlations.png")

# ============================================================
# 19. RESIDUAL CORRECTION ANALYSIS
# ============================================================

residual_rows = []

for split_name, group in decomposition.groupby(
    "Split"
):

    before = np.maximum(
        group["Before_Residual"], 0
    )

    after = group["Predicted"]

    before_rmse = rmse(
        group["Actual"],
        before
    )

    after_rmse = rmse(
        group["Actual"],
        after
    )

    improvement = (
        group["Residual_Error_Improvement"]
    )

    residual_rows.append({
        "Split": split_name,
        "Samples": len(group),
        "RMSE_Before_Residual": before_rmse,
        "RMSE_After_Residual": after_rmse,
        "RMSE_Reduction_Percent":
            100 * (
                before_rmse - after_rmse
            ) / before_rmse,
        "MAE_Before_Residual": mae(
            group["Actual"], before
        ),
        "MAE_After_Residual": mae(
            group["Actual"], after
        ),
        "Mean_Correction":
            group["Residual_Correction"].mean(),
        "Mean_Absolute_Correction":
            group["Residual_Correction"].abs().mean(),
        "Correction_SD":
            group["Residual_Correction"].std(),
        "Improved_Forecasts":
            int((improvement > 1e-8).sum()),
        "Worsened_Forecasts":
            int((improvement < -1e-8).sum()),
        "Unchanged_Forecasts":
            int((improvement.abs() <= 1e-8).sum())
    })

residual_summary = pd.DataFrame(
    residual_rows
)

save_table(
    residual_summary,
    "17_residual_correction_summary.csv"
)

residual_summary.set_index("Split")[[
    "RMSE_Before_Residual",
    "RMSE_After_Residual"
]].plot(
    kind="bar",
    figsize=(9, 6),
    color=["#94A3B8", "#059669"]
)

plt.ylabel("RMSE")
plt.title("Forecast Error Before and After Residual Correction")
plt.xticks(rotation=0)

save_figure("10_residual_correction_effect.png")

for split_name in ["validation", "test"]:

    group = decomposition.loc[
        decomposition["Split"].eq(split_name)
    ]

    required_correction = (
        group["Actual"]
        - group["Before_Residual"]
    )

    plt.figure(figsize=(8, 7))

    plt.scatter(
        required_correction,
        group["Residual_Correction"],
        alpha=0.65,
        color="#2563EB"
    )

    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Actual correction required")
    plt.ylabel("Applied residual correction")

    plt.title(
        f"Residual Correction Analysis: "
        f"{split_name.title()}"
    )

    save_figure(
        f"11_residual_scatter_{split_name}.png"
    )

# ============================================================
# 20. LOCAL FORECAST EXPLANATIONS
# ============================================================
#
# Select illustrative cases using test outcomes.
# These are descriptive examples, not model selection.
# ============================================================

test_details = decomposition.loc[
    decomposition["Split"].eq("test")
].copy()

cases = []

def add_case(label, index):

    row = test_details.loc[index].copy()

    row["Case"] = label

    cases.append(row)


add_case(
    "Smallest absolute error",
    test_details["Absolute_Error"].idxmin()
)

add_case(
    "Largest absolute error",
    test_details["Absolute_Error"].idxmax()
)

add_case(
    "Highest actual pollution",
    test_details["Actual"].idxmax()
)

add_case(
    "Largest expert disagreement",
    test_details["Expert_Disagreement"].idxmax()
)

add_case(
    "Largest residual improvement",
    test_details["Residual_Error_Improvement"].idxmax()
)

add_case(
    "Largest residual deterioration",
    test_details["Residual_Error_Improvement"].idxmin()
)

imputed_cases = test_details.loc[
    test_details["Origin_Status"].eq("Imputed")
]

if len(imputed_cases):

    add_case(
        "Longest natural monitoring gap",
        imputed_cases["gap_age_current"].idxmax()
    )

local_cases = pd.DataFrame(cases)

save_table(
    local_cases,
    "18_local_forecast_explanations.csv"
)

for i, (_, row) in enumerate(
    local_cases.iterrows(), start=1
):

    labels = [
        "RF contribution",
        "Ridge contribution",
        "Residual correction",
        "Clipping adjustment"
    ]

    values = np.array([
        row["RF_Contribution"],
        row["Ridge_Contribution"],
        row["Residual_Correction"],
        row["Clipping_Adjustment"]
    ])

    bottoms = np.concatenate([
        [0],
        np.cumsum(values)[:-1]
    ])

    plt.figure(figsize=(10, 6))

    plt.bar(
        np.arange(4),
        values,
        bottom=bottoms,
        color=[
            "#2563EB",
            "#D97706",
            "#9333EA",
            "#94A3B8"
        ]
    )

    plt.bar(
        4,
        row["Predicted"],
        color="#059669"
    )

    plt.bar(
        5,
        row["Actual"],
        color="#475569"
    )

    plt.xticks(
        np.arange(6),
        labels + ["Final forecast", "Actual"],
        rotation=25,
        ha="right"
    )

    plt.ylabel("PM2.5 dataset value")

    plt.title(
        f"{row['Case']}\n"
        f"Target date: "
        f"{row['target_date'].date()}"
    )

    save_figure(
        f"12_local_explanation_{i:02d}.png"
    )

# ============================================================
# 21. OPTIONAL SHAP ANALYSIS
# ============================================================
#
# TreeSHAP is applied to Random Forest only.
# Do not label RF SHAP as full GARA-Net V2 SHAP.
# ============================================================

shap_status = "Disabled"

shap_error = ""

shap_count = 0

if RUN_SHAP:

    print("\n--- OPTIONAL SHAP ANALYSIS ---")

    try:

        import shap

        sample = validation[rf_features].sample(
            n=min(SHAP_SAMPLES, len(validation)),
            random_state=SEED
        )

        explainer = shap.TreeExplainer(
            rf_model
        )

        shap_values = np.asarray(
            explainer.shap_values(sample)
        )

        assert shap_values.shape == sample.shape

        expected_value = float(
            np.asarray(
                explainer.expected_value
            ).reshape(-1)[0]
        )

        reconstructed = (
            expected_value
            + shap_values.sum(axis=1)
        )

        np.testing.assert_allclose(
            reconstructed,
            rf_model.predict(sample),
            atol=1e-4,
            rtol=1e-5
        )

        shap_importance = pd.DataFrame({
            "Feature": rf_features,
            "Mean_Absolute_SHAP":
                np.abs(shap_values).mean(axis=0),
            "Mean_Signed_SHAP":
                shap_values.mean(axis=0)
        })

        shap_importance["Category"] = (
            shap_importance["Feature"].map(broad_map)
        )

        shap_importance = shap_importance.sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        )

        save_table(
            shap_importance,
            "19_RF_SHAP_importance.csv"
        )

        shap_detail = pd.DataFrame(
            shap_values,
            columns=rf_features
        )

        shap_detail.insert(
            0,
            "Origin_Date",
            validation.loc[
                sample.index, "date"
            ].to_numpy()
        )

        save_table(
            shap_detail,
            "20_RF_SHAP_values.csv"
        )

        shap.summary_plot(
            shap_values,
            sample,
            max_display=20,
            show=False
        )

        plt.title(
            "Random Forest: SHAP Beeswarm"
        )

        save_figure("13_RF_SHAP_beeswarm.png")

        shap.summary_plot(
            shap_values,
            sample,
            plot_type="bar",
            max_display=20,
            show=False
        )

        plt.title(
            "Random Forest: Mean Absolute SHAP"
        )

        save_figure("14_RF_SHAP_importance.png")

        shap_count = len(sample)

        shap_status = "Completed"

    except Exception as exc:

        plt.close("all")

        shap_status = "Skipped or failed"

        shap_error = str(exc)

        print("Optional SHAP analysis:", shap_error)

        print(
            "Core explainability results remain available."
        )

# ============================================================
# 22. INTEGRITY CHECKS
# ============================================================

checks = []

def check(name, condition):

    checks.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL"
    })


check(
    "Original model predictions reproduced",
    reproduction["Status"].eq("PASS").all()
)

check(
    "Correct RF importance normalization",
    np.isclose(
        rf_importance["Importance"].sum(), 1
    )
)

check(
    "All 107 features categorized",
    len(broad_map) == 107
)

check(
    "Correct Ridge coefficient count",
    len(coefficients) == len(ridge_features)
)

check(
    "Correct permutation experiment count",
    len(permutation_raw)
    == PERMUTATION_REPEATS
    * sum(
        len(v)
        for v in used_features.values()
    )
)

check(
    "Finite individual permutation results",
    np.isfinite(
        permutation_raw["RMSE_Increase"]
    ).all()
)

check(
    "Finite grouped permutation results",
    np.isfinite(
        group_raw["RMSE_Increase"]
    ).all()
)

check(
    "All 534 evaluation forecasts decomposed",
    len(decomposition) == 534
)

check(
    "Gate weights sum to one",
    np.allclose(
        decomposition["Gate_RF_Weight"]
        + decomposition["Gate_Ridge_Weight"],
        1
    )
)

check(
    "Effective weights sum to one",
    np.allclose(
        decomposition["Effective_RF_Weight"]
        + decomposition["Effective_Ridge_Weight"],
        1
    )
)

check(
    "Effective RF weight respects RF anchor",
    (
        decomposition["Effective_RF_Weight"]
        >= 1 - ALPHA - 1e-10
    ).all()
)

check(
    "All effective weights are nonnegative",
    (
        decomposition[[
            "Effective_RF_Weight",
            "Effective_Ridge_Weight"
        ]] >= -1e-10
    ).all().all()
)

check(
    "Exact forecast decomposition",
    np.allclose(
        decomposition["RF_Contribution"]
        + decomposition["Ridge_Contribution"]
        + decomposition["Residual_Correction"]
        + decomposition["Clipping_Adjustment"],
        decomposition["Predicted"],
        atol=1e-8
    )
)

check(
    "Nonnegative final predictions",
    decomposition["Predicted"].ge(0).all()
)

check(
    "All residual outcomes accounted for",
    (
        residual_summary["Improved_Forecasts"]
        + residual_summary["Worsened_Forecasts"]
        + residual_summary["Unchanged_Forecasts"]
        == residual_summary["Samples"]
    ).all()
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "21_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(integrity.to_string(index=False))

assert integrity["Status"].eq("PASS").all()

# ============================================================
# 23. PRINT FINAL EXPLAINABILITY RESULTS
# ============================================================

print("\n--- TOP 15 RF FEATURES ---")

print(
    rf_importance[[
        "Rank",
        "Feature",
        "Importance_Percent"
    ]].head(15).round(4).to_string(index=False)
)

print("\n--- RF FEATURE GROUP IMPORTANCE ---")

print(
    rf_group.round(4).to_string(index=False)
)

print("\n--- TOP 15 RIDGE COEFFICIENTS ---")

print(
    ridge_importance[[
        "Rank",
        "Feature",
        "Coefficient"
    ]].head(15).round(4).to_string(index=False)
)

print("\n--- TOP 15 GARA-NET V2 PERMUTATION FEATURES ---")

gara_importance = permutation_summary.loc[
    permutation_summary["Model"].eq("GARA-Net V2")
]

print(
    gara_importance[[
        "Rank",
        "Feature_or_Group",
        "Mean_RMSE_Increase",
        "SD_RMSE_Increase",
        "Mean_Increase_Percent"
    ]].head(15).round(4).to_string(index=False)
)

print("\n--- GROUPED PERMUTATION IMPORTANCE ---")

print(
    group_summary.round(4).to_string(index=False)
)

print("\n--- EXPERT WEIGHT SUMMARY ---")

print(
    weight_summary.round(4).to_string(index=False)
)

print("\n--- WEIGHTS BY ORIGIN STATUS ---")

print(
    reliability_summary.round(4).to_string(index=False)
)

print("\n--- SEASONAL EXPERT WEIGHTS ---")

print(
    seasonal_summary.round(4).to_string(index=False)
)

print("\n--- WEIGHTS BY RELIABILITY GROUP ---")

print(
    reliability_groups.round(4).to_string(index=False)
)

print("\n--- WEIGHT-CONTEXT CORRELATIONS ---")

print(
    correlations.round(4).to_string(index=False)
)

print("\n--- RESIDUAL CORRECTION SUMMARY ---")

print(
    residual_summary.round(4).to_string(index=False)
)

print("\n--- LOCAL FORECAST EXPLANATIONS ---")

print(
    local_cases[[
        "Case",
        "target_date",
        "Actual",
        "RF_Prediction",
        "Ridge_Prediction",
        "Effective_RF_Weight",
        "Effective_Ridge_Weight",
        "Residual_Correction",
        "Predicted",
        "Absolute_Error"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 24. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{
    "Forecast_Horizon_Days": 1,
    "Total_Engineered_Features": len(features),
    "RF_Features": len(rf_features),
    "Ridge_Features": len(ridge_features),
    "GARA_Used_Features": len(gara_features),
    "Permutation_Repeats": PERMUTATION_REPEATS,
    "Permutation_Block_Rows": BLOCK_SIZE,
    "Individual_Permutation_Experiments":
        len(permutation_raw),
    "Grouped_Permutation_Experiments":
        len(group_raw),
    "RF_Most_Important_Feature":
        rf_importance.iloc[0]["Feature"],
    "Ridge_Largest_Coefficient_Feature":
        ridge_importance.iloc[0]["Feature"],
    "GARA_Most_Important_Feature":
        gara_importance.iloc[0]["Feature_or_Group"],
    "Decomposed_Forecasts": len(decomposition),
    "Local_Explanation_Cases": len(local_cases),
    "SHAP_Status": shap_status,
    "SHAP_Samples": shap_count,
    "SHAP_Error": shap_error,
    "Integrity_Checks_Passed":
        int(integrity["Status"].eq("PASS").sum()),
    "Models_Retrained": False,
    "Architecture_Changed": False,
    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "22_final_explainability_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 11C COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print("\nTables:", TABLES)

print("Figures:", FIGURES)

print("\nSCIENTIFIC NOTES:")

print(
    "1. All original trained models remain unchanged."
)

print(
    "2. Individual permutation importance "
    "uses validation data."
)

print(
    "3. Grouped importance uses validation "
    "and test data retrospectively."
)

print(
    "4. Permutation blocks contain seven evaluated "
    "rows, not necessarily seven calendar days."
)

print(
    "5. Correlated features can distort individual "
    "permutation importance."
)

print(
    "6. Grouped permutation disrupts relationships "
    "between feature categories."
)

print(
    "7. Importance measures predictive dependence, "
    "not physical causality."
)

print(
    "8. Raw gate weights differ from effective "
    "expert weights because of RF anchoring."
)

print(
    "9. Residual analysis measures the correction "
    "applied by the finalized model."
)

print(
    "10. Optional TreeSHAP explains Random Forest "
    "only, not the complete GARA-Net V2 architecture."
)

print(
    "11. Local cases are illustrative and "
    "selected retrospectively."
)

print(
    "12. No model selection or hyperparameter "
    "optimization was performed."
)
