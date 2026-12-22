
# =====================================================================
# KARACHI AIR QUALITY FORECASTING
# STAGE 07 - RANDOM FOREST REGRESSION
# FORECAST HORIZON: 1 DAY
# =====================================================================

from pathlib import Path
from time import perf_counter
from itertools import product

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance


# =====================================================================
# 1. CONFIGURATION AND DIRECTORY SETUP
# =====================================================================

ROOT = (
    Path(r"C:\Users\TEXON WARE\OneDrive\Desktop")
    / "Karachi_CEP_Results"
)

P = ROOT / "processed_data"
T = ROOT / "tables" / "Random_Forest"
F = ROOT / "figures" / "Random_Forest"
D = ROOT / "predictions"
M = ROOT / "models"

for folder in (T, F, D, M):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
N_JOBS = -1

SPLITS = ["train", "validation", "test"]
NAME = "Random Forest"

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 07 - RANDOM FOREST REGRESSION")
print("FORECAST HORIZON: 1 DAY")
print("=" * 70)


# =====================================================================
# 2. LOAD DATASETS
# =====================================================================

def load(path):

    return (
        pd.read_csv(
            path,
            parse_dates=["date", "target_date"]
        )
        .sort_values("date")
        .reset_index(drop=True)
    )


df = load(P / "Karachi_Forecasting_H1.csv")

features = pd.read_csv(
    P / "Feature_Columns.csv"
)["Feature"].tolist()

dictionary = pd.read_csv(
    ROOT / "tables" / "Feature_Engineering"
    / "01_feature_dictionary.csv"
)

base = load(
    D / "Persistence_H1_All_Predictions.csv"
)

ridge = load(
    D / "Ridge_H1_All_Predictions.csv"
)

print("\nForecasting dataset shape:", df.shape)
print("Available input features:", len(features))


# =====================================================================
# 3. DATA INTEGRITY AND ALIGNMENT
# =====================================================================

assert len(features) == len(set(features)) == 107

assert not df.date.duplicated().any()

assert not df.target_date.duplicated().any()

assert (
    df.target_date - df.date
    == pd.Timedelta(days=1)
).all()

assert np.isfinite(
    df[features + ["target"]].to_numpy(float)
).all()

assert not any(
    c.startswith("target")
    or c in [
        "date",
        "split",
        "pm25_observed",
        "feature_ready"
    ]
    for c in features
)

for other in (base, ridge):

    for column in ["date", "target_date", "split"]:

        assert df[column].equals(
            other[column]
        ), column

    np.testing.assert_allclose(
        df.target,
        other.Actual
    )

parts = {
    split: df[df.split == split].copy()
    for split in SPLITS
}

train, val, test = [
    parts[split]
    for split in SPLITS
]

assert [
    len(train),
    len(val),
    len(test)
] == [1271, 304, 230]

assert (
    train.target_date.max()
    < val.date.min()
)

assert (
    val.target_date.max()
    < test.date.min()
)

print("Dataset and baseline alignment: PASSED")

print("\n--- DATASET DISTRIBUTION ---")
print("Training samples:", len(train))
print("Validation samples:", len(val))
print("Testing samples:", len(test))


# =====================================================================
# 4. FEATURE CONFIGURATIONS
# =====================================================================

cat = dict(
    zip(
        dictionary.Feature,
        dictionary.Category
    )
)

assert set(features) <= set(cat)


def select(categories):

    return [
        feature
        for feature in features
        if cat[feature] in categories
    ]


a = ["PM2.5 History"]

b = a + [
    "Rolling Statistics",
    "Pollution Dynamics"
]

c = b + ["Cyclical Time"]

d = c + ["Current Weather"]

sets = {

    "F1": select(a),

    "F2": select(b),

    "F3": select(c),

    "F4": select(d),

    "F5": [
        feature
        for feature in features
        if cat[feature] not in [
            "Missing-Data Indicators",
            "Data Reliability"
        ]
    ],

    "F6": features

}

assert [
    len(value)
    for value in sets.values()
] == [7, 28, 34, 43, 93, 107]

descriptions = {

    "F1": "PM2.5 history",

    "F2": "History + rolling + dynamics",

    "F3": "F2 + cyclical time",

    "F4": "F3 + current weather",

    "F5": "All except missing-data features",

    "F6": "All features"

}

print("\n--- FEATURE CONFIGURATIONS ---")

for key, value in sets.items():

    print(
        f"{key}: {len(value)} features"
        f" - {descriptions[key]}"
    )

pd.DataFrame([

    {
        "Feature_Set": key,
        "Feature_Count": len(value),
        "Description": descriptions[key],
        "Features": ", ".join(value)
    }

    for key, value in sets.items()

]).to_csv(
    T / "01_feature_sets.csv",
    index=False
)


# =====================================================================
# 5. IDENTICAL CHRONOLOGICAL CV FOLDS
# =====================================================================

cv = pd.read_csv(

    ROOT / "tables" / "Persistence"
    / "07_expanding_window_cv.csv",

    parse_dates=[
        "Validation_Start",
        "Validation_End",
        "Train_Target_End"
    ]

)

folds = []

print("\n--- CHRONOLOGICAL CV FOLDS ---")

for _, row in cv.iterrows():

    tr = train[
        train.target_date
        < row.Validation_Start
    ]

    va = train[

        (train.date >= row.Validation_Start)

        &

        (train.target_date <= row.Validation_End)

    ]

    assert len(tr) == row.Train_Samples

    assert len(va) == row.Samples

    assert (
        tr.target_date.max()
        < va.date.min()
    )

    folds.append(

        (
            int(row.Fold),
            tr,
            va,
            float(row.RMSE)
        )

    )

    print(
        f"Fold {int(row.Fold)}:"
        f" Train={len(tr)},"
        f" Validation={len(va)}"
    )

assert len(folds) == 5


# =====================================================================
# 6. PERFORMANCE METRICS
# =====================================================================

def metrics(y, p):

    y = np.asarray(y, dtype=float)

    p = np.asarray(p, dtype=float)

    n = len(y)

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
            "Pearson_r": np.nan

        }

    e = p - y

    mse = np.mean(e ** 2)

    denominator = np.abs(y) + np.abs(p)

    nonzero = y != 0

    ss_total = np.sum(
        (y - y.mean()) ** 2
    )

    return {

        "Samples": n,

        "MAE": np.mean(np.abs(e)),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R2": (
            1 - np.sum(e ** 2) / ss_total
            if ss_total > 0
            else np.nan
        ),

        "MAPE": (
            100 * np.mean(
                np.abs(
                    e[nonzero] / y[nonzero]
                )
            )
            if nonzero.any()
            else np.nan
        ),

        "sMAPE": 100 * np.mean(

            np.divide(
                2 * np.abs(e),
                denominator,
                out=np.zeros_like(e),
                where=denominator != 0
            )

        ),

        "MBE": e.mean(),

        "Pearson_r": (

            np.corrcoef(y, p)[0, 1]

            if (
                n > 1
                and np.std(y) > 0
                and np.std(p) > 0
            )

            else np.nan

        )

    }


def skill(rmse, baseline_rmse):

    return (

        1 - rmse / baseline_rmse

        if baseline_rmse > 0

        else np.nan

    )


# =====================================================================
# 7. RANDOM FOREST MODEL
# =====================================================================

def build(parameters):

    return RandomForestRegressor(

        **parameters,

        random_state=SEED,

        n_jobs=N_JOBS,

        bootstrap=True

    )


def params(n, depth, leaf, max_features):

    return {

        "n_estimators": n,

        "max_depth": depth,

        "min_samples_leaf": leaf,

        "max_features": max_features

    }


# =====================================================================
# 8. INITIAL HYPERPARAMETER SCREENING
# =====================================================================

screen = [

    params(*configuration)

    for configuration in [

        (100, 5, 3, 0.5),

        (100, 10, 1, 1.0),

        (100, 10, 5, 0.5),

        (100, 20, 3, "sqrt"),

        (100, None, 1, 0.5),

        (200, 5, 5, 1.0),

        (200, 10, 3, "sqrt"),

        (200, None, 10, 0.5)

    ]

]

cache = {}

fold_records = []

records = []


# =====================================================================
# 9. CROSS-VALIDATION EVALUATION FUNCTION
# =====================================================================

def evaluate(feature_set, parameters, phase):

    key = (

        feature_set,

        json.dumps(
            parameters,
            sort_keys=True
        )

    )

    if key in cache:

        return cache[key]

    cols = sets[feature_set]

    config_id = len(records) + 1

    rows = []

    for fold, tr, va, baseline_rmse in folds:

        model = build(parameters)

        start = perf_counter()

        model.fit(
            tr[cols],
            tr.target
        )

        elapsed = perf_counter() - start

        prediction = model.predict(
            va[cols]
        )

        met = metrics(
            va.target,
            prediction
        )

        rows.append({

            "Config_ID": config_id,

            "Phase": phase,

            "Feature_Set": feature_set,

            "Fold": fold,

            "Train_Samples": len(tr),

            **met,

            "Baseline_RMSE": baseline_rmse,

            "Forecast_Skill": skill(
                met["RMSE"],
                baseline_rmse
            ),

            "Training_Time_Seconds": elapsed

        })

    fold_records.extend(rows)

    result = pd.DataFrame(rows)

    record = {

        "Config_ID": config_id,

        "Phase": phase,

        "Feature_Set": feature_set,

        "Feature_Count": len(cols),

        "Parameters": key[1],

        "Mean_CV_RMSE": result.RMSE.mean(),

        "Std_CV_RMSE": result.RMSE.std(),

        "Mean_CV_MAE": result.MAE.mean(),

        "Mean_CV_R2": result.R2.mean(),

        "Mean_CV_Skill": (
            result.Forecast_Skill.mean()
        )

    }

    records.append(record)

    cache[key] = record

    print(

        f"{phase} | {feature_set} | "

        f"Configuration {config_id} | "

        f"CV RMSE="
        f"{record['Mean_CV_RMSE']:.4f}",

        flush=True

    )

    return record


# =====================================================================
# 10. PHASE 1 - FEATURE CONFIGURATION SCREENING
# =====================================================================

print("\n--- RANDOM FOREST OPTIMIZATION ---")

print("\nPhase 1: Feature configuration screening")

print("Initial configurations: 48")

print("Initial CV fits: 240")

search_start = perf_counter()

for feature_set in sets:

    print(
        "\nTesting feature set:",
        feature_set
    )

    for parameters in screen:

        evaluate(
            feature_set,
            parameters,
            "Screening"
        )


# =====================================================================
# 11. PHASE 2 - DETAILED HYPERPARAMETER SEARCH
# =====================================================================

ranking = (

    pd.DataFrame(records)

    .sort_values("Mean_CV_RMSE")

    .drop_duplicates("Feature_Set")

)

chosen = list(

    dict.fromkeys(

        ranking.Feature_Set.head(2).tolist()

        + ["F5", "F6"]

    )

)

print("\n--- DETAILED OPTIMIZATION ---")

print(
    "Selected feature sets:",
    chosen
)

space = [

    params(*configuration)

    for configuration in product(

        [100, 200, 400],

        [5, 10, 20, None],

        [1, 3, 5, 10],

        [0.5, 1.0, "sqrt"]

    )

]

rng = np.random.default_rng(SEED)

detailed = [

    space[i]

    for i in rng.choice(

        len(space),

        size=16,

        replace=False

    )

]

for feature_set in chosen:

    for parameters in detailed:

        evaluate(

            feature_set,

            parameters,

            "Detailed"

        )

search_time = (
    perf_counter() - search_start
)


# =====================================================================
# 12. HYPERPARAMETER SEARCH RESULTS
# =====================================================================

search = (

    pd.DataFrame(records)

    .sort_values([

        "Mean_CV_RMSE",

        "Feature_Count",

        "Config_ID"

    ])

    .reset_index(drop=True)

)

allcv = pd.DataFrame(fold_records)

search.to_csv(
    T / "02_search.csv",
    index=False
)

allcv.to_csv(
    T / "03_all_cv_folds.csv",
    index=False
)

best = search.iloc[0]

fs = best.Feature_Set

cols = sets[fs]

p = json.loads(best.Parameters)

byset = (

    search

    .drop_duplicates("Feature_Set")

    .sort_values("Feature_Set")

)

byset.to_csv(
    T / "04_feature_comparison.csv",
    index=False
)

selected = (

    allcv[
        allcv.Config_ID == best.Config_ID
    ]

    .sort_values("Fold")

)

selected.to_csv(
    T / "05_selected_cv.csv",
    index=False
)

cv_summary = selected[

    [
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
        "MBE",
        "Forecast_Skill"
    ]

].agg(["mean", "std"]).T

cv_summary.to_csv(
    T / "06_cv_summary.csv"
)

print("\n--- TOP 10 CONFIGURATIONS ---")

print(
    search.head(10)
    .round(4)
    .to_string(index=False)
)

print("\n--- FEATURE SET COMPARISON ---")

print(
    byset.round(4)
    .to_string(index=False)
)

print("\n--- SELECTED CONFIGURATION ---")

print("Feature set:", fs)

print("Number of features:", len(cols))

for key, value in p.items():

    print(f"{key}: {value}")

print(
    "Mean CV RMSE:",
    round(best.Mean_CV_RMSE, 4)
)

print(
    "CV RMSE standard deviation:",
    round(best.Std_CV_RMSE, 4)
)

print(
    "Hyperparameter search time:",
    round(search_time, 4),
    "seconds"
)

print("Total configurations:", len(search))

print("Total CV fits:", len(allcv))


# =====================================================================
# 13. MISSING-DATA FEATURE ABLATION
# =====================================================================

paired = search[

    search.Feature_Set == "F5"

][

    ["Parameters", "Mean_CV_RMSE"]

].merge(

    search[

        search.Feature_Set == "F6"

    ][

        ["Parameters", "Mean_CV_RMSE"]

    ],

    on="Parameters",

    suffixes=("_F5", "_F6")

)

paired["RMSE_Reduction_Percentage"] = (

    100 * (

        1 -

        paired.Mean_CV_RMSE_F6

        / paired.Mean_CV_RMSE_F5

    )

)

paired.to_csv(

    T / "07_missing_feature_ablation.csv",

    index=False

)

best_f5 = byset.set_index(
    "Feature_Set"
).loc["F5", "Mean_CV_RMSE"]

best_f6 = byset.set_index(
    "Feature_Set"
).loc["F6", "Mean_CV_RMSE"]

print("\n--- MISSING-FEATURE ABLATION ---")

print(
    "Best CV RMSE without missing features:",
    round(best_f5, 4)
)

print(
    "Best CV RMSE with missing features:",
    round(best_f6, 4)
)

print(

    "Optimized RMSE reduction:",

    round(
        100 * (1 - best_f6 / best_f5),
        4
    ),

    "%"

)

print(
    "Paired configurations:",
    len(paired)
)

print("\n--- SELECTED MODEL CV PERFORMANCE ---")

print(
    selected.round(4)
    .to_string(index=False)
)

print("\nCross-validation summary:")

print(cv_summary.round(4))


# =====================================================================
# 14. FINAL RANDOM FOREST TRAINING
# =====================================================================

print("\n--- FINAL MODEL TRAINING ---")

model = build(p)

start = perf_counter()

model.fit(

    train[cols],

    train.target

)

fit_time = perf_counter() - start

print("Training samples:", len(train))

print("Selected features:", len(cols))

print("Number of trees:", p["n_estimators"])

print(
    "Final training time:",
    round(fit_time, 6),
    "seconds"
)


# =====================================================================
# 15. GENERATE PREDICTIONS
# =====================================================================

res = df[

    [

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

].rename(

    columns={"target": "Actual"}

).copy()

res["Predicted"] = model.predict(
    df[cols]
)

res["Persistence_Predicted"] = (
    base.Predicted.to_numpy()
)

res["Ridge_Predicted"] = (
    ridge.Predicted.to_numpy()
)

res["Model"] = NAME

res["Horizon_Days"] = 1

res["Residual"] = (

    res.Predicted - res.Actual

)

res["Absolute_Error"] = abs(
    res.Residual
)

res["Squared_Error"] = (
    res.Residual ** 2
)

res["Origin_Status"] = np.where(

    res.pm25_missing_current == 0,

    "Observed",

    "Imputed"

)

# Reuse earlier reliability classifications when available.

if "Reliability_Group" in base.columns:

    res["Reliability_Group"] = (
        base.Reliability_Group.to_numpy()
    )

else:

    res["Reliability_Group"] = pd.cut(

        res.observed_fraction_7,

        [-0.001, 0.5, 0.999999, 1.000001],

        labels=[

            "Low",

            "Moderate",

            "Fully Observed"

        ],

        include_lowest=True

    )

res["Season"] = res.target_date.dt.month.map({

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

})

res["Month"] = res.target_date.dt.month

models = {

    "Persistence": "Persistence_Predicted",

    "Ridge Regression": "Ridge_Predicted",

    NAME: "Predicted"

}


# =====================================================================
# 16. MODEL COMPARISON FUNCTIONS
# =====================================================================

def compare(group):

    baseline_rmse = metrics(

        group.Actual,

        group.Persistence_Predicted

    )["RMSE"]

    ridge_rmse = metrics(

        group.Actual,

        group.Ridge_Predicted

    )["RMSE"]

    results = []

    for name, column in models.items():

        met = metrics(

            group.Actual,

            group[column]

        )

        results.append({

            "Model": name,

            **met,

            "Forecast_Skill": skill(

                met["RMSE"],

                baseline_rmse

            ),

            "Skill_vs_Ridge": skill(

                met["RMSE"],

                ridge_rmse

            )

        })

    return results


def grouped(keys, filename):

    rows = []

    for key, group in res.groupby(

        keys,

        observed=True,

        sort=False

    ):

        if not isinstance(key, tuple):

            key = (key,)

        rows.extend([

            dict(zip(keys, key)) | result

            for result in compare(group)

        ])

    output = pd.DataFrame(rows)

    output.to_csv(

        T / filename,

        index=False

    )

    return output


# =====================================================================
# 17. OVERALL MODEL PERFORMANCE
# =====================================================================

perf = grouped(

    ["split"],

    "08_performance.csv"

)

print("\n--- RANDOM FOREST PERFORMANCE ---")

print(

    perf[perf.Model == NAME]

    .round(4)

    .to_string(index=False)

)

print("\n--- MODEL COMPARISON ---")

print(

    perf[

        [

            "split",

            "Model",

            "Samples",

            "MAE",

            "RMSE",

            "R2",

            "Forecast_Skill",

            "Skill_vs_Ridge"

        ]

    ]

    .round(4)

    .to_string(index=False)

)


# =====================================================================
# 18. MISSING-DATA ROBUSTNESS
# =====================================================================

robust = grouped(

    ["split", "Origin_Status"],

    "09_missing_robustness.csv"

)

print("\n--- MISSING-DATA ROBUSTNESS ---")

print(

    robust.round(4)

    .to_string(index=False)

)


# =====================================================================
# 19. HISTORICAL DATA RELIABILITY
# =====================================================================

reliable = grouped(

    ["split", "Reliability_Group"],

    "10_reliability.csv"

)

print("\n--- HISTORICAL RELIABILITY ---")

print(

    reliable.round(4)

    .to_string(index=False)

)


# =====================================================================
# 20. SEASONAL AND MONTHLY PERFORMANCE
# =====================================================================

season = grouped(

    ["split", "Season"],

    "11_seasonal.csv"

)

monthly = grouped(

    ["split", "Month"],

    "12_monthly.csv"

)

print("\n--- SEASONAL PERFORMANCE ---")

print(

    season.round(4)

    .to_string(index=False)

)


# =====================================================================
# 21. FEATURE IMPORTANCE AND EXPLAINABILITY
# =====================================================================

print("\n--- FEATURE IMPORTANCE ANALYSIS ---")

imp = pd.DataFrame({

    "Feature": cols,

    "Category": [
        cat[feature]
        for feature in cols
    ],

    "Impurity_Importance": (
        model.feature_importances_
    )

})

print(
    "Calculating validation permutation importance..."
)

perm = permutation_importance(

    model,

    val[cols],

    val.target,

    scoring="neg_root_mean_squared_error",

    n_repeats=5,

    random_state=SEED,

    n_jobs=1

)

imp["Permutation_RMSE_Increase"] = (
    perm.importances_mean
)

imp["Permutation_Std"] = (
    perm.importances_std
)

imp = imp.sort_values(

    "Permutation_RMSE_Increase",

    ascending=False

)

imp.to_csv(

    T / "13_feature_importance.csv",

    index=False

)

catimp = imp.groupby(

    "Category",

    as_index=False

).Impurity_Importance.sum()

catimp.to_csv(

    T / "14_category_importance.csv",

    index=False

)

print("\n--- TOP 15 PERMUTATION FEATURES ---")

print(

    imp.head(15)

    .round(4)

    .to_string(index=False)

)

print("\n--- TOP 15 IMPURITY FEATURES ---")

print(

    imp.nlargest(

        15,

        "Impurity_Importance"

    )

    .round(4)

    .to_string(index=False)

)


# =====================================================================
# 22. SAVE TRAINED MODEL
# =====================================================================

path = M / "Random_Forest_H1_Model.joblib"

joblib.dump(

    {

        "model": model,

        "feature_columns": cols,

        "feature_set": fs,

        "parameters": p,

        "horizon_days": 1,

        "model_name": NAME,

        "training_target_end": (
            train.target_date.max()
        )

    },

    path

)


# =====================================================================
# 23. TREE COMPLEXITY ANALYSIS
# =====================================================================

trees = pd.DataFrame({

    "Tree": range(

        1,

        len(model.estimators_) + 1

    ),

    "Nodes": [

        tree.tree_.node_count

        for tree in model.estimators_

    ],

    "Depth": [

        tree.tree_.max_depth

        for tree in model.estimators_

    ],

    "Leaves": [

        tree.tree_.n_leaves

        for tree in model.estimators_

    ]

})

trees.to_csv(

    T / "15_tree_complexity.csv",

    index=False

)


# =====================================================================
# 24. COMPUTATIONAL COST
# =====================================================================

model.predict(test[cols])

times = []

for _ in range(30):

    start = perf_counter()

    model.predict(test[cols])

    times.append(

        perf_counter() - start

    )

cost = {

    "Training_Time_Seconds": fit_time,

    "Search_Time_Seconds": search_time,

    "Median_Test_Batch_ms": (
        np.median(times) * 1000
    ),

    "Amortized_Per_Sample_ms": (

        np.median(times)

        * 1000

        / len(test)

    ),

    "Model_Size_KB": (
        path.stat().st_size / 1024
    ),

    "Trees": len(trees),

    "Total_Nodes": int(trees.Nodes.sum()),

    "Total_Leaves": int(trees.Leaves.sum()),

    "Mean_Depth": trees.Depth.mean(),

    "CV_Fits": len(allcv)

}

pd.DataFrame([cost]).to_csv(

    T / "16_computational_cost.csv",

    index=False

)

print("\n--- COMPUTATIONAL COST ---")

print(

    pd.Series(cost)

    .to_string()

)


# =====================================================================
# 25. SAVE PREDICTION FILES
# =====================================================================

res.to_csv(

    D / "Random_Forest_H1_All_Predictions.csv",

    index=False

)

for split in SPLITS:

    res[

        res.split == split

    ].to_csv(

        D / f"Random_Forest_H1_{split}_Predictions.csv",

        index=False

    )


# =====================================================================
# 26. RESIDUAL ANALYSIS
# =====================================================================

rt = res[

    res.split == "test"

].copy()

ac = []

residuals = []

for name, column in models.items():

    error = rt[column] - rt.Actual

    series = pd.Series(

        error.to_numpy(),

        index=rt.target_date

    ).asfreq("D")

    residuals.append({

        "Model": name,

        "Mean": error.mean(),

        "Std": error.std(),

        "Median": error.median(),

        "Skewness": error.skew(),

        "Excess_Kurtosis": error.kurt()

    })

    for lag in range(1, 31):

        shifted = series.shift(lag)

        valid = (

            series.notna()

            & shifted.notna()

        )

        ac.append({

            "Model": name,

            "Lag": lag,

            "ACF": (

                series[valid].corr(

                    shifted[valid]

                )

                if valid.sum() > 2

                else np.nan

            ),

            "Pairs": valid.sum()

        })

acf = pd.DataFrame(ac)

acf.to_csv(

    T / "17_residual_acf.csv",

    index=False

)

pd.DataFrame(residuals).to_csv(

    T / "18_residual_statistics.csv",

    index=False

)

rt.nlargest(

    20,

    "Absolute_Error"

).to_csv(

    T / "19_largest_errors.csv",

    index=False

)


# =====================================================================
# 27. VISUALIZATION CONFIGURATION
# =====================================================================

print("\n--- GENERATING FIGURES ---")

sns.set_theme(

    style="whitegrid",

    context="notebook"

)

generated = []


def save(name):

    plt.tight_layout()

    plt.savefig(

        F / name,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    generated.append(name)

    print("Generated:", name)


# =====================================================================
# FIGURE 1 - FEATURE CONFIGURATION COMPARISON
# =====================================================================

plt.figure(figsize=(10, 6))

sns.barplot(

    data=byset,

    x="Feature_Set",

    y="Mean_CV_RMSE",

    color="steelblue"

)

plt.ylabel("Mean CV RMSE")

plt.xlabel("Feature configuration")

plt.title(
    "Best Random Forest Feature Configurations"
)

save("01_feature_sets.png")


# =====================================================================
# FIGURE 2 - HYPERPARAMETER SEARCH
# =====================================================================

plt.figure(figsize=(12, 6))

sns.scatterplot(

    data=search,

    x="Config_ID",

    y="Mean_CV_RMSE",

    hue="Feature_Set",

    style="Phase"

)

plt.title(
    "Random Forest Hyperparameter Search"
)

save("02_search.png")


# =====================================================================
# FIGURE 3 - MISSING-FEATURE ABLATION
# =====================================================================

plt.figure(figsize=(8, 6))

plt.scatter(

    paired.Mean_CV_RMSE_F5,

    paired.Mean_CV_RMSE_F6

)

lo = min(

    paired.Mean_CV_RMSE_F5.min(),

    paired.Mean_CV_RMSE_F6.min()

)

hi = max(

    paired.Mean_CV_RMSE_F5.max(),

    paired.Mean_CV_RMSE_F6.max()

)

plt.plot(

    [lo, hi],

    [lo, hi],

    "k--"

)

plt.xlabel("F5 RMSE - Without Missing Features")

plt.ylabel("F6 RMSE - With Missing Features")

plt.title(
    "Paired Missing-Feature Ablation"
)

save("03_ablation.png")


# =====================================================================
# FIGURE 4 - CROSS-VALIDATION COMPARISON
# =====================================================================

ridgecv = pd.read_csv(

    ROOT / "tables" / "Ridge"

    / "07_selected_model_cv.csv"

)

assert (

    selected.Fold.tolist()

    == ridgecv.Fold.tolist()

)

plt.figure(figsize=(10, 6))

plt.plot(

    selected.Fold,

    selected.RMSE,

    "o-",

    label=NAME

)

plt.plot(

    selected.Fold,

    selected.Baseline_RMSE,

    "s-",

    label="Persistence"

)

plt.plot(

    ridgecv.Fold,

    ridgecv.RMSE,

    "^-",

    label="Ridge Regression"

)

plt.legend()

plt.xlabel("Chronological CV Fold")

plt.ylabel("RMSE")

plt.title(
    "Five-Fold Cross-Validation Comparison"
)

save("04_cv_comparison.png")


# =====================================================================
# FIGURES 5-7 - ACTUAL VS PREDICTED TIME SERIES
# =====================================================================

for i, split in enumerate(SPLITS, 5):

    q = (

        res[res.split == split]

        .set_index("target_date")

        .asfreq("D")

    )

    plt.figure(figsize=(16, 6))

    plt.plot(

        q.index,

        q.Actual,

        color="black",

        label="Actual"

    )

    for name, column in models.items():

        plt.plot(

            q.index,

            q[column],

            label=name,

            alpha=0.75

        )

    plt.ylabel("PM2.5 (source units)")

    plt.xlabel("Date")

    plt.title(

        split.capitalize()

        + " Next-Day PM2.5 Forecasts"

    )

    plt.legend()

    save(

        f"{i:02d}_{split}_forecasts.png"

    )


# =====================================================================
# FIGURE 8 - TEST SCATTERPLOT
# =====================================================================

plt.figure(figsize=(8, 8))

plt.scatter(

    rt.Actual,

    rt.Predicted,

    alpha=0.6

)

lo = min(

    rt.Actual.min(),

    rt.Predicted.min()

)

hi = max(

    rt.Actual.max(),

    rt.Predicted.max()

)

plt.plot(

    [lo, hi],

    [lo, hi],

    "k--"

)

plt.xlabel("Actual PM2.5")

plt.ylabel("Predicted PM2.5")

plt.title(
    "Random Forest Test Predictions"
)

save("08_test_scatter.png")


# =====================================================================
# FIGURES 9-12 - MODEL PERFORMANCE COMPARISONS
# =====================================================================

for i, metric in enumerate(

    [

        "RMSE",

        "MAE",

        "R2",

        "Forecast_Skill"

    ],

    9

):

    plt.figure(figsize=(10, 6))

    sns.barplot(

        data=perf,

        x="split",

        y=metric,

        hue="Model",

        order=SPLITS

    )

    plt.title(

        metric + " Model Comparison"

    )

    save(

        f"{i:02d}_{metric}.png"

    )


# =====================================================================
# FIGURES 13-16 - ROBUSTNESS AND SEASONAL ANALYSIS
# =====================================================================

for i, table, key in [

    (13, season, "Season"),

    (14, robust, "Origin_Status"),

    (15, reliable, "Reliability_Group"),

    (16, monthly, "Month")

]:

    plt.figure(figsize=(12, 6))

    sns.barplot(

        data=table[table.split == "test"],

        x=key,

        y="RMSE",

        hue="Model"

    )

    plt.title(

        "Test RMSE by " + key

    )

    save(

        f"{i:02d}_{key}.png"

    )


# =====================================================================
# FIGURES 17-18 - FEATURE IMPORTANCE
# =====================================================================

for i, column in [

    (17, "Impurity_Importance"),

    (18, "Permutation_RMSE_Increase")

]:

    q = (

        imp.nlargest(20, column)

        .sort_values(column)

    )

    plt.figure(figsize=(11, 8))

    plt.barh(

        q.Feature,

        q[column]

    )

    plt.xlabel(column)

    plt.title(

        "Random Forest Feature Importance"

    )

    save(

        f"{i:02d}_{column}.png"

    )


# =====================================================================
# FIGURE 19 - FEATURE CATEGORY IMPORTANCE
# =====================================================================

plt.figure(figsize=(10, 6))

q = catimp.sort_values(

    "Impurity_Importance"

)

plt.barh(

    q.Category,

    q.Impurity_Importance

)

plt.xlabel("Total Impurity Importance")

plt.title("Feature Category Importance")

save("19_category_importance.png")


# =====================================================================
# FIGURE 20 - RESIDUAL DISTRIBUTION
# =====================================================================

plt.figure(figsize=(10, 6))

for name, column in models.items():

    sns.histplot(

        rt[column] - rt.Actual,

        bins=25,

        stat="density",

        alpha=0.3,

        label=name

    )

plt.legend()

plt.xlabel("Residual")

plt.title("Test Residual Distribution")

save("20_residual_distribution.png")


# =====================================================================
# FIGURE 21 - RESIDUAL AUTOCORRELATION
# =====================================================================

plt.figure(figsize=(12, 6))

sns.lineplot(

    data=acf,

    x="Lag",

    y="ACF",

    hue="Model"

)

plt.axhline(

    0,

    color="black"

)

plt.xlabel("Calendar Lag (Days)")

plt.ylabel("Residual Autocorrelation")

plt.title("Residual Autocorrelation Comparison")

save("21_residual_acf.png")


# =====================================================================
# FIGURE 22 - CUMULATIVE ERROR DISTRIBUTION
# =====================================================================

plt.figure(figsize=(10, 6))

for name, column in models.items():

    error = np.sort(

        abs(

            rt[column] - rt.Actual

        )

    )

    plt.step(

        error,

        np.arange(1, len(error) + 1)

        / len(error),

        label=name

    )

plt.legend()

plt.xlabel("Absolute Forecasting Error")

plt.ylabel("Empirical Cumulative Probability")

plt.title("Cumulative Forecast Error Distribution")

save("22_error_ecdf.png")


# =====================================================================
# FIGURE 23 - TREE DEPTH DISTRIBUTION
# =====================================================================

plt.figure(figsize=(10, 6))

sns.histplot(

    trees.Depth,

    discrete=True

)

plt.xlabel("Tree Depth")

plt.ylabel("Number of Trees")

plt.title("Random Forest Tree Depth Distribution")

save("23_tree_depth.png")


# =====================================================================
# FIGURE 24 - RESIDUAL VS PREDICTED
# =====================================================================

plt.figure(figsize=(10, 6))

plt.scatter(

    rt.Predicted,

    rt.Residual,

    alpha=0.6

)

plt.axhline(

    0,

    color="black"

)

plt.xlabel("Predicted PM2.5")

plt.ylabel("Residual")

plt.title("Random Forest Residual Analysis")

save("24_residual_vs_prediction.png")


# =====================================================================
# 28. FINAL INTEGRITY CHECKS
# =====================================================================

assert len(allcv) == 5 * len(search)

assert len(selected) == 5

assert np.isfinite(res.Predicted).all()

assert len(res) == 1805

np.testing.assert_allclose(

    res.Actual,

    base.Actual

)

np.testing.assert_allclose(

    res.Actual,

    ridge.Actual

)

loaded = joblib.load(path)

np.testing.assert_allclose(

    loaded["model"].predict(test[cols]),

    rt.Predicted

)

assert model.n_features_in_ == len(cols)

assert len(generated) == 24

print("\n--- DATA INTEGRITY CHECKS ---")

print("All CV configurations evaluated: PASSED")

print("Five chronological folds: PASSED")

print("Prediction alignment: PASSED")

print("One-day forecast horizon: PASSED")

print("Genuine target alignment: PASSED")

print("Persistence alignment: PASSED")

print("Ridge alignment: PASSED")

print("Finite predictions: PASSED")

print("Saved model reproducibility: PASSED")

print("Feature count verification: PASSED")


# =====================================================================
# 29. FINAL MODEL SUMMARY
# =====================================================================

final = perf[

    (perf.split == "test")

    &

    (perf.Model == NAME)

].iloc[0]

persistence_test = perf[

    (perf.split == "test")

    &

    (perf.Model == "Persistence")

].iloc[0]

ridge_test = perf[

    (perf.split == "test")

    &

    (perf.Model == "Ridge Regression")

].iloc[0]

summary = {

    "Model": NAME,

    "Horizon_Days": 1,

    "Feature_Set": fs,

    "Feature_Count": len(cols),

    "Parameters": json.dumps(p),

    "Configurations": len(search),

    "Mean_CV_RMSE": best.Mean_CV_RMSE,

    "Std_CV_RMSE": best.Std_CV_RMSE,

    **final.drop(

        ["Model", "split"]

    ).to_dict(),

    **cost,

    "Figures": len(generated)

}

pd.DataFrame([summary]).to_csv(

    T / "20_overview.csv",

    index=False

)

print("\n" + "=" * 70)

print("STAGE 07 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\nModel:", NAME)

print("Forecast horizon: 1 day")

print("Selected feature set:", fs)

print("Selected input features:", len(cols))

print("Selected hyperparameters:", p)

print("Total predictions:", len(res))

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

    "Forecast_Skill",

    "Skill_vs_Ridge"

]:

    print(

        f"{metric}: {final[metric]:.4f}"

    )

print("\n--- IMPROVEMENT OVER PERSISTENCE ---")

print(

    "Persistence test RMSE:",

    round(persistence_test.RMSE, 4)

)

print(

    "Random Forest test RMSE:",

    round(final.RMSE, 4)

)

print(

    "RMSE reduction:",

    round(

        100 * (

            1 - final.RMSE

            / persistence_test.RMSE

        ),

        4

    ),

    "%"

)

print(

    "MAE reduction:",

    round(

        100 * (

            1 - final.MAE

            / persistence_test.MAE

        ),

        4

    ),

    "%"

)

print("\n--- IMPROVEMENT OVER RIDGE ---")

print(

    "Ridge test RMSE:",

    round(ridge_test.RMSE, 4)

)

print(

    "Random Forest test RMSE:",

    round(final.RMSE, 4)

)

print(

    "RMSE reduction:",

    round(

        100 * (

            1 - final.RMSE

            / ridge_test.RMSE

        ),

        4

    ),

    "%"

)

print(

    "\nMean CV RMSE:",

    round(best.Mean_CV_RMSE, 4)

)

print(

    "CV RMSE standard deviation:",

    round(best.Std_CV_RMSE, 4)

)

print("\nFigures generated:", len(generated))

print("Tables generated: 20")

print("Prediction files generated: 4")

print("Trained model files generated: 1")

print("\nNext stage: LSTM Neural Network")

print("=" * 70)
