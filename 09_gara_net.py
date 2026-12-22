
# ============================================================
# KARACHI AIR QUALITY FORECASTING CEP
# STAGE 09B - GARA-NET V2
# GAP-AUGMENTED RELIABILITY-ADAPTIVE RESIDUAL FORECASTING
# FORECAST HORIZON: 1 DAY
# ============================================================

import time
import json
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from scipy.special import softmax
from scipy.optimize import minimize

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
N_JOBS = 6

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

DATA = ROOT / "processed_data"
MODELS = ROOT / "models"
PRED = ROOT / "predictions"

TABLES = ROOT / "tables" / "GARA_Net_V2"
FIGURES = ROOT / "figures" / "GARA_Net_V2"

for folder in [TABLES, FIGURES, MODELS, PRED]:
    folder.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)

GAP_LENGTHS = [1, 3, 7, 14, 30, 63]
GAP_REPETITIONS = 8

SPLITS = ["train", "validation", "test"]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

START_TIME = time.perf_counter()

print("=" * 75)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 09B - GARA-NET V2")
print("FORECAST HORIZON: 1 DAY")
print("=" * 75)

# ============================================================
# 2. LOAD DATA
# ============================================================

data = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv",
    parse_dates=["date", "target_date"]
).sort_values("date").reset_index(drop=True)

master = pd.read_csv(
    DATA / "Karachi_Master_Feature_Dataset.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

processed = pd.read_csv(
    DATA / "Karachi_Preprocessed_Dataset.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

features = pd.read_csv(
    DATA / "Feature_Columns.csv"
)["Feature"].tolist()

dictionary = pd.read_csv(
    ROOT / "tables" / "Feature_Engineering"
    / "01_feature_dictionary.csv"
)

assert len(features) == 107
assert data["date"].is_unique
assert master.index.is_unique
assert processed.index.is_unique

assert master.index.equals(processed.index)

assert (
    data["target_date"] - data["date"]
).eq(pd.Timedelta(days=1)).all()

assert np.isfinite(
    data[features].to_numpy(dtype=float)
).all()

np.testing.assert_allclose(
    processed["pm25_observed"]
    .reindex(data["target_date"]).to_numpy(),
    data["target"].to_numpy()
)

train = data[data["split"] == "train"].copy()

validation = data[
    data["split"] == "validation"
].copy()

test = data[data["split"] == "test"].copy()

assert len(train) == 1271
assert len(validation) == 304
assert len(test) == 230

print("\n--- DATASET INFORMATION ---")
print("Total forecasting samples:", len(data))
print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Test samples:", len(test))
print("Available features:", len(features))

# ============================================================
# 3. FEATURE CONFIGURATIONS
# ============================================================

categories = {
    category: group["Feature"].tolist()
    for category, group in dictionary.groupby("Category")
}

def get_features(category_names):
    selected = set()

    for category in category_names:
        selected.update(categories[category])

    return [f for f in features if f in selected]


F1 = get_features([
    "PM2.5 History"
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

F5 = [
    f for f in features
    if f not in (
        categories["Missing-Data Indicators"]
        + categories["Data Reliability"]
    )
]

F6 = features.copy()

FEATURE_SETS = {
    "F1": F1,
    "F3": F3,
    "F4": F4,
    "F5": F5,
    "F6": F6
}

assert len(F1) == 7
assert len(F3) == 34
assert len(F4) == 43
assert len(F5) == 93
assert len(F6) == 107

for name, cols in FEATURE_SETS.items():
    print(name, ":", len(cols), "features")

# ============================================================
# 4. LOAD PREVIOUS MODELS
# ============================================================

ridge_artifact = joblib.load(
    MODELS / "Ridge_H1_Model.joblib"
)

rf_artifact = joblib.load(
    MODELS / "Random_Forest_H1_Model.joblib"
)

ridge_template = ridge_artifact["model"]
ridge_features = ridge_artifact["feature_columns"]

rf_template = rf_artifact["model"]
rf_features = rf_artifact["feature_columns"]

print("\nPrevious Ridge features:", len(ridge_features))
print("Previous RF features:", len(rf_features))

# ============================================================
# 5. PERFORMANCE METRICS
# ============================================================

def metrics(y, p):

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    residual = p - y

    mse = mean_squared_error(y, p)
    nonzero = y != 0

    denominator = np.abs(y) + np.abs(p)

    smape = np.mean(
        np.divide(
            200 * np.abs(residual),
            denominator,
            out=np.zeros_like(residual),
            where=denominator != 0
        )
    )

    return {
        "Samples": len(y),
        "MAE": mean_absolute_error(y, p),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": (
            r2_score(y, p)
            if len(y) > 1 and np.std(y) > 0
            else np.nan
        ),
        "MAPE": (
            100 * np.mean(
                np.abs(residual[nonzero] / y[nonzero])
            )
            if nonzero.any() else np.nan
        ),
        "sMAPE": smape,
        "MBE": residual.mean(),
        "Pearson_r": (
            np.corrcoef(y, p)[0, 1]
            if len(y) > 1
            and np.std(y) > 0
            and np.std(p) > 0
            else np.nan
        )
    }


def rmse(y, p):
    return np.sqrt(mean_squared_error(y, p))


# ============================================================
# 6. ORIGINAL CHRONOLOGICAL CV FOLDS
# ============================================================

boundaries = pd.read_csv(
    ROOT / "tables" / "Persistence"
    / "07_expanding_window_cv.csv",
    parse_dates=[
        "Validation_Start",
        "Validation_End"
    ]
).sort_values("Fold")

folds = []

for _, row in boundaries.iterrows():

    fold = int(row["Fold"])
    start = row["Validation_Start"]
    end = row["Validation_End"]

    tr = train[
        train["target_date"] < start
    ].copy()

    va = train[
        (train["date"] >= start)
        & (train["target_date"] <= end)
    ].copy()

    assert len(tr) == int(row["Train_Samples"])
    assert len(va) == int(row["Samples"])

    assert tr["target_date"].max() < va["date"].min()

    folds.append((fold, tr, va))

assert len(folds) == 5

print("\n--- CHRONOLOGICAL FOLDS ---")

for fold, tr, va in folds:
    print(
        f"Fold {fold}: "
        f"Train={len(tr)}, Validation={len(va)}"
    )

# ============================================================
# 7. CANDIDATE FORECASTING EXPERTS
# ============================================================

candidate_models = []

def add_candidate(family, feature_set, estimator):

    candidate_models.append({
        "ID": len(candidate_models) + 1,
        "Family": family,
        "Feature_Set": feature_set,
        "Features": FEATURE_SETS[feature_set],
        "Estimator": estimator
    })


# XGBoost candidates

for fs, depth, lr, trees in product(
    ["F3", "F4", "F5", "F6"],
    [2, 3],
    [0.03, 0.07],
    [150, 350]
):

    add_candidate(
        "XGBoost",
        fs,
        XGBRegressor(
            n_estimators=trees,
            max_depth=depth,
            learning_rate=lr,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=10.0,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=N_JOBS,
            tree_method="hist",
            verbosity=0
        )
    )


# LightGBM candidates

for fs, leaves, lr, trees in product(
    ["F3", "F4", "F5", "F6"],
    [7, 15],
    [0.03, 0.07],
    [150, 350]
):

    add_candidate(
        "LightGBM",
        fs,
        LGBMRegressor(
            n_estimators=trees,
            learning_rate=lr,
            num_leaves=leaves,
            max_depth=5,
            min_child_samples=20,
            reg_alpha=1.0,
            reg_lambda=10.0,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=-1
        )
    )


# Extra Trees candidates

for fs, depth, leaf in product(
    ["F3", "F4", "F5", "F6"],
    [8, 15, None],
    [3, 8]
):

    add_candidate(
        "Extra Trees",
        fs,
        ExtraTreesRegressor(
            n_estimators=200,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=0.8,
            random_state=SEED,
            n_jobs=N_JOBS
        )
    )


# Histogram Gradient Boosting candidates

for fs, leaves, lr in product(
    ["F3", "F4", "F5", "F6"],
    [7, 15],
    [0.03, 0.07]
):

    add_candidate(
        "HistGradientBoosting",
        fs,
        HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=lr,
            max_leaf_nodes=leaves,
            min_samples_leaf=20,
            l2_regularization=10,
            early_stopping=False,
            random_state=SEED
        )
    )

print("\n--- EXPERT SEARCH ---")
print("Configurations:", len(candidate_models))
print("Total CV fits:", len(candidate_models) * 5)

# ============================================================
# 8. OPTIMIZE ADDITIONAL EXPERTS
# ============================================================

expert_search = []

for candidate in candidate_models:

    fold_errors = []

    cols = candidate["Features"]

    for fold, tr, va in folds:

        estimator = clone(candidate["Estimator"])

        estimator.fit(
            tr[cols],
            tr["target"]
        )

        prediction = estimator.predict(
            va[cols]
        )

        fold_errors.append(
            rmse(va["target"], prediction)
        )

    result = {
        "ID": candidate["ID"],
        "Family": candidate["Family"],
        "Feature_Set": candidate["Feature_Set"],
        "Feature_Count": len(cols),
        "Mean_CV_RMSE": np.mean(fold_errors),
        "CV_RMSE_SD": np.std(
            fold_errors, ddof=1
        )
    }

    expert_search.append(result)

    print(
        f"Expert {candidate['ID']:3d}/"
        f"{len(candidate_models)} | "
        f"{candidate['Family']:22s} | "
        f"{candidate['Feature_Set']} | "
        f"RMSE={result['Mean_CV_RMSE']:.4f}",
        flush=True
    )

expert_search = pd.DataFrame(
    expert_search
).sort_values("Mean_CV_RMSE")

expert_search.to_csv(
    TABLES / "01_expert_search.csv",
    index=False
)

best_families = (
    expert_search.groupby(
        "Family", sort=False
    ).head(1)
)

print("\n--- BEST ADDITIONAL EXPERTS ---")
print(
    best_families.round(4)
    .to_string(index=False)
)

# ============================================================
# 9. BUILD EXPERT COLLECTION
# ============================================================

expert_templates = {
    "Ridge": (
        ridge_template,
        ridge_features
    ),
    "RF": (
        rf_template,
        rf_features
    )
}

for _, row in best_families.iterrows():

    candidate = candidate_models[
        int(row["ID"]) - 1
    ]

    expert_templates[
        candidate["Family"]
    ] = (
        candidate["Estimator"],
        candidate["Features"]
    )

EXPERT_NAMES = [
    "Persistence"
] + list(expert_templates.keys())

print("\nAvailable experts:")
print(EXPERT_NAMES)

# ============================================================
# 10. GAP-AWARE CAUSAL IMPUTATION
# ============================================================

def adaptive_imputation(series):

    series = series.astype(float)

    output = np.full(
        len(series), np.nan
    )

    history = []
    monthly_history = {
        month: [] for month in range(1, 13)
    }

    last_observed = np.nan
    gap_age = 0

    for i, (date, value) in enumerate(
        series.items()
    ):

        if np.isfinite(value):

            output[i] = value

            history.append(value)
            monthly_history[date.month].append(value)

            last_observed = value
            gap_age = 0

        else:

            gap_age += 1

            if not history:
                continue

            month_values = monthly_history[
                date.month
            ]

            seasonal = (
                np.median(month_values)
                if len(month_values) >= 5
                else np.median(history)
            )

            weight = np.exp(
                -(gap_age - 1) / 7.0
            )

            output[i] = (
                weight * last_observed
                + (1 - weight) * seasonal
            )

    return pd.Series(
        output,
        index=series.index
    )


# ============================================================
# 11. RECONSTRUCT PM2.5 FEATURES AFTER MASKING
# ============================================================

def rebuild_pm_features(observed, original_features):

    frame = original_features.copy()

    observed = observed.reindex(frame.index)

    pm = adaptive_imputation(observed)

    missing = observed.isna().astype(int)

    gap = np.zeros(len(frame), dtype=int)

    age = 0

    for i, value in enumerate(missing):

        age = age + 1 if value else 0
        gap[i] = age

    frame["pm25_current"] = pm

    for lag in [1, 2, 3, 7, 14, 30]:

        frame[f"pm25_lag_{lag}"] = pm.shift(lag)

        frame[f"pm25_missing_lag_{lag}"] = (
            missing.shift(lag)
        )

    for window in [3, 7, 14, 30]:

        rolling = pm.rolling(
            window,
            min_periods=window
        )

        frame[f"pm25_roll_mean_{window}"] = (
            rolling.mean()
        )

        frame[f"pm25_roll_std_{window}"] = (
            rolling.std()
        )

        frame[f"pm25_roll_min_{window}"] = (
            rolling.min()
        )

        frame[f"pm25_roll_max_{window}"] = (
            rolling.max()
        )

        frame[f"observed_fraction_{window}"] = (
            1 - missing.rolling(
                window,
                min_periods=window
            ).mean()
        )

    for lag in [1, 3, 7]:

        frame[f"pm25_change_{lag}"] = (
            pm - pm.shift(lag)
        )

    frame["pm25_short_long_trend"] = (
        pm.rolling(3).mean()
        - pm.rolling(14).mean()
    )

    frame["pm25_weekly_trend"] = (
        pm.rolling(7).mean()
        - pm.rolling(30).mean()
    )

    frame["pm25_missing_current"] = missing
    frame["gap_age_current"] = gap

    return frame


# Verify reconstructed features against Stage 4.

reconstructed = rebuild_pm_features(
    processed["pm25_observed"],
    master[features]
)

ready_dates = data["date"]

np.testing.assert_allclose(
    reconstructed.loc[
        ready_dates, features
    ].to_numpy(dtype=float),
    master.loc[
        ready_dates, features
    ].to_numpy(dtype=float),
    rtol=1e-5,
    atol=1e-5
)

print("\nCausal feature reconstruction: PASSED")

# ============================================================
# 12. ARTIFICIAL GAP AUGMENTATION
# ============================================================

def generate_augmented_origins(
    frame,
    repetitions,
    random_seed
):

    local_rng = np.random.default_rng(
        random_seed
    )

    # Only data through the latest forecast origin
    # are available for feature reconstruction.

    cutoff = frame["date"].max()

    original_observed = processed.loc[
        :cutoff, "pm25_observed"
    ].copy()

    original_features = master.loc[
        :cutoff, features
    ].copy()

    augmented = []

    for length in GAP_LENGTHS:

        eligible = []

        for _, row in frame.iterrows():

            origin = row["date"]

            start = origin - pd.Timedelta(
                days=length - 1
            )

            preceding = start - pd.Timedelta(
                days=1
            )

            if preceding not in original_observed.index:
                continue

            if not np.isfinite(
                original_observed.loc[preceding]
            ):
                continue

            block = original_observed.loc[
                start:origin
            ]

            if (
                len(block) == length
                and block.notna().all()
            ):
                eligible.append(origin)

        if not eligible:
            continue

        chosen = local_rng.choice(
            len(eligible),
            size=min(
                repetitions,
                len(eligible)
            ),
            replace=False
        )

        for index in chosen:

            origin = eligible[index]

            start = origin - pd.Timedelta(
                days=length - 1
            )

            masked = original_observed.loc[
                :origin
            ].copy()

            masked.loc[start:origin] = np.nan

            rebuilt = rebuild_pm_features(
                masked,
                original_features.loc[:origin]
            )

            sample = frame.loc[
                frame["date"] == origin
            ].copy()

            sample.loc[:, features] = (
                rebuilt.loc[
                    origin, features
                ].to_numpy()
            )

            if not np.isfinite(
                sample[features]
                .to_numpy(dtype=float)
            ).all():
                continue

            sample["Artificial_Gap"] = length

            sample["Scenario"] = (
                f"Gap_{length}"
            )

            augmented.append(sample)

    if not augmented:
        return pd.DataFrame()

    return pd.concat(
        augmented,
        ignore_index=True
    )


# ============================================================
# 13. GENERATE EXPERT PREDICTIONS
# ============================================================

def fit_experts(frame):

    fitted = {}

    for name, (template, cols) in (
        expert_templates.items()
    ):

        estimator = clone(template)

        estimator.fit(
            frame[cols],
            frame["target"]
        )

        fitted[name] = {
            "Model": estimator,
            "Features": cols
        }

    return fitted


def predict_experts(frame, fitted):

    result = frame.copy()

    result["Persistence"] = (
        result["pm25_current"]
    )

    for name, artifact in fitted.items():

        result[name] = artifact[
            "Model"
        ].predict(
            result[artifact["Features"]]
        )

    return result


# ============================================================
# 14. CLEAN AND AUGMENTED OOF PREDICTIONS
# ============================================================

clean_oof = []
augmented_oof = []

print("\n--- RECONSTRUCTING OOF EXPERT FORECASTS ---")

for fold, tr, va in folds:

    fitted = fit_experts(tr)

    clean = predict_experts(
        va, fitted
    )

    clean["Fold"] = fold
    clean["Scenario"] = "Natural"
    clean["Artificial_Gap"] = 0

    clean_oof.append(clean)

    augmented = generate_augmented_origins(
        va,
        GAP_REPETITIONS,
        SEED + fold
    )

    if len(augmented):

        augmented = predict_experts(
            augmented,
            fitted
        )

        augmented["Fold"] = fold

        augmented_oof.append(
            augmented
        )

    print(
        f"Fold {fold} | "
        f"Natural={len(clean)} | "
        f"Augmented={len(augmented)}",
        flush=True
    )

oof = pd.concat(
    clean_oof,
    ignore_index=True
)

aug_oof = pd.concat(
    augmented_oof,
    ignore_index=True
)

assert oof["split"].eq("train").all()
assert aug_oof["split"].eq("train").all()

assert oof["date"].is_unique

np.testing.assert_allclose(
    aug_oof["target"],
    processed["pm25_observed"]
    .reindex(
        aug_oof["target_date"]
    ).to_numpy()
)

assert (
    aug_oof["gap_age_current"]
    == aug_oof["Artificial_Gap"]
).all()

oof.to_csv(
    PRED / "GARA_Net_V2_H1_Expert_OOF.csv",
    index=False
)

aug_oof.to_csv(
    PRED / "GARA_Net_V2_H1_Augmented_OOF.csv",
    index=False
)

print("\nNatural OOF samples:", len(oof))
print("Augmented OOF samples:", len(aug_oof))

# ============================================================
# 15. CONTEXT FEATURES FOR ADAPTIVE LEARNING
# ============================================================

RELIABILITY = [
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30",
    "weather_missing_fraction_current",
    "weather_missing_fraction_7"
]

CONTEXT = [
    "pm25_current",
    "pm25_change_1",
    "pm25_change_3",
    "pm25_roll_std_7",
    "pm25_roll_mean_7",
    "pm25_short_long_trend",
    "day_of_year_sin",
    "day_of_year_cos",
    "WS10M_current",
    "RH2M_current",
    "T2M_current",
    "PS_current",
    "QV2M_current"
]

def gate_context(
    frame,
    experts,
    use_reliability=True
):

    cols = CONTEXT.copy()

    if use_reliability:
        cols += RELIABILITY

    Z = frame[cols].copy()

    if use_reliability:

        Z["gap_age_current"] = np.log1p(
            Z["gap_age_current"]
        )

    Z["Expert_Disagreement"] = (
        frame[experts].std(
            axis=1,
            ddof=0
        )
    )

    Z["Expert_Mean"] = (
        frame[experts].mean(axis=1)
    )

    Z["RF_Forecast"] = frame["RF"]

    Z["RF_Persistence_Difference"] = (
        frame["RF"] - frame["Persistence"]
    )

    assert np.isfinite(
        Z.to_numpy(dtype=float)
    ).all()

    return Z


# ============================================================
# 16. META-LEARNER TRAINING
# ============================================================

def fit_meta(
    clean,
    augmented,
    experts,
    augmentation_weight,
    use_reliability,
    error_learner,
    residual_learner
):

    frames = [clean]

    weights = [
        np.ones(len(clean))
    ]

    if (
        augmentation_weight > 0
        and len(augmented)
    ):

        frames.append(augmented)

        weights.append(
            np.full(
                len(augmented),
                augmentation_weight
            )
        )

    training = pd.concat(
        frames,
        ignore_index=True
    )

    sample_weights = np.concatenate(
        weights
    )

    Z = gate_context(
        training,
        experts,
        use_reliability
    )

    y = training["target"].to_numpy()

    error_models = {}

    # Predict conditional log-squared error
    # for each forecasting expert.

    for expert in experts:

        error_target = np.log1p(
            (
                y - training[expert].to_numpy()
            ) ** 2
        )

        if error_learner == "Ridge":

            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=100)
            )

            model.fit(
                Z,
                error_target,
                ridge__sample_weight=sample_weights
            )

        else:

            model = HistGradientBoostingRegressor(
                max_iter=80,
                max_leaf_nodes=5,
                learning_rate=0.04,
                min_samples_leaf=25,
                l2_regularization=20,
                early_stopping=False,
                random_state=SEED
            )

            model.fit(
                Z,
                error_target,
                sample_weight=sample_weights
            )

        error_models[expert] = model

    # Residual correction is anchored to RF.
    # All training RF predictions are OOF.

    residual_target = (
        y - training["RF"].to_numpy()
    )

    if residual_learner == "Ridge":

        residual_model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=200)
        )

        residual_model.fit(
            Z,
            residual_target,
            ridge__sample_weight=sample_weights
        )

    else:

        residual_model = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=7,
            learning_rate=0.03,
            min_samples_leaf=30,
            l2_regularization=30,
            early_stopping=False,
            random_state=SEED
        )

        residual_model.fit(
            Z,
            residual_target,
            sample_weight=sample_weights
        )

    # Static ensemble control.

    P = training[experts].to_numpy()

    def objective(w):

        return np.average(
            (P @ w - y) ** 2,
            weights=sample_weights
        )

    opt = minimize(
        objective,
        np.full(
            len(experts),
            1 / len(experts)
        ),
        method="SLSQP",
        bounds=[
            (0, 1)
        ] * len(experts),
        constraints=[{
            "type": "eq",
            "fun": lambda w: w.sum() - 1
        }],
        options={
            "maxiter": 500,
            "ftol": 1e-10
        }
    )

    if not opt.success:
        raise RuntimeError(
            "Static ensemble optimization failed: "
            + opt.message
        )

    return {
        "Experts": experts,
        "Error_Models": error_models,
        "Residual_Model": residual_model,
        "Use_Reliability": use_reliability,
        "Static_Weights": opt.x,
        "Residual_Limit": max(
            1.0,
            np.quantile(
                np.abs(residual_target),
                0.95
            )
        )
    }


# ============================================================
# 17. GENERATE META-LEARNER COMPONENTS
# ============================================================

def meta_components(model, frame):

    experts = model["Experts"]

    Z = gate_context(
        frame,
        experts,
        model["Use_Reliability"]
    )

    log_errors = np.column_stack([
        model["Error_Models"][expert].predict(Z)
        for expert in experts
    ])

    log_errors = np.maximum(
        log_errors, 0
    )

    residual = model[
        "Residual_Model"
    ].predict(Z)

    residual = np.clip(
        residual,
        -model["Residual_Limit"],
        model["Residual_Limit"]
    )

    return {
        "P": frame[experts].to_numpy(),
        "RF": frame["RF"].to_numpy(),
        "Log_Errors": log_errors,
        "Residual": residual,
        "Static_Weights": model["Static_Weights"]
    }


def combine(
    components,
    gate,
    temperature,
    alpha,
    beta
):

    P = components["P"]

    if gate == "Error_Aware":

        weights = softmax(
            -components["Log_Errors"]
            / temperature,
            axis=1
        )

    elif gate == "Static":

        weights = np.tile(
            components["Static_Weights"],
            (len(P), 1)
        )

    else:

        weights = np.full(
            P.shape,
            1 / P.shape[1]
        )

    ensemble = np.sum(
        weights * P,
        axis=1
    )

    prediction = (
        (1 - alpha) * components["RF"]
        + alpha * ensemble
        + beta * components["Residual"]
    )

    # PM2.5 cannot be negative.

    prediction = np.maximum(
        prediction, 0
    )

    return prediction, weights


# ============================================================
# 18. EXPERIMENTAL CONFIGURATIONS
# ============================================================

boosting_experts = [
    "XGBoost",
    "LightGBM",
    "Extra Trees",
    "HistGradientBoosting"
]

ranked_boosting = (
    best_families.sort_values(
        "Mean_CV_RMSE"
    )["Family"].tolist()
)

EXPERT_SETS = {
    "RF_Ridge": [
        "RF", "Ridge"
    ],

    "RF_Ridge_Persistence": [
        "RF", "Ridge", "Persistence"
    ],

    "RF_BestBoost": [
        "RF", ranked_boosting[0]
    ],

    "RF_TopBoosts": [
        "RF", "Ridge"
    ] + ranked_boosting[:2],

    "All_Experts": EXPERT_NAMES
}

meta_configs = []

for (
    expert_set,
    aug_weight,
    reliability,
    error_learner,
    residual_learner
) in product(
    EXPERT_SETS.keys(),
    [0.0, 0.5, 1.0],
    [False, True],
    ["Ridge", "HGB"],
    ["Ridge", "HGB"]
):

    meta_configs.append({
        "Meta_ID": len(meta_configs) + 1,
        "Expert_Set": expert_set,
        "Augmentation_Weight": aug_weight,
        "Reliability": reliability,
        "Error_Learner": error_learner,
        "Residual_Learner": residual_learner
    })

# Include simple controls and adaptive combinations.

blend_configs = []

for gate in [
    "Equal",
    "Static",
    "Error_Aware"
]:

    temperatures = (
        [0.25, 0.5, 1.0, 2.0]
        if gate == "Error_Aware"
        else [1.0]
    )

    for temperature, alpha, beta in product(
        temperatures,
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [0.0, 0.25, 0.5, 0.75, 1.0]
    ):

        # Avoid duplicate RF-only configurations.

        if alpha == 0 and (
            gate != "Equal"
            or temperature != 1.0
        ):
            continue

        blend_configs.append({
            "Gate": gate,
            "Temperature": temperature,
            "Alpha": alpha,
            "Beta": beta
        })

print("\n--- META-OPTIMIZATION ---")
print("Meta configurations:", len(meta_configs))
print("Blend configurations:", len(blend_configs))
print(
    "Total candidate combinations:",
    len(meta_configs) * len(blend_configs)
)

# ============================================================
# 19. CHRONOLOGICAL META-VALIDATION
# ============================================================

search_results = []

# 80% natural forecasting objective
# 20% controlled missing-data objective.
# Fixed before evaluating the final test data.

NATURAL_WEIGHT = 0.80
GAP_WEIGHT = 0.20

for config in meta_configs:

    experts = EXPERT_SETS[
        config["Expert_Set"]
    ]

    fold_cache = []

    for fold in range(2, 6):

        clean_val = oof[
            oof["Fold"] == fold
        ].copy()

        aug_val = aug_oof[
            aug_oof["Fold"] == fold
        ].copy()

        first_origin = clean_val[
            "date"
        ].min()

        clean_train = oof[
            (oof["Fold"] < fold)
            & (
                oof["target_date"]
                < first_origin
            )
        ].copy()

        aug_train = aug_oof[
            (aug_oof["Fold"] < fold)
            & (
                aug_oof["target_date"]
                < first_origin
            )
        ].copy()

        assert (
            clean_train["target_date"].max()
            < first_origin
        )

        meta_model = fit_meta(
            clean_train,
            aug_train,
            experts,
            config["Augmentation_Weight"],
            config["Reliability"],
            config["Error_Learner"],
            config["Residual_Learner"]
        )

        natural_components = meta_components(
            meta_model,
            clean_val
        )

        gap_components = (
            meta_components(
                meta_model,
                aug_val
            )
            if len(aug_val)
            else None
        )

        fold_cache.append({
            "Fold": fold,
            "Natural": clean_val,
            "Augmented": aug_val,
            "Natural_Components": natural_components,
            "Gap_Components": gap_components
        })

    local_results = []

    for blend in blend_configs:

        natural_errors = []
        gap_errors = []

        for cached in fold_cache:

            natural_prediction, _ = combine(
                cached["Natural_Components"],
                blend["Gate"],
                blend["Temperature"],
                blend["Alpha"],
                blend["Beta"]
            )

            natural_errors.append(
                rmse(
                    cached["Natural"]["target"],
                    natural_prediction
                )
            )

            if cached["Gap_Components"] is not None:

                gap_prediction, _ = combine(
                    cached["Gap_Components"],
                    blend["Gate"],
                    blend["Temperature"],
                    blend["Alpha"],
                    blend["Beta"]
                )

                gap_frame = cached[
                    "Augmented"
                ].copy()

                gap_frame["Prediction"] = (
                    gap_prediction
                )

                gap_rmse = []

                # Equal weighting of gap lengths.

                for _, group in gap_frame.groupby(
                    "Artificial_Gap"
                ):

                    gap_rmse.append(
                        rmse(
                            group["target"],
                            group["Prediction"]
                        )
                    )

                gap_errors.append(
                    np.mean(gap_rmse)
                )

        natural_score = np.mean(
            natural_errors
        )

        gap_score = (
            np.mean(gap_errors)
            if gap_errors
            else natural_score
        )

        combined_score = (
            NATURAL_WEIGHT * natural_score
            + GAP_WEIGHT * gap_score
        )

        local_results.append({
            **config,
            **blend,
            "Natural_CV_RMSE": natural_score,
            "Gap_CV_RMSE": gap_score,
            "Natural_CV_SD": np.std(
                natural_errors,
                ddof=1
            ),
            "Selection_Score": combined_score
        })

    search_results.extend(
        local_results
    )

    local_best = min(
        local_results,
        key=lambda x: x["Selection_Score"]
    )

    print(
        f"Meta {config['Meta_ID']:3d}/"
        f"{len(meta_configs)} | "
        f"{config['Expert_Set']:20s} | "
        f"Natural={local_best['Natural_CV_RMSE']:.4f} | "
        f"Gap={local_best['Gap_CV_RMSE']:.4f} | "
        f"Score={local_best['Selection_Score']:.4f}",
        flush=True
    )

    # Save checkpoint after every configuration.

    pd.DataFrame(search_results).to_csv(
        TABLES / "02_meta_search_checkpoint.csv",
        index=False
    )

search = pd.DataFrame(
    search_results
).sort_values([
    "Selection_Score",
    "Natural_CV_RMSE"
]).reset_index(drop=True)

search.to_csv(
    TABLES / "03_complete_meta_search.csv",
    index=False
)

# ============================================================
# 20. SELECT THE PROPOSED MODEL
# ============================================================

# Require genuine reliability-aware adaptation.
# Do not relabel RF-only or static controls
# as GARA-Net V2.

proposed_candidates = search[
    search["Reliability"].eq(True)
    & search["Gate"].eq("Error_Aware")
    & search["Augmentation_Weight"].gt(0)
    & search["Alpha"].gt(0)
].copy()

selected = proposed_candidates.iloc[0]

unrestricted_best = search.iloc[0]

accuracy_best = proposed_candidates.sort_values(
    "Natural_CV_RMSE"
).iloc[0]

print("\n--- SELECTED GARA-NET V2 ---")
print(selected.to_string())

print("\n--- UNRESTRICTED BEST CONFIGURATION ---")
print(unrestricted_best.to_string())

print("\n--- ACCURACY-ONLY BEST ADAPTIVE CONFIGURATION ---")
print(accuracy_best.to_string())

# ============================================================
# 21. MATCHED ABLATION CONFIGURATIONS
# ============================================================

base_match = (
    search["Expert_Set"].eq(
        selected["Expert_Set"]
    )
    & search["Error_Learner"].eq(
        selected["Error_Learner"]
    )
    & search["Residual_Learner"].eq(
        selected["Residual_Learner"]
    )
)

def matched_variant(**changes):

    config = selected.to_dict()

    config.update(changes)

    mask = base_match.copy()

    for col in [
        "Augmentation_Weight",
        "Reliability",
        "Gate",
        "Temperature",
        "Alpha",
        "Beta"
    ]:

        mask &= search[col].eq(
            config[col]
        )

    matches = search[mask]

    if matches.empty:
        raise ValueError(
            f"Missing ablation configuration: {changes}"
        )

    return matches.iloc[0]


variants = {
    "GARA-Net V2": selected,

    "V2 Without Augmentation": matched_variant(
        Augmentation_Weight=0.0
    ),

    "V2 Without Reliability": matched_variant(
        Reliability=False
    ),

    "V2 Without Residual": matched_variant(
        Beta=0.0
    ),

    "V2 Equal Gate": matched_variant(
        Gate="Equal",
        Temperature=1.0
    ),

    "V2 Static Gate": matched_variant(
        Gate="Static",
        Temperature=1.0
    )
}

ablation = pd.DataFrame([
    {
        "Variant": name,
        **row.to_dict()
    }
    for name, row in variants.items()
])

ablation.to_csv(
    TABLES / "04_matched_ablation.csv",
    index=False
)

print("\n--- MATCHED ABLATION ---")

print(
    ablation[[
        "Variant",
        "Natural_CV_RMSE",
        "Gap_CV_RMSE",
        "Selection_Score"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 22. FINAL EXPERT TRAINING
# ============================================================

print("\n--- TRAINING FINAL EXPERTS ---")

training_start = time.perf_counter()

final_experts = fit_experts(train)

final_frame = predict_experts(
    data,
    final_experts
)

expert_training_seconds = (
    time.perf_counter() - training_start
)

# Confirm original RF predictions are reproduced.

old_rf = pd.read_csv(
    PRED / "Random_Forest_H1_All_Predictions.csv",
    parse_dates=["date", "target_date"]
)

rf_check = final_frame[
    ["date", "target_date", "RF"]
].merge(
    old_rf[
        ["date", "target_date", "Predicted"]
    ],
    on=["date", "target_date"],
    validate="one_to_one"
)

assert len(rf_check) == len(data)

np.testing.assert_allclose(
    rf_check["RF"],
    rf_check["Predicted"],
    rtol=1e-5,
    atol=1e-4
)

print("Original RF reproduction: PASSED")

# ============================================================
# 23. FINAL GARA-NET V2 TRAINING
# ============================================================

def fit_selected_variant(config):

    return fit_meta(
        oof,
        aug_oof,
        EXPERT_SETS[
            config["Expert_Set"]
        ],
        float(config["Augmentation_Weight"]),
        bool(config["Reliability"]),
        config["Error_Learner"],
        config["Residual_Learner"]
    )


def predict_selected_variant(
    model,
    config,
    frame
):

    components = meta_components(
        model,
        frame
    )

    return combine(
        components,
        config["Gate"],
        float(config["Temperature"]),
        float(config["Alpha"]),
        float(config["Beta"])
    )


meta_training_start = time.perf_counter()

final_meta = fit_selected_variant(
    selected
)

meta_training_seconds = (
    time.perf_counter()
    - meta_training_start
)

v2_prediction, v2_weights = (
    predict_selected_variant(
        final_meta,
        selected,
        final_frame
    )
)

assert np.isfinite(
    v2_prediction
).all()

assert (v2_prediction >= 0).all()

np.testing.assert_allclose(
    v2_weights.sum(axis=1),
    1.0,
    atol=1e-10
)

# ============================================================
# 24. LOAD PREVIOUS COMPARISON MODELS
# ============================================================

previous_files = {
    "Persistence": (
        "Persistence_H1_All_Predictions.csv"
    ),
    "Ridge Regression": (
        "Ridge_H1_All_Predictions.csv"
    ),
    "Random Forest": (
        "Random_Forest_H1_All_Predictions.csv"
    ),
    "LSTM": (
        "LSTM_H1_All_Predictions.csv"
    ),
    "GARA-Net V1": (
        "GARA_Net_H1_All_Predictions.csv"
    )
}

results = final_frame[[
    "date",
    "target_date",
    "split",
    "target",
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30"
]].copy()

results = results.rename(
    columns={"target": "Actual"}
)

results["GARA-Net V2"] = v2_prediction

for name, filename in previous_files.items():

    previous = pd.read_csv(
        PRED / filename,
        parse_dates=[
            "date",
            "target_date"
        ]
    )

    previous = previous[[
        "date",
        "target_date",
        "Actual",
        "Predicted"
    ]].rename(columns={
        "Actual": "Previous_Actual",
        "Predicted": name
    })

    results = results.merge(
        previous,
        on=["date", "target_date"],
        how="left",
        validate="one_to_one"
    )

    available = results[
        "Previous_Actual"
    ].notna()

    np.testing.assert_allclose(
        results.loc[
            available, "Actual"
        ],
        results.loc[
            available, "Previous_Actual"
        ],
        rtol=1e-6,
        atol=1e-6
    )

    results = results.drop(
        columns="Previous_Actual"
    )

for name in boosting_experts:

    results[name] = final_frame[
        name
    ].to_numpy()

for i, expert in enumerate(
    final_meta["Experts"]
):

    results[
        "Weight_" + expert
    ] = v2_weights[:, i]

results["Predicted"] = (
    results["GARA-Net V2"]
)

results["Model"] = "GARA-Net V2"
results["Horizon_Days"] = 1

results["Residual"] = (
    results["Predicted"]
    - results["Actual"]
)

results["Absolute_Error"] = (
    results["Residual"].abs()
)

results["Squared_Error"] = (
    results["Residual"] ** 2
)

results["Origin_Status"] = np.where(
    results["pm25_missing_current"] == 0,
    "Observed",
    "Imputed"
)

results["Reliability_Group"] = pd.cut(
    results["observed_fraction_7"],
    bins=[
        -0.001,
        0.5,
        0.999999,
        1.000001
    ],
    labels=[
        "Low",
        "Moderate",
        "Fully Observed"
    ]
)

def season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


results["Season"] = (
    results["target_date"]
    .dt.month.map(season)
)

# ============================================================
# 25. FINAL PERFORMANCE COMPARISON
# ============================================================

comparison_models = (
    list(previous_files.keys())
    + boosting_experts
    + ["GARA-Net V2"]
)

comparison_rows = []

for split in SPLITS:

    subset = results[
        results["split"] == split
    ].dropna(
        subset=comparison_models
    )

    baseline_rmse = rmse(
        subset["Actual"],
        subset["Persistence"]
    )

    rf_rmse = rmse(
        subset["Actual"],
        subset["Random Forest"]
    )

    for name in comparison_models:

        score = metrics(
            subset["Actual"],
            subset[name]
        )

        comparison_rows.append({
            "Split": split,
            "Model": name,
            **score,
            "Forecast_Skill": (
                1 - score["RMSE"]
                / baseline_rmse
            ),
            "RMSE_Reduction_vs_RF_Percent": (
                100 * (
                    1 - score["RMSE"]
                    / rf_rmse
                )
            )
        })

comparison = pd.DataFrame(
    comparison_rows
)

comparison.to_csv(
    TABLES / "05_complete_model_comparison.csv",
    index=False
)

test_comparison = comparison[
    comparison["Split"] == "test"
].sort_values("RMSE")

assert test_comparison[
    "Samples"
].eq(230).all()

print("\n--- FINAL TEST COMPARISON ---")

print(
    test_comparison[[
        "Model",
        "Samples",
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
        "Forecast_Skill"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 26. FINAL MATCHED ABLATION EVALUATION
# ============================================================

final_ablation_rows = []

for name, config in variants.items():

    model = fit_selected_variant(
        config
    )

    prediction, _ = (
        predict_selected_variant(
            model,
            config,
            final_frame
        )
    )

    for split in [
        "validation",
        "test"
    ]:

        mask = final_frame[
            "split"
        ].eq(split).to_numpy()

        final_ablation_rows.append({
            "Variant": name,
            "Split": split,
            **metrics(
                final_frame.loc[
                    mask, "target"
                ],
                prediction[mask]
            )
        })

final_ablation = pd.DataFrame(
    final_ablation_rows
)

final_ablation.to_csv(
    TABLES / "06_final_ablation.csv",
    index=False
)

# ============================================================
# 27. NATURAL MISSING-DATA ROBUSTNESS
# ============================================================

subgroup_tables = {}

for group_col in [
    "Origin_Status",
    "Reliability_Group",
    "Season"
]:

    rows = []

    for split in SPLITS:

        subset = results[
            results["split"] == split
        ].dropna(
            subset=comparison_models
        )

        for group, frame in subset.groupby(
            group_col,
            observed=True
        ):

            for name in comparison_models:

                rows.append({
                    "Split": split,
                    group_col: group,
                    "Model": name,
                    **metrics(
                        frame["Actual"],
                        frame[name]
                    )
                })

    subgroup = pd.DataFrame(rows)

    subgroup_tables[group_col] = subgroup

    subgroup.to_csv(
        TABLES / f"07_{group_col}_performance.csv",
        index=False
    )

print("\n--- NATURAL MISSING-DATA TEST PERFORMANCE ---")

print(
    subgroup_tables["Origin_Status"].loc[
        lambda x: x["Split"].eq("test"),
        [
            "Origin_Status",
            "Model",
            "Samples",
            "MAE",
            "RMSE"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 28. CONTROLLED OUTAGE STRESS TEST
# ============================================================

# Test masks are generated only after
# the model configuration is frozen.

print("\n--- CONTROLLED GAP STRESS TEST ---")

stress = generate_augmented_origins(
    test,
    repetitions=20,
    random_seed=2026
)

assert len(stress) > 0

stress = predict_experts(
    stress,
    final_experts
)

stress["GARA-Net V2"], _ = (
    predict_selected_variant(
        final_meta,
        selected,
        stress
    )
)

stress_rows = []

for length, subset in stress.groupby(
    "Artificial_Gap"
):

    for name in (
        EXPERT_NAMES
        + ["GARA-Net V2"]
    ):

        stress_rows.append({
            "Gap_Days": length,
            "Model": name,
            **metrics(
                subset["target"],
                subset[name]
            )
        })

stress_results = pd.DataFrame(
    stress_rows
)

stress_results.to_csv(
    TABLES / "08_controlled_gap_stress_test.csv",
    index=False
)

stress.to_csv(
    PRED / "GARA_Net_V2_H1_Stress_Predictions.csv",
    index=False
)

print(
    stress_results[[
        "Gap_Days",
        "Model",
        "Samples",
        "MAE",
        "RMSE"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 29. EXPERT WEIGHT ANALYSIS
# ============================================================

weight_columns = [
    "Weight_" + name
    for name in final_meta["Experts"]
]

weight_summary = results.groupby(
    "split"
)[weight_columns].mean().reset_index()

weight_summary.to_csv(
    TABLES / "09_average_expert_weights.csv",
    index=False
)

weight_reliability = results.groupby(
    ["split", "Reliability_Group"],
    observed=True
)[weight_columns].mean().reset_index()

weight_reliability.to_csv(
    TABLES / "10_reliability_expert_weights.csv",
    index=False
)

print("\n--- AVERAGE EXPERT WEIGHTS ---")

print(
    weight_summary.round(4)
    .to_string(index=False)
)

# ============================================================
# 30. SAVE MODELS AND PREDICTIONS
# ============================================================

model_path = (
    MODELS / "GARA_Net_V2_H1_Model.joblib"
)

artifact = {
    "Model_Name": "GARA-Net V2",
    "Horizon_Days": 1,
    "Experts": final_experts,
    "Meta_Model": final_meta,
    "Configuration": selected.to_dict(),
    "Feature_Columns": features,
    "Training_Target_End": (
        train["target_date"].max()
    )
}

joblib.dump(
    artifact,
    model_path
)

with open(
    MODELS / "GARA_Net_V2_H1_Configuration.json",
    "w"
) as file:

    json.dump(
        selected.to_dict(),
        file,
        indent=4,
        default=str
    )

results.to_csv(
    PRED / "GARA_Net_V2_H1_All_Predictions.csv",
    index=False
)

for split in SPLITS:

    results[
        results["split"] == split
    ].to_csv(
        PRED / (
            f"GARA_Net_V2_H1_{split}_Predictions.csv"
        ),
        index=False
    )

# ============================================================
# 31. COMPUTATIONAL COST
# ============================================================

timings = []

for _ in range(10):

    start = time.perf_counter()

    frame = predict_experts(
        test,
        final_experts
    )

    _ = predict_selected_variant(
        final_meta,
        selected,
        frame
    )

    timings.append(
        (time.perf_counter() - start)
        * 1000
    )

cost = {
    "Expert_Training_Seconds": (
        expert_training_seconds
    ),
    "Meta_Training_Seconds": (
        meta_training_seconds
    ),
    "Median_Batch_Inference_ms": (
        np.median(timings)
    ),
    "Amortized_Per_Sample_ms": (
        np.median(timings) / len(test)
    ),
    "Saved_Model_Size_KB": (
        model_path.stat().st_size / 1024
    ),
    "Total_Stage_Runtime_Seconds": (
        time.perf_counter() - START_TIME
    )
}

pd.DataFrame([cost]).to_csv(
    TABLES / "11_computational_cost.csv",
    index=False
)

# ============================================================
# 32. RESEARCH VISUALIZATIONS
# ============================================================

figure_count = 0

def save_plot(name):

    global figure_count

    plt.tight_layout()

    plt.savefig(
        FIGURES / name,
        bbox_inches="tight"
    )

    plt.close()

    figure_count += 1

    print("Generated:", name)


# Figure 1 - Expert optimization

plt.figure(figsize=(12, 6))

sns.scatterplot(
    data=expert_search,
    x="ID",
    y="Mean_CV_RMSE",
    hue="Family",
    style="Feature_Set"
)

plt.title("Additional Forecasting Expert Optimization")

save_plot("01_expert_optimization.png")


# Figure 2 - Best additional experts

plt.figure(figsize=(10, 6))

sns.barplot(
    data=best_families,
    x="Family",
    y="Mean_CV_RMSE"
)

plt.xticks(rotation=20)

plt.title("Best Additional Expert Configurations")

save_plot("02_best_experts.png")


# Figure 3 - Accuracy and robustness trade-off

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=search,
    x="Natural_CV_RMSE",
    y="Gap_CV_RMSE",
    hue="Gate",
    alpha=0.3
)

plt.scatter(
    selected["Natural_CV_RMSE"],
    selected["Gap_CV_RMSE"],
    marker="*",
    s=250,
    color="red",
    label="Selected V2"
)

plt.title("Accuracy-Robustness Trade-off")
plt.legend()

save_plot("03_accuracy_robustness_tradeoff.png")


# Figures 4-7 - Overall model performance

for number, metric in enumerate(
    ["RMSE", "MAE", "R2", "MAPE"],
    start=4
):

    plt.figure(figsize=(13, 6))

    ordered = test_comparison.sort_values(
        metric,
        ascending=(metric != "R2")
    )

    sns.barplot(
        data=ordered,
        x="Model",
        y=metric,
        hue="Model",
        legend=False
    )

    plt.xticks(rotation=35, ha="right")

    plt.title(
        f"Final Test {metric} Comparison"
    )

    save_plot(
        f"{number:02d}_test_{metric}.png"
    )


# Figure 8 - Actual versus predicted

test_results = results[
    results["split"] == "test"
].copy()

daily_test = test_results.set_index(
    "target_date"
).asfreq("D")

plt.figure(figsize=(15, 6))

plt.plot(
    daily_test.index,
    daily_test["Actual"],
    color="black",
    label="Actual"
)

plt.plot(
    daily_test.index,
    daily_test["Random Forest"],
    alpha=0.75,
    label="Random Forest"
)

plt.plot(
    daily_test.index,
    daily_test["GARA-Net V2"],
    color="red",
    label="GARA-Net V2"
)

plt.ylabel("PM2.5")
plt.title("One-Day-Ahead Test Forecasts")
plt.legend()

save_plot("08_actual_vs_predicted.png")


# Figure 9 - Prediction scatter

plt.figure(figsize=(7, 7))

plt.scatter(
    test_results["Actual"],
    test_results["GARA-Net V2"],
    alpha=0.6
)

minimum = min(
    test_results["Actual"].min(),
    test_results["GARA-Net V2"].min()
)

maximum = max(
    test_results["Actual"].max(),
    test_results["GARA-Net V2"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "k--"
)

plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("GARA-Net V2 Prediction Scatter")

save_plot("09_prediction_scatter.png")


# Figure 10 - Residual distribution

plt.figure(figsize=(9, 5))

sns.histplot(
    test_results["Residual"],
    kde=True
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.title("GARA-Net V2 Residual Distribution")

save_plot("10_residual_distribution.png")


# Figure 11 - Residual time series

plt.figure(figsize=(13, 5))

plt.plot(
    daily_test.index,
    daily_test["Residual"]
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.title("Test Residual Time Series")

save_plot("11_residual_time_series.png")


# Figure 12 - Matched ablation

plt.figure(figsize=(13, 6))

sns.barplot(
    data=ablation,
    x="Variant",
    y="Natural_CV_RMSE"
)

plt.xticks(rotation=30, ha="right")
plt.title("Matched Natural Forecasting Ablation")

save_plot("12_natural_ablation.png")


# Figure 13 - Robustness ablation

plt.figure(figsize=(13, 6))

sns.barplot(
    data=ablation,
    x="Variant",
    y="Gap_CV_RMSE"
)

plt.xticks(rotation=30, ha="right")
plt.title("Matched Missing-Data Ablation")

save_plot("13_gap_ablation.png")


# Figure 14 - Controlled gap performance

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=stress_results,
    x="Gap_Days",
    y="RMSE",
    hue="Model",
    marker="o"
)

plt.title("Controlled Sensor Outage Stress Test")

save_plot("14_controlled_gap_robustness.png")


# Figures 15-17 - Subgroup performance

for number, group in enumerate(
    [
        "Origin_Status",
        "Reliability_Group",
        "Season"
    ],
    start=15
):

    subset = subgroup_tables[group]

    subset = subset[
        subset["Split"].eq("test")
        & subset["Model"].isin([
            "Persistence",
            "Ridge Regression",
            "Random Forest",
            "GARA-Net V1",
            "GARA-Net V2"
        ])
    ]

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=subset,
        x=group,
        y="RMSE",
        hue="Model"
    )

    plt.title(
        f"Test Performance by {group}"
    )

    save_plot(
        f"{number:02d}_{group}.png"
    )


# Figure 18 - Average weights

weight_summary.set_index(
    "split"
)[weight_columns].plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.title("Average Adaptive Gate Weights")

save_plot("18_average_weights.png")


# Figure 19 - Weight evolution

plt.figure(figsize=(14, 6))

for col in weight_columns:

    plt.plot(
        daily_test.index,
        daily_test[col],
        label=col
    )

plt.ylim(0, 1)
plt.title("Adaptive Expert Weight Evolution")
plt.legend()

save_plot("19_weight_evolution.png")


# Figure 20 - Absolute error distribution

error_rows = []

for name in comparison_models:

    error_rows.append(
        pd.DataFrame({
            "Model": name,
            "Absolute_Error": np.abs(
                test_results[name]
                - test_results["Actual"]
            )
        })
    )

error_frame = pd.concat(
    error_rows,
    ignore_index=True
)

plt.figure(figsize=(13, 6))

sns.boxplot(
    data=error_frame,
    x="Model",
    y="Absolute_Error"
)

plt.xticks(rotation=35, ha="right")
plt.title("Absolute Forecast Error Comparison")

save_plot("20_absolute_error_comparison.png")


# Figure 21 - Error cumulative distribution

plt.figure(figsize=(11, 6))

for name in [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V1",
    "GARA-Net V2"
]:

    errors = np.sort(
        np.abs(
            test_results[name]
            - test_results["Actual"]
        )
    )

    plt.step(
        errors,
        np.arange(1, len(errors) + 1)
        / len(errors),
        label=name
    )

plt.xlabel("Absolute Error")
plt.ylabel("Cumulative Probability")
plt.title("Forecast Error Cumulative Distribution")
plt.legend()

save_plot("21_error_ecdf.png")

# ============================================================
# 33. FINAL INTEGRITY CHECKS
# ============================================================

print("\n--- FINAL INTEGRITY CHECKS ---")

assert oof["Fold"].nunique() == 5

print("Five chronological expert folds: PASSED")

assert oof["split"].eq("train").all()

print("Training-only OOF data: PASSED")

assert aug_oof["split"].eq("train").all()

print("Training-only augmentation: PASSED")

assert results["target_date"].is_unique

print("Unique forecast targets: PASSED")

assert (
    results["target_date"]
    - results["date"]
).eq(pd.Timedelta(days=1)).all()

print("One-day forecasting horizon: PASSED")

assert len(test_results) == 230

print("Common test sample count: PASSED")

assert np.isfinite(
    test_results[
        comparison_models
    ].to_numpy(dtype=float)
).all()

print("Finite test forecasts: PASSED")

assert (
    v2_weights >= 0
).all()

print("Nonnegative expert weights: PASSED")

np.testing.assert_allclose(
    v2_weights.sum(axis=1),
    1.0,
    atol=1e-10
)

print("Normalized expert weights: PASSED")

reloaded = joblib.load(
    model_path
)

reload_frame = predict_experts(
    test,
    reloaded["Experts"]
)

reload_prediction, _ = (
    predict_selected_variant(
        reloaded["Meta_Model"],
        reloaded["Configuration"],
        reload_frame
    )
)

np.testing.assert_allclose(
    reload_prediction,
    test_results["GARA-Net V2"],
    rtol=1e-6,
    atol=1e-6
)

print("Saved model reproducibility: PASSED")

# ============================================================
# 34. FINAL OVERVIEW
# ============================================================

v2 = test_comparison.loc[
    test_comparison["Model"]
    == "GARA-Net V2"
].iloc[0]

rf = test_comparison.loc[
    test_comparison["Model"]
    == "Random Forest"
].iloc[0]

v1 = test_comparison.loc[
    test_comparison["Model"]
    == "GARA-Net V1"
].iloc[0]

baseline = test_comparison.loc[
    test_comparison["Model"]
    == "Persistence"
].iloc[0]

rank = (
    test_comparison.reset_index(drop=True)
    .index[
        test_comparison.reset_index(
            drop=True
        )["Model"].eq("GARA-Net V2")
    ][0] + 1
)

overview = {
    "Model": "GARA-Net V2",
    "Horizon_Days": 1,
    "Selected_Experts": ", ".join(
        final_meta["Experts"]
    ),
    "Selected_Expert_Set": (
        selected["Expert_Set"]
    ),
    "Error_Learner": (
        selected["Error_Learner"]
    ),
    "Residual_Learner": (
        selected["Residual_Learner"]
    ),
    "Augmentation_Weight": (
        selected["Augmentation_Weight"]
    ),
    "Gate_Temperature": (
        selected["Temperature"]
    ),
    "Alpha": selected["Alpha"],
    "Beta": selected["Beta"],
    "Natural_CV_RMSE": (
        selected["Natural_CV_RMSE"]
    ),
    "Gap_CV_RMSE": (
        selected["Gap_CV_RMSE"]
    ),
    "Selection_Score": (
        selected["Selection_Score"]
    ),
    "Natural_OOF_Samples": len(oof),
    "Augmented_OOF_Samples": len(aug_oof),
    "Test_Samples": len(test_results),
    "Test_MAE": v2["MAE"],
    "Test_RMSE": v2["RMSE"],
    "Test_R2": v2["R2"],
    "Test_MAPE": v2["MAPE"],
    "Test_MBE": v2["MBE"],
    "Test_Rank": int(rank),
    "RMSE_Reduction_vs_RF_Percent": (
        100 * (
            1 - v2["RMSE"] / rf["RMSE"]
        )
    ),
    "RMSE_Reduction_vs_V1_Percent": (
        100 * (
            1 - v2["RMSE"] / v1["RMSE"]
        )
    ),
    "RMSE_Reduction_vs_Persistence_Percent": (
        100 * (
            1 - v2["RMSE"] / baseline["RMSE"]
        )
    ),
    "Total_Runtime_Minutes": (
        (time.perf_counter() - START_TIME)
        / 60
    )
}

pd.DataFrame([overview]).to_csv(
    TABLES / "12_final_overview.csv",
    index=False
)

print("\n" + "=" * 75)
print("STAGE 09B COMPLETED SUCCESSFULLY")
print("=" * 75)

for key, value in overview.items():

    if isinstance(
        value, (float, np.floating)
    ):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

print("\n--- FINAL TEST LEADERBOARD ---")

print(
    test_comparison[[
        "Model",
        "Samples",
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
        "Forecast_Skill"
    ]].round(4).to_string(index=False)
)

print("\n--- MATCHED ABLATION ---")

print(
    ablation[[
        "Variant",
        "Natural_CV_RMSE",
        "Gap_CV_RMSE",
        "Selection_Score"
    ]].round(4).to_string(index=False)
)

print("\n--- CONTROLLED GAP RESULTS ---")

print(
    stress_results[
        stress_results["Model"].isin([
            "RF",
            "GARA-Net V2"
        ])
    ][[
        "Gap_Days",
        "Model",
        "Samples",
        "MAE",
        "RMSE"
    ]].round(4).to_string(index=False)
)

print("\n--- MODEL VERDICT ---")

if rank == 1:

    print(
        "GARA-Net V2 achieved the lowest "
        "RMSE among evaluated models."
    )

elif v2["RMSE"] < rf["RMSE"]:

    print(
        "GARA-Net V2 outperformed the original "
        "Random Forest, but another expert "
        "achieved lower RMSE."
    )

else:

    print(
        "GARA-Net V2 did not outperform "
        "the original Random Forest."
    )

print(
    "Statistical significance must be "
    "evaluated in Stage 10."
)

print("\nFigures generated:", figure_count)
print("Tables saved in:", TABLES)
print("Figures saved in:", FIGURES)
print("Model saved at:", model_path)

print("\nPrevious model results preserved.")
print("Original datasets unchanged.")
