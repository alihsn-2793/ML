
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 10D - ROBUSTNESS AND SENSITIVITY ANALYSIS
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from scipy.special import softmax
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

DATA = ROOT / "processed_data"
MODELS_DIR = ROOT / "models"

TABLES = ROOT / "tables" / "Robustness_Sensitivity"
FIGURES = ROOT / "figures" / "Robustness_Sensitivity"

STAT = ROOT / "tables" / "Statistical_Significance"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
REPETITIONS = 10
GAP_REPETITIONS = 20

GAP_LENGTHS = [1, 3, 7, 14, 30, 63]

NOISE_LEVELS = [0.01, 0.05, 0.10, 0.20]

WEATHER_MISSING_LEVELS = [
    0.10, 0.20, 0.30, 0.50
]

MODEL_NAMES = [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V2"
]

WEATHER = [
    "T2M", "RH2M", "WS10M", "WD10M",
    "PRECTOTCORR", "PS", "T2MDEW", "QV2M"
]

PM_LAGS = [1, 2, 3, 7, 14, 30]
PM_WINDOWS = [3, 7, 14, 30]

WEATHER_LAGS = [1, 3, 7]
WEATHER_WINDOWS = [3, 7]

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

RELIABILITY = [
    "pm25_missing_current",
    "gap_age_current",
    "observed_fraction_7",
    "observed_fraction_30",
    "weather_missing_fraction_current",
    "weather_missing_fraction_7"
]

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#DC2626"
}

plt.style.use("seaborn-v0_8-whitegrid")

print("=" * 85)
print("STAGE 10D - ROBUSTNESS AND SENSITIVITY ANALYSIS")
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
        bbox_inches="tight"
    )

    plt.close()

    print("Saved figure:", name)


def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    return {
        "Samples": len(actual),

        "MAE": np.mean(np.abs(error)),

        "RMSE": np.sqrt(np.mean(error ** 2)),

        "R2": (
            r2_score(actual, predicted)
            if len(actual) > 1
            and np.std(actual) > 0
            else np.nan
        ),

        "MBE": np.mean(error)
    }


def season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


# ============================================================
# 3. LOAD DATASETS
# ============================================================

processed = pd.read_csv(
    DATA / "Karachi_Preprocessed_Dataset.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

master = pd.read_csv(
    DATA / "Karachi_Master_Feature_Dataset.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

dataset = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv",
    parse_dates=["date", "target_date"]
).sort_values("date")

features = pd.read_csv(
    DATA / "Feature_Columns.csv"
)["Feature"].tolist()

dataset["split"] = (
    dataset["split"].astype(str).str.lower()
)

train = dataset[
    dataset["split"].eq("train")
].copy()

validation = dataset[
    dataset["split"].eq("validation")
].copy()

test = dataset[
    dataset["split"].eq("test")
].copy()

test = test.reset_index(drop=True)

assert len(train) == 1271
assert len(validation) == 304
assert len(test) == 230
assert len(features) == 107

assert processed.index.equals(master.index)

assert processed.index.equals(
    pd.date_range(
        processed.index.min(),
        processed.index.max(),
        freq="D"
    )
)

assert (
    test["target_date"] - test["date"]
).eq(pd.Timedelta(days=1)).all()

TRAIN_SD = float(train["target"].std())

original_pm = processed["pm25_observed"].copy()

original_features = master[features].copy()

test_dates = pd.DatetimeIndex(test["date"])

test_start = test_dates.min()

test_end = test_dates.max()

print("\nTraining samples:", len(train))
print("Validation samples:", len(validation))
print("Test samples:", len(test))
print("Training PM2.5 SD:", round(TRAIN_SD, 4))
print("Feature count:", len(features))


# ============================================================
# 4. LOAD FROZEN MODELS
# ============================================================

ridge = joblib.load(
    MODELS_DIR / "Ridge_H1_Model.joblib"
)

rf = joblib.load(
    MODELS_DIR / "Random_Forest_H1_Model.joblib"
)

gara = joblib.load(
    MODELS_DIR / "GARA_Net_V2_H1_Model.joblib"
)

lstm_scalers = joblib.load(
    MODELS_DIR / "LSTM_H1_Scalers.joblib"
)

lstm = tf.keras.models.load_model(
    MODELS_DIR / "LSTM_H1_Model.keras",
    compile=False
)

LSTM_FEATURES = lstm_scalers["features"]

LSTM_LENGTH = int(
    lstm_scalers["sequence_length"]
)

print("\nAll five forecasting systems loaded.")

print("LSTM sequence length:", LSTM_LENGTH)

print(
    "GARA-Net V2 experts:",
    gara["Meta_Model"]["Experts"]
)


# ============================================================
# 5. ORIGINAL CAUSAL GASI IMPUTATION
# ============================================================

def adaptive_imputation(series):

    output = np.full(len(series), np.nan)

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

            monthly_history[
                date.month
            ].append(value)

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
# 6. REBUILD PM2.5 FEATURES
# ============================================================

def rebuild_pm_features(observed, base):

    frame = base.copy()

    observed = observed.reindex(frame.index)

    pm = adaptive_imputation(observed)

    missing = observed.isna().astype(int)

    gap = np.zeros(len(frame), dtype=int)

    age = 0

    for i, value in enumerate(missing):

        age = age + 1 if value else 0
        gap[i] = age

    frame["pm25_current"] = pm

    for lag in PM_LAGS:

        frame[f"pm25_lag_{lag}"] = pm.shift(lag)

        frame[f"pm25_missing_lag_{lag}"] = (
            missing.shift(lag)
        )

    for window in PM_WINDOWS:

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


# ============================================================
# 7. RECONSTRUCT ORIGINAL WEATHER OBSERVATIONS
# ============================================================

raw_weather = processed[WEATHER].copy()

for column in WEATHER:

    missing = processed[
        f"{column}_missing"
    ].eq(1)

    raw_weather.loc[
        missing, column
    ] = np.nan


# ============================================================
# 8. CAUSAL SEASONAL WEATHER IMPUTATION
# ============================================================

def seasonal_imputation(series):

    history = []

    monthly = {
        month: [] for month in range(1, 13)
    }

    output = np.full(len(series), np.nan)

    for i, (date, value) in enumerate(
        series.items()
    ):

        if np.isfinite(value):

            output[i] = value

            history.append(value)

            monthly[date.month].append(value)

        elif history:

            values = monthly[date.month]

            output[i] = (
                np.median(values)
                if len(values) >= 5
                else np.median(history)
            )

    return pd.Series(
        output,
        index=series.index
    )


# ============================================================
# 9. REBUILD WEATHER FEATURES
# ============================================================

def rebuild_weather_features(observed, base):

    frame = base.copy()

    weather = pd.DataFrame(
        index=observed.index
    )

    for column in WEATHER:

        original = observed[column].copy()

        if column == "WD10M":

            # Circular wind direction imputation
            # Identical to Stage 3 preprocessing

            radians = np.deg2rad(original)

            sin_values = pd.Series(
                np.sin(radians),
                index=observed.index
            )

            cos_values = pd.Series(
                np.cos(radians),
                index=observed.index
            )

            sin_filled = seasonal_imputation(
                sin_values
            )

            cos_filled = seasonal_imputation(
                cos_values
            )

            filled = (
                np.rad2deg(
                    np.arctan2(
                        sin_filled,
                        cos_filled
                    )
                ) + 360
            ) % 360

            weather[column] = original.where(
                original.notna(),
                filled
            )

        else:

            weather[column] = seasonal_imputation(
                original
            )

    weather_features = weather.drop(
        columns="WD10M"
    ).copy()

    radians = np.deg2rad(
        weather["WD10M"]
    )

    weather_features["wind_sin"] = np.sin(
        radians
    )

    weather_features["wind_cos"] = np.cos(
        radians
    )

    for column in weather_features.columns:

        series = weather_features[column]

        frame[f"{column}_current"] = series

        for lag in WEATHER_LAGS:

            frame[f"{column}_lag_{lag}"] = (
                series.shift(lag)
            )

        for window in WEATHER_WINDOWS:

            frame[
                f"{column}_roll_mean_{window}"
            ] = series.rolling(
                window,
                min_periods=window
            ).mean()

    frame["dew_point_depression"] = (
        weather["T2M"] - weather["T2MDEW"]
    )

    frame["pressure_change_1"] = (
        weather["PS"].diff()
    )

    frame["temperature_change_1"] = (
        weather["T2M"].diff()
    )

    frame["humidity_change_1"] = (
        weather["RH2M"].diff()
    )

    frame["rainfall_sum_7"] = (
        weather["PRECTOTCORR"].rolling(7).sum()
    )

    fraction = observed.isna().mean(axis=1)

    frame["weather_missing_fraction_current"] = (
        fraction
    )

    frame["weather_missing_fraction_7"] = (
        fraction.rolling(7).mean()
    )

    return frame


# ============================================================
# 10. GARA-NET V2 INFERENCE
# ============================================================

def predict_gara(frame):

    meta = gara["Meta_Model"]
    config = gara["Configuration"]

    expert_frame = frame.copy()

    expert_frame["Persistence"] = (
        frame["pm25_current"]
    )

    required_experts = set(
        meta["Experts"]
    ) | {"RF"}

    for name in required_experts:

        if name == "Persistence":
            continue

        expert = gara["Experts"][name]

        expert_frame[name] = (
            expert["Model"].predict(
                frame[expert["Features"]]
            )
        )

    cols = CONTEXT.copy()

    if meta["Use_Reliability"]:

        cols += RELIABILITY

    Z = expert_frame[cols].copy()

    if meta["Use_Reliability"]:

        Z["gap_age_current"] = np.log1p(
            Z["gap_age_current"]
        )

    experts = meta["Experts"]

    Z["Expert_Disagreement"] = (
        expert_frame[experts].std(
            axis=1,
            ddof=0
        )
    )

    Z["Expert_Mean"] = (
        expert_frame[experts].mean(axis=1)
    )

    Z["RF_Forecast"] = expert_frame["RF"]

    Z["RF_Persistence_Difference"] = (
        expert_frame["RF"]
        - expert_frame["Persistence"]
    )

    log_errors = np.column_stack([

        meta["Error_Models"][name].predict(Z)

        for name in experts
    ])

    log_errors = np.maximum(
        log_errors, 0
    )

    residual = meta[
        "Residual_Model"
    ].predict(Z)

    residual = np.clip(
        residual,

        -meta["Residual_Limit"],

        meta["Residual_Limit"]
    )

    P = expert_frame[experts].to_numpy()

    gate = config["Gate"]

    if gate == "Error_Aware":

        weights = softmax(

            -log_errors
            / float(config["Temperature"]),

            axis=1
        )

    elif gate == "Static":

        weights = np.tile(
            meta["Static_Weights"],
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

    alpha = float(config["Alpha"])

    beta = float(config["Beta"])

    prediction = (

        (1 - alpha) * expert_frame["RF"].to_numpy()

        + alpha * ensemble

        + beta * residual
    )

    return np.maximum(prediction, 0)


# ============================================================
# 11. LSTM INFERENCE
# ============================================================

def predict_lstm(full_frame, dates):

    sequences = []

    for date in dates:

        window = pd.date_range(
            end=date,
            periods=LSTM_LENGTH,
            freq="D"
        )

        sequence = full_frame.loc[
            window,
            LSTM_FEATURES
        ].to_numpy(dtype=float)

        sequences.append(sequence)

    X = np.asarray(sequences)

    assert np.isfinite(X).all()

    n, length, dimension = X.shape

    scaled = lstm_scalers[
        "x_scaler"
    ].transform(
        X.reshape(-1, dimension)
    ).reshape(n, length, dimension)

    output = lstm.predict(
        scaled,
        batch_size=128,
        verbose=0
    )

    prediction = lstm_scalers[
        "y_scaler"
    ].inverse_transform(
        output.reshape(-1, 1)
    ).ravel()

    return np.maximum(prediction, 0)


# ============================================================
# 12. COMMON MODEL INFERENCE
# ============================================================

def predict_all(full_frame, dates):

    dates = pd.DatetimeIndex(dates)

    X = full_frame.loc[
        dates, features
    ]

    assert np.isfinite(
        X.to_numpy(dtype=float)
    ).all()

    predictions = {

        "Persistence":
            X["pm25_current"].to_numpy(),

        "Ridge Regression":
            np.maximum(
                ridge["model"].predict(
                    X[ridge["feature_columns"]]
                ),
                0
            ),

        "Random Forest":
            np.maximum(
                rf["model"].predict(
                    X[rf["feature_columns"]]
                ),
                0
            ),

        "LSTM":
            predict_lstm(
                full_frame, dates
            ),

        "GARA-Net V2":
            predict_gara(X)
    }

    result = pd.DataFrame(
        predictions,
        index=dates
    )

    assert np.isfinite(
        result.to_numpy()
    ).all()

    return result


# ============================================================
# 13. CLEAN REPRODUCTION CHECK
# ============================================================

print("\n--- CLEAN FEATURE REPRODUCTION ---")

clean_pm_features = rebuild_pm_features(
    original_pm,
    original_features
)

clean_reconstructed = rebuild_weather_features(
    raw_weather,
    clean_pm_features
)

ready_dates = pd.DatetimeIndex(
    dataset["date"]
)

reconstruction_error = (

    clean_reconstructed.loc[
        ready_dates, features
    ]

    - original_features.loc[
        ready_dates, features
    ]
).abs().max()

reconstruction_table = (
    reconstruction_error.rename(
        "Maximum_Absolute_Difference"
    )
    .rename_axis("Feature")
    .reset_index()
)

save_table(
    reconstruction_table,
    "01_feature_reconstruction_check.csv"
)

np.testing.assert_allclose(

    clean_reconstructed.loc[
        ready_dates, features
    ].to_numpy(),

    original_features.loc[
        ready_dates, features
    ].to_numpy(),

    rtol=1e-5,
    atol=1e-5,

    err_msg=(
        "Clean feature reconstruction differs "
        "from Stage 4. Stop before stress testing."
    )
)

print("Clean feature reconstruction: PASSED")

clean_predictions = predict_all(
    original_features,
    test_dates
)

saved = pd.read_csv(
    STAT / "01_aligned_test_predictions.csv",
    parse_dates=["date", "target_date"]
).set_index("date")

saved = saved.loc[test_dates]

np.testing.assert_allclose(
    saved["Actual"].to_numpy(),
    test["target"].to_numpy(),
    atol=1e-6
)

reproduction_rows = []

for model in MODEL_NAMES:

    difference = np.abs(

        clean_predictions[model].to_numpy()

        - saved[model].to_numpy()
    )

    maximum_difference = difference.max()

    reproduction_rows.append({

        "Model": model,

        "Maximum_Absolute_Difference":
            maximum_difference,

        "Mean_Absolute_Difference":
            difference.mean(),

        "Status":
            "PASS"
            if maximum_difference <= 0.01
            else "FAIL"
    })

reproduction = pd.DataFrame(
    reproduction_rows
)

save_table(
    reproduction,
    "02_prediction_reproduction_check.csv"
)

print(
    reproduction.round(6)
    .to_string(index=False)
)

assert reproduction["Status"].eq("PASS").all(), (
    "Saved predictions could not be reproduced. "
    "Resolve differences before continuing."
)

actual_lookup = test.set_index(
    "date"
)["target"]

print("\nAll clean predictions reproduced.")


# ============================================================
# 14. EXPERIMENT RESULT STORAGE
# ============================================================

daily_frames = []

experiment_log = []


def record_experiment(
    experiment,
    level,
    repetition,
    dates,
    disturbed_features,
    details=""
):

    dates = pd.DatetimeIndex(dates)

    predictions = predict_all(
        disturbed_features,
        dates
    )

    actual = actual_lookup.loc[
        dates
    ].to_numpy()

    for model in MODEL_NAMES:

        clean = clean_predictions.loc[
            dates, model
        ].to_numpy()

        disturbed = predictions[
            model
        ].to_numpy()

        daily_frames.append(
            pd.DataFrame({

                "Experiment": experiment,

                "Level": str(level),

                "Repetition": repetition,

                "Model": model,

                "Date": dates,

                "Actual": actual,

                "Clean_Prediction": clean,

                "Disturbed_Prediction": disturbed,

                "Clean_Squared_Error":
                    (clean - actual) ** 2,

                "Disturbed_Squared_Error":
                    (disturbed - actual) ** 2,

                "Clean_Absolute_Error":
                    np.abs(clean - actual),

                "Disturbed_Absolute_Error":
                    np.abs(disturbed - actual)
            })
        )

    experiment_log.append({

        "Experiment": experiment,

        "Level": str(level),

        "Repetition": repetition,

        "Forecast_Origins": len(dates),

        "Details": details
    })


# ============================================================
# 15. BASELINE PERFORMANCE
# ============================================================

baseline_rows = []

for model in MODEL_NAMES:

    baseline_rows.append({

        "Model": model,

        **metrics(
            test["target"],
            clean_predictions[model]
        )
    })

baseline = pd.DataFrame(baseline_rows)

save_table(
    baseline,
    "03_clean_baseline_performance.csv"
)

print("\n--- CLEAN TEST PERFORMANCE ---")

print(
    baseline.round(4)
    .to_string(index=False)
)


# ============================================================
# 16. CONTROLLED CONSECUTIVE PM2.5 GAPS
# ============================================================
#
# Select naturally complete historical windows.
# Remove observations ending at the forecast origin.
# Preserve the actual next-day target.
#
# Each selected origin receives its own independent
# simulated gap.
# ============================================================

print("\n--- EXPERIMENT A: CONSECUTIVE GAPS ---")

gap_coverage = []

for length in GAP_LENGTHS:

    candidates = []

    for date in test_dates:

        window = pd.date_range(
            end=date,
            periods=length,
            freq="D"
        )

        previous = (
            window.min() - pd.Timedelta(days=1)
        )

        if previous not in original_pm.index:
            continue

        if window.min() < test_start:
            continue

        if pd.isna(original_pm.loc[previous]):
            continue

        if original_pm.loc[window].notna().all():

            candidates.append(date)

    rng = np.random.default_rng(
        SEED + length
    )

    count = min(
        GAP_REPETITIONS,
        len(candidates)
    )

    gap_coverage.append({

        "Gap_Length": length,

        "Eligible_Origins": len(candidates),

        "Selected_Origins": count
    })

    if count == 0:

        print(
            f"Gap {length}: no eligible origins"
        )

        continue

    selected = pd.DatetimeIndex(
        rng.choice(
            candidates,
            size=count,
            replace=False
        )
    ).sort_values()

    for rep, date in enumerate(
        selected,
        start=1
    ):

        observed = original_pm.copy()

        window = pd.date_range(
            end=date,
            periods=length,
            freq="D"
        )

        observed.loc[window] = np.nan

        disturbed = rebuild_pm_features(
            observed,
            original_features
        )

        record_experiment(

            "PM_Gap",

            length,

            rep,

            [date],

            disturbed,

            details=f"{length}-day consecutive gap"
        )

    print(
        f"Gap {length:2d} days: "
        f"{count} origins completed"
    )

save_table(
    pd.DataFrame(gap_coverage),
    "04_gap_experiment_coverage.csv"
)


# ============================================================
# 17. PM2.5 MEASUREMENT NOISE
# ============================================================
#
# Add zero-mean Gaussian noise to observed test-period
# inputs, not to the forecasting labels.
#
# Noise SD = selected fraction of training PM2.5 SD.
# ============================================================

print("\n--- EXPERIMENT B: MEASUREMENT NOISE ---")

noise_eligible = (

    (original_pm.index >= test_start)

    & (original_pm.index <= test_end)

    & original_pm.notna().to_numpy()
)

noise_dates = original_pm.index[
    noise_eligible
]

for rep in range(1, REPETITIONS + 1):

    rng = np.random.default_rng(
        SEED + 1000 + rep
    )

    standard_noise = rng.normal(
        0, 1, len(noise_dates)
    )

    for level in NOISE_LEVELS:

        observed = original_pm.copy()

        observed.loc[noise_dates] = np.maximum(

            observed.loc[noise_dates].to_numpy()

            + standard_noise * TRAIN_SD * level,

            0
        )

        disturbed = rebuild_pm_features(
            observed,
            original_features
        )

        record_experiment(

            "PM_Noise",

            int(level * 100),

            rep,

            test_dates,

            disturbed,

            details=(
                f"Gaussian SD="
                f"{TRAIN_SD * level:.4f}"
            )
        )

    print(
        f"Noise repetition "
        f"{rep}/{REPETITIONS} completed"
    )


# ============================================================
# 18. WEATHER MISSINGNESS
# ============================================================
#
# Randomly remove genuinely observed weather cells.
# Missingness masks are nested across severity levels.
# ============================================================

print("\n--- EXPERIMENT C: WEATHER MISSINGNESS ---")

weather_period = (

    (raw_weather.index >= test_start)

    & (raw_weather.index <= test_end)
)

eligible_weather = (

    raw_weather.notna().to_numpy()

    & weather_period[:, None]
)

eligible_cells = np.flatnonzero(
    eligible_weather.ravel()
)

for rep in range(1, REPETITIONS + 1):

    rng = np.random.default_rng(
        SEED + 2000 + rep
    )

    shuffled = rng.permutation(
        eligible_cells
    )

    for level in WEATHER_MISSING_LEVELS:

        count = int(
            round(level * len(shuffled))
        )

        values = raw_weather.to_numpy(
            dtype=float,
            copy=True
        )

        values.flat[
            shuffled[:count]
        ] = np.nan

        disturbed_weather = pd.DataFrame(

            values,

            index=raw_weather.index,

            columns=WEATHER
        )

        disturbed = rebuild_weather_features(
            disturbed_weather,
            original_features
        )

        record_experiment(

            "Weather_Missing",

            int(level * 100),

            rep,

            test_dates,

            disturbed,

            details=f"{count} additional missing cells"
        )

    print(
        f"Weather repetition "
        f"{rep}/{REPETITIONS} completed"
    )


# ============================================================
# 19. COMBINED DISTURBANCES
# ============================================================
#
# Moderate: 10% PM missing + noise SD 5% of train SD
# Severe:   30% PM missing + noise SD 20% of train SD
#
# Missingness is randomly introduced among genuinely
# observed test-period PM2.5 inputs.
# ============================================================

print("\n--- EXPERIMENT D: COMBINED DISTURBANCES ---")

combined_configs = [

    ("Moderate", 0.10, 0.05),

    ("Severe", 0.30, 0.20)
]

for rep in range(1, REPETITIONS + 1):

    rng = np.random.default_rng(
        SEED + 3000 + rep
    )

    permutation = rng.permutation(
        len(noise_dates)
    )

    standard_noise = rng.normal(
        0, 1, len(noise_dates)
    )

    for label, missing_rate, noise_level in (
        combined_configs
    ):

        observed = original_pm.copy()

        observed.loc[noise_dates] = np.maximum(

            observed.loc[noise_dates].to_numpy()

            + standard_noise * TRAIN_SD * noise_level,

            0
        )

        count = int(
            round(missing_rate * len(noise_dates))
        )

        missing_dates = noise_dates[
            permutation[:count]
        ]

        observed.loc[missing_dates] = np.nan

        disturbed = rebuild_pm_features(
            observed,
            original_features
        )

        record_experiment(

            "Combined",

            label,

            rep,

            test_dates,

            disturbed,

            details=(
                f"Missing={missing_rate:.0%}; "
                f"Noise={noise_level:.0%}"
            )
        )

    print(
        f"Combined repetition "
        f"{rep}/{REPETITIONS} completed"
    )


# ============================================================
# 20. SAVE ALL STRESS-TEST PREDICTIONS
# ============================================================

daily = pd.concat(
    daily_frames,
    ignore_index=True
)

experiment_log = pd.DataFrame(
    experiment_log
)

save_table(
    daily,
    "05_all_stress_predictions.csv"
)

save_table(
    experiment_log,
    "06_experiment_log.csv"
)


# ============================================================
# 21. POOLED ROBUSTNESS METRICS
# ============================================================
#
# For gap experiments, pool the selected forecast origins.
# For repeated experiments, pool predictions across the
# fixed dates and simulated repetitions.
# ============================================================

summary_rows = []

group_columns = [
    "Experiment", "Level", "Model"
]

for keys, group in daily.groupby(
    group_columns,
    sort=False
):

    experiment, level, model = keys

    clean = metrics(
        group["Actual"],
        group["Clean_Prediction"]
    )

    disturbed = metrics(
        group["Actual"],
        group["Disturbed_Prediction"]
    )

    clean_rmse = clean["RMSE"]

    disturbed_rmse = disturbed["RMSE"]

    summary_rows.append({

        "Experiment": experiment,

        "Level": level,

        "Model": model,

        "Samples": len(group),

        "Unique_Origins":
            group["Date"].nunique(),

        "Repetitions":
            group["Repetition"].nunique(),

        "Clean_RMSE": clean_rmse,

        "Disturbed_RMSE": disturbed_rmse,

        "Clean_MAE": clean["MAE"],

        "Disturbed_MAE": disturbed["MAE"],

        "Clean_R2": clean["R2"],

        "Disturbed_R2": disturbed["R2"],

        "RMSE_Degradation_Percent": (
            100 * (disturbed_rmse - clean_rmse)
            / clean_rmse
            if clean_rmse > 0 else np.nan
        ),

        "Robustness_Ratio": (
            disturbed_rmse / clean_rmse
            if clean_rmse > 0 else np.nan
        )
    })

summary = pd.DataFrame(summary_rows)

summary["Disturbed_RMSE_Rank"] = (

    summary.groupby([
        "Experiment", "Level"
    ])["Disturbed_RMSE"]

    .rank(method="min")

    .astype(int)
)

save_table(
    summary,
    "07_complete_robustness_summary.csv"
)


# ============================================================
# 22. REPEATED-EXPERIMENT VARIABILITY
# ============================================================

repeat_rows = []

repeated = daily[
    daily["Experiment"].ne("PM_Gap")
]

for keys, group in repeated.groupby([

    "Experiment",

    "Level",

    "Model",

    "Repetition"
]):

    experiment, level, model, rep = keys

    repeat_rows.append({

        "Experiment": experiment,

        "Level": level,

        "Model": model,

        "Repetition": rep,

        **metrics(
            group["Actual"],
            group["Disturbed_Prediction"]
        )
    })

repeat_metrics = pd.DataFrame(
    repeat_rows
)

repeat_summary = (

    repeat_metrics.groupby([

        "Experiment",

        "Level",

        "Model"

    ], as_index=False)

    .agg(

        Mean_RMSE=("RMSE", "mean"),

        SD_RMSE=("RMSE", "std"),

        Minimum_RMSE=("RMSE", "min"),

        Maximum_RMSE=("RMSE", "max"),

        Mean_MAE=("MAE", "mean"),

        SD_MAE=("MAE", "std"),

        Repetitions=("RMSE", "size")
    )
)

save_table(
    repeat_metrics,
    "08_repetition_metrics.csv"
)

save_table(
    repeat_summary,
    "09_repetition_variability.csv"
)


# ============================================================
# 23. NATURAL SEASONAL AND RELIABILITY ANALYSIS
# ============================================================

natural = test[[
    "date", "target_date", "target"
]].copy()

natural["Season"] = (
    natural["target_date"].dt.month.map(season)
)

natural["Origin_Status"] = np.where(

    original_pm.loc[
        test_dates
    ].notna().to_numpy(),

    "Observed",

    "Imputed"
)

natural["Observed_Fraction_7"] = (
    original_features.loc[
        test_dates,
        "observed_fraction_7"
    ].to_numpy()
)

natural["Reliability_Group"] = np.where(

    natural["Observed_Fraction_7"] >= 0.999999,

    "Complete_7_Days",

    np.where(

        natural["Observed_Fraction_7"] >= 0.70,

        "Partial_7_Days",

        "Low_Reliability"
    )
)

for model in MODEL_NAMES:

    natural[model] = (
        clean_predictions[model].to_numpy()
    )

natural_rows = []

for grouping in [

    "Season",

    "Origin_Status",

    "Reliability_Group"
]:

    for group_name, group in natural.groupby(
        grouping
    ):

        for model in MODEL_NAMES:

            natural_rows.append({

                "Grouping": grouping,

                "Group": group_name,

                "Model": model,

                **metrics(
                    group["target"],
                    group[model]
                )
            })

natural_summary = pd.DataFrame(
    natural_rows
)

save_table(
    natural,
    "10_natural_condition_predictions.csv"
)

save_table(
    natural_summary,
    "11_natural_condition_performance.csv"
)


# ============================================================
# 24. GARA-NET V2 VS RANDOM FOREST
# ============================================================

gara_summary = summary[
    summary["Model"].eq("GARA-Net V2")
].copy()

rf_summary = summary[
    summary["Model"].eq("Random Forest")
].copy()

comparison = gara_summary.merge(

    rf_summary,

    on=["Experiment", "Level"],

    suffixes=("_GARA", "_RF"),

    validate="one_to_one"
)

comparison["GARA_RMSE_Advantage_Percent"] = (

    100 * (

        comparison["Disturbed_RMSE_RF"]

        - comparison["Disturbed_RMSE_GARA"]

    ) / comparison["Disturbed_RMSE_RF"]
)

comparison["GARA_Lower_Degradation"] = (

    comparison["RMSE_Degradation_Percent_GARA"]

    < comparison["RMSE_Degradation_Percent_RF"]
)

comparison["Lower_Disturbed_RMSE_Model"] = (

    np.select([

        comparison[
            "GARA_RMSE_Advantage_Percent"
        ] > 1e-8,

        comparison[
            "GARA_RMSE_Advantage_Percent"
        ] < -1e-8

    ], [

        "GARA-Net V2",

        "Random Forest"

    ], default="Tie")
)

save_table(
    comparison,
    "12_GARA_vs_RF_robustness.csv"
)


# ============================================================
# 25. OVERALL ROBUSTNESS RANKING
# ============================================================

summary["Scenario_Winner"] = (

    summary["Disturbed_RMSE_Rank"].eq(1)
)

ranking = (

    summary.groupby(
        "Model",
        as_index=False
    )

    .agg(

        Scenarios=("Level", "size"),

        Scenario_Wins=("Scenario_Winner", "sum"),

        Mean_Rank=("Disturbed_RMSE_Rank", "mean"),

        Mean_Degradation=(
            "RMSE_Degradation_Percent",
            "mean"
        ),

        Median_Degradation=(
            "RMSE_Degradation_Percent",
            "median"
        ),

        Worst_Degradation=(
            "RMSE_Degradation_Percent",
            "max"
        )
    )

    .sort_values("Mean_Rank")
)

save_table(
    ranking,
    "13_overall_robustness_ranking.csv"
)


# ============================================================
# 26. FIGURES - CLEAN VS DISTURBED PERFORMANCE
# ============================================================

experiment_labels = {

    "PM_Gap":
        "Consecutive PM2.5 Gaps",

    "PM_Noise":
        "PM2.5 Measurement Noise",

    "Weather_Missing":
        "Missing Weather Information",

    "Combined":
        "Combined Disturbances"
}

for experiment, label in (
    experiment_labels.items()
):

    subset = summary[
        summary["Experiment"].eq(experiment)
    ].copy()

    if subset.empty:
        continue

    if experiment == "Combined":

        levels = ["Moderate", "Severe"]

    else:

        levels = sorted(

            subset["Level"].unique(),

            key=float
        )

    x = np.arange(len(levels))

    # Disturbed RMSE

    plt.figure(figsize=(11, 6))

    for model in MODEL_NAMES:

        group = subset[
            subset["Model"].eq(model)
        ].set_index("Level").reindex(levels)

        plt.plot(

            x,

            group["Disturbed_RMSE"],

            marker="o",

            linewidth=2,

            color=COLORS[model],

            label=model
        )

    plt.xticks(x, levels)

    plt.xlabel("Disturbance Severity")

    plt.ylabel("Disturbed RMSE")

    plt.title(label + ": Forecasting Performance")

    plt.legend()

    save_figure(
        f"01_{experiment}_RMSE.png"
    )

    # Relative degradation

    plt.figure(figsize=(11, 6))

    for model in MODEL_NAMES:

        group = subset[
            subset["Model"].eq(model)
        ].set_index("Level").reindex(levels)

        plt.plot(

            x,

            group["RMSE_Degradation_Percent"],

            marker="o",

            linewidth=2,

            color=COLORS[model],

            label=model
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xticks(x, levels)

    plt.xlabel("Disturbance Severity")

    plt.ylabel("RMSE Degradation (%)")

    plt.title(label + ": Relative Robustness")

    plt.legend()

    save_figure(
        f"02_{experiment}_degradation.png"
    )


# ============================================================
# 27. FIGURES - NATURAL DISTRIBUTION SHIFT
# ============================================================

for grouping in [

    "Season",

    "Origin_Status",

    "Reliability_Group"
]:

    subset = natural_summary[
        natural_summary["Grouping"].eq(grouping)
    ]

    matrix = subset.pivot(

        index="Group",

        columns="Model",

        values="RMSE"
    ).reindex(columns=MODEL_NAMES)

    if grouping == "Season":

        order = [

            "Winter", "Spring",

            "Summer", "Autumn"
        ]

        matrix = matrix.reindex([

            name for name in order

            if name in matrix.index
        ])

    ax = matrix.plot(

        kind="bar",

        figsize=(12, 6),

        color=[
            COLORS[m] for m in MODEL_NAMES
        ]
    )

    ax.set_ylabel("RMSE")

    ax.set_xlabel(grouping.replace("_", " "))

    ax.set_title(

        "Natural Condition Performance: "

        + grouping.replace("_", " ")
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    save_figure(
        f"03_{grouping}_performance.png"
    )


# ============================================================
# 28. ROBUSTNESS HEATMAP
# ============================================================

heatmap_data = summary.copy()

heatmap_data["Scenario"] = (

    heatmap_data["Experiment"]

    + ":"

    + heatmap_data["Level"]
)

matrix = heatmap_data.pivot(

    index="Model",

    columns="Scenario",

    values="RMSE_Degradation_Percent"

).reindex(MODEL_NAMES)

values = matrix.to_numpy()

plt.figure(figsize=(17, 6))

plt.imshow(

    values,

    aspect="auto",

    cmap="RdYlGn_r"
)

plt.colorbar(
    label="RMSE Degradation (%)"
)

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        plt.text(

            j, i,

            f"{values[i, j]:.1f}",

            ha="center",

            va="center",

            fontsize=8
        )

plt.yticks(

    range(len(MODEL_NAMES)),

    MODEL_NAMES
)

plt.xticks(

    range(len(matrix.columns)),

    matrix.columns,

    rotation=55,

    ha="right"
)

plt.title(
    "Robustness Degradation Across All Scenarios"
)

save_figure("04_robustness_heatmap.png")


# ============================================================
# 29. GARA-NET V2 VS RF ROBUSTNESS ADVANTAGE
# ============================================================

labels = (

    comparison["Experiment"]

    + ":"

    + comparison["Level"]
)

advantage = comparison[
    "GARA_RMSE_Advantage_Percent"
]

plt.figure(figsize=(11, 9))

plt.barh(

    labels,

    advantage,

    color=np.where(

        advantage >= 0,

        "#059669",

        "#DC2626"
    )
)

plt.axvline(
    0,
    color="black"
)

plt.xlabel(
    "GARA-Net V2 RMSE Advantage over RF (%)"
)

plt.title(
    "Proposed Model Robustness Advantage"
)

save_figure("05_GARA_vs_RF_advantage.png")


# ============================================================
# 30. OVERALL ROBUSTNESS RANKING FIGURE
# ============================================================

plt.figure(figsize=(10, 6))

bars = plt.bar(

    ranking["Model"],

    ranking["Mean_Rank"],

    color=[

        COLORS[m]

        for m in ranking["Model"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

plt.xticks(rotation=15)

plt.ylabel("Mean Scenario Rank")

plt.title(
    "Overall Robustness Ranking - Lower is Better"
)

plt.ylim(0, 6)

save_figure("06_overall_robustness_ranking.png")


# ============================================================
# 31. INTEGRITY CHECKS
# ============================================================

checks = []


def check(name, condition):

    checks.append({

        "Check": name,

        "Status":
            "PASS" if condition else "FAIL"
    })


check(

    "Original training sample count",

    len(train) == 1271
)

check(

    "Original test sample count",

    len(test) == 230
)

check(

    "Clean predictions reproduced",

    reproduction["Status"].eq("PASS").all()
)

check(

    "All disturbed predictions finite",

    np.isfinite(
        daily["Disturbed_Prediction"]
    ).all()
)

check(

    "All evaluated origins belong to test set",

    daily["Date"].isin(test_dates).all()
)

expected_actual = daily["Date"].map(
    actual_lookup
)

check(

    "Actual forecasting targets unchanged",

    np.allclose(
        daily["Actual"],
        expected_actual
    )
)

counts = daily.groupby([

    "Experiment",

    "Level",

    "Repetition",

    "Date"

])["Model"].nunique()

check(

    "All five models receive identical evaluation origins",

    counts.eq(5).all()
)

check(

    "No duplicate model predictions per scenario",

    not daily.duplicated([

        "Experiment",

        "Level",

        "Repetition",

        "Date",

        "Model"

    ]).any()
)

check(

    "Nonnegative squared errors",

    daily[[
        "Clean_Squared_Error",
        "Disturbed_Squared_Error"
    ]].ge(0).all().all()
)

check(

    "All repeated scenarios completed",

    repeat_summary["Repetitions"]
    .eq(REPETITIONS).all()
)

check(

    "Natural seasonal evaluation includes all test origins",

    natural["date"].nunique() == 230
)

check(

    "GARA and RF scenario counts matched",

    len(gara_summary) == len(rf_summary)
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "14_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all()


# ============================================================
# 32. FINAL TERMINAL RESULTS
# ============================================================

columns = [

    "Level",

    "Model",

    "Unique_Origins",

    "Clean_RMSE",

    "Disturbed_RMSE",

    "RMSE_Degradation_Percent",

    "Disturbed_RMSE_Rank"
]

for experiment, label in (
    experiment_labels.items()
):

    print("\n" + "=" * 85)

    print(label.upper())

    print("=" * 85)

    subset = summary[
        summary["Experiment"].eq(experiment)
    ]

    print(

        subset[columns]

        .round(4)

        .to_string(index=False)
    )

print("\n--- NATURAL CONDITION PERFORMANCE ---")

print(

    natural_summary.round(4)

    .to_string(index=False)
)

print("\n--- GARA-NET V2 VS RANDOM FOREST ---")

print(

    comparison[[

        "Experiment",

        "Level",

        "Disturbed_RMSE_GARA",

        "Disturbed_RMSE_RF",

        "GARA_RMSE_Advantage_Percent",

        "Lower_Disturbed_RMSE_Model"

    ]].round(4).to_string(index=False)
)

print("\n--- OVERALL ROBUSTNESS RANKING ---")

print(

    ranking.round(4)

    .to_string(index=False)
)


# ============================================================
# 33. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{

    "Forecast_Horizon_Days": 1,

    "Models": len(MODEL_NAMES),

    "Test_Samples": len(test),

    "Completed_Stress_Experiments":
        len(experiment_log),

    "Completed_Stress_Scenarios":
        summary.groupby([
            "Experiment", "Level"
        ]).ngroups,

    "Total_Model_Predictions": len(daily),

    "Noise_Repetitions": REPETITIONS,

    "Weather_Repetitions": REPETITIONS,

    "Combined_Repetitions": REPETITIONS,

    "GARA_Lower_RMSE_Than_RF_Scenarios":

        int(comparison[
            "Lower_Disturbed_RMSE_Model"
        ].eq("GARA-Net V2").sum()),

    "RF_Lower_RMSE_Than_GARA_Scenarios":

        int(comparison[
            "Lower_Disturbed_RMSE_Model"
        ].eq("Random Forest").sum()),

    "Best_Mean_Rank_Model":
        ranking.iloc[0]["Model"],

    "Integrity_Checks_Passed":

        int(integrity[
            "Status"
        ].eq("PASS").sum()),

    "Models_Retrained": False,

    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "15_final_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 10D COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print("\nRuntime:", round(runtime, 2), "seconds")

print("Tables saved to:", TABLES)

print("Figures saved to:", FIGURES)

print("\nSCIENTIFIC NOTES:")

print(
    "1. All disturbances were applied to inputs, "
    "not forecasting targets."
)

print(
    "2. Models and scalers remained frozen."
)

print(
    "3. Clean and disturbed errors were "
    "compared on matched forecast origins."
)

print(
    "4. Negative degradation is possible "
    "under simulated disturbances."
)

print(
    "5. Long-gap experiments may have "
    "limited eligible origins."
)

print(
    "6. Gap lengths may use different "
    "sets of forecast origins."
)

print(
    "7. Repetitions and scenarios are not "
    "independent real-world test datasets."
)

print(
    "8. Seasonal and natural missingness "
    "results are descriptive subgroup analyses."
)

print(
    "9. No original datasets or models "
    "have been modified."
)
