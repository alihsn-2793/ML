
# ============================================================
# KARACHI AIR QUALITY FORECASTING
# STAGE 08 - LONG SHORT-TERM MEMORY (LSTM)
# FORECAST HORIZON: 1 DAY
# ============================================================

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import time
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import joblib

from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
HORIZON = 1
MODEL_NAME = "LSTM"

MAX_EPOCHS = 100
PATIENCE = 10

SEQUENCE_LENGTHS = [7, 14, 30]
MAX_SEQUENCE = max(SEQUENCE_LENGTHS)

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
)

OUTPUT = ROOT / "Karachi_CEP_Results"

DATA_DIR = OUTPUT / "processed_data"
FIG_DIR = OUTPUT / "figures" / "LSTM"
TABLE_DIR = OUTPUT / "tables" / "LSTM"
MODEL_DIR = OUTPUT / "models"
PRED_DIR = OUTPUT / "predictions"

for folder in [
    FIG_DIR, TABLE_DIR, MODEL_DIR, PRED_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

MASTER_FILE = (
    DATA_DIR / "Karachi_Master_Feature_Dataset.csv"
)

H1_FILE = (
    DATA_DIR / "Karachi_Forecasting_H1.csv"
)

FEATURE_FILE = DATA_DIR / "Feature_Columns.csv"

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11
})

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA"
}

SPLITS = ["train", "validation", "test"]

figure_count = 0
table_count = 0

print("=" * 70)
print("KARACHI AIR QUALITY FORECASTING")
print("STAGE 08 - LONG SHORT-TERM MEMORY")
print("FORECAST HORIZON: 1 DAY")
print("=" * 70)

print("\nTensorFlow version:", tf.__version__)
print("Available GPUs:",
      tf.config.list_physical_devices("GPU"))


def save_table(data, filename, index=False):

    global table_count

    data.to_csv(
        TABLE_DIR / filename,
        index=index
    )

    table_count += 1


def save_figure(filename):

    global figure_count

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / filename,
        bbox_inches="tight"
    )

    plt.close()
    figure_count += 1

    print("Generated:", filename)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

master = pd.read_csv(
    MASTER_FILE,
    parse_dates=["date"]
)

master = (
    master.sort_values("date")
    .set_index("date")
)

h1 = pd.read_csv(
    H1_FILE,
    parse_dates=["date", "target_date"]
)

h1 = h1.sort_values("date").reset_index(drop=True)

features = pd.read_csv(
    FEATURE_FILE
)["Feature"].tolist()

assert len(features) == 107
assert master.index.is_unique
assert master.index.is_monotonic_increasing

assert (
    master.index.to_series()
    .diff()
    .dropna()
    .eq(pd.Timedelta(days=1))
    .all()
)

assert (
    h1["target_date"] - h1["date"]
).eq(pd.Timedelta(days=1)).all()

assert h1["target"].notna().all()

assert set(features).issubset(master.columns)

assert not {
    "target", "target_h1", "target_h3",
    "target_h7", "split", "pm25_observed"
}.intersection(features)

print("\n--- DATASET INFORMATION ---")

print("Master dataset:", master.shape)
print("H1 dataset:", h1.shape)
print("Available features:", len(features))


# ============================================================
# 3. DEFINE FEATURE CONFIGURATIONS
# ============================================================

history = [
    "pm25_current",
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_7",
    "pm25_lag_14",
    "pm25_lag_30"
]

rolling = [
    f for f in features
    if f.startswith("pm25_roll_")
]

dynamics = [
    "pm25_change_1",
    "pm25_change_3",
    "pm25_change_7",
    "pm25_short_long_trend",
    "pm25_weekly_trend"
]

cyclical = [
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

weather_current = [
    "T2M_current",
    "RH2M_current",
    "WS10M_current",
    "PRECTOTCORR_current",
    "PS_current",
    "T2MDEW_current",
    "QV2M_current",
    "wind_sin_current",
    "wind_cos_current"
]

missing_features = [
    f for f in features
    if (
        f.startswith("pm25_missing")
        or f.startswith("gap_age")
        or f.startswith("observed_fraction")
        or f.startswith("weather_missing_fraction")
    )
]

feature_sets = {
    "F1": history,

    "F4": (
        history + rolling + dynamics
        + cyclical + weather_current
    ),

    "F5": [
        f for f in features
        if f not in missing_features
    ],

    "F6": features.copy()
}

expected_counts = {
    "F1": 7,
    "F4": 43,
    "F5": 93,
    "F6": 107
}

feature_summary = []

print("\n--- FEATURE CONFIGURATIONS ---")

for name, cols in feature_sets.items():

    assert len(cols) == expected_counts[name]
    assert len(cols) == len(set(cols))
    assert set(cols).issubset(master.columns)

    print(f"{name}: {len(cols)} features")

    feature_summary.append({
        "Feature_Set": name,
        "Feature_Count": len(cols),
        "Features": ", ".join(cols)
    })

save_table(
    pd.DataFrame(feature_summary),
    "01_feature_configurations.csv"
)


# ============================================================
# 4. CONSTRUCT COMMON DAILY SEQUENCES
# ============================================================

master_values = master[features].to_numpy(
    dtype=np.float32
)

feature_positions = {
    name: i
    for i, name in enumerate(features)
}

origin_positions = master.index.get_indexer(
    pd.DatetimeIndex(h1["date"])
)

assert (origin_positions >= 0).all()

valid_rows = []
all_sequences = []

for row_number, position in enumerate(origin_positions):

    start = position - MAX_SEQUENCE + 1

    if start < 0:
        continue

    sequence = master_values[
        start:position + 1
    ]

    if sequence.shape[0] != MAX_SEQUENCE:
        continue

    if not np.isfinite(sequence).all():
        continue

    valid_rows.append(row_number)
    all_sequences.append(sequence)

meta = h1.iloc[valid_rows].copy()
meta = meta.reset_index(drop=True)

X_all = np.stack(all_sequences).astype(np.float32)

y_all = meta["target"].to_numpy(
    dtype=np.float32
)

assert len(X_all) == len(y_all)

actual_targets = master.loc[
    pd.DatetimeIndex(meta["target_date"]),
    "pm25_observed"
].to_numpy()

np.testing.assert_allclose(
    actual_targets,
    y_all,
    rtol=1e-6
)

current_position = feature_positions["pm25_current"]

np.testing.assert_allclose(
    X_all[:, -1, current_position],
    meta["pm25_current"].to_numpy(),
    rtol=1e-6
)

print("\n--- SEQUENCE CONSTRUCTION ---")

print("Maximum sequence length:", MAX_SEQUENCE)
print("Sequence tensor shape:", X_all.shape)
print("Original H1 samples:", len(h1))
print("Common eligible samples:", len(meta))
print("Excluded warm-up samples:", len(h1) - len(meta))

split_summary = []

for split in SPLITS:

    original_count = int(
        (h1["split"] == split).sum()
    )

    sequence_count = int(
        (meta["split"] == split).sum()
    )

    print(
        f"{split}: {sequence_count} "
        f"of {original_count} samples"
    )

    split_summary.append({
        "Split": split,
        "Original_Samples": original_count,
        "LSTM_Samples": sequence_count,
        "Excluded": original_count - sequence_count
    })

save_table(
    pd.DataFrame(split_summary),
    "02_sequence_availability.csv"
)

train_idx = np.flatnonzero(
    meta["split"].eq("train").to_numpy()
)

validation_idx = np.flatnonzero(
    meta["split"].eq("validation").to_numpy()
)

test_idx = np.flatnonzero(
    meta["split"].eq("test").to_numpy()
)

assert len(train_idx) > 0
assert len(validation_idx) > 0
assert len(test_idx) > 0


def get_sequences(feature_set, length):

    cols = feature_sets[feature_set]

    positions = [
        feature_positions[f]
        for f in cols
    ]

    return X_all[:, -length:, :][:, :, positions]


# ============================================================
# 5. LOAD PREVIOUS MODEL PREDICTIONS
# ============================================================

def load_previous_predictions(model_key):

    preferred = PRED_DIR / (
        f"{model_key}_H1_All_Predictions.csv"
    )

    if preferred.exists():

        path = preferred

    else:

        normalized_key = (
            model_key.lower().replace("_", "")
        )

        candidates = []

        for file in PRED_DIR.glob("*.csv"):

            normalized_name = (
                file.stem.lower().replace("_", "")
            )

            if (
                normalized_key in normalized_name
                and "all" in normalized_name
                and "h1" in normalized_name
            ):
                candidates.append(file)

        if len(candidates) != 1:

            raise FileNotFoundError(
                f"Cannot uniquely locate predictions "
                f"for {model_key}. Found: {candidates}"
            )

        path = candidates[0]

    data = pd.read_csv(
        path,
        parse_dates=["date", "target_date"]
    )

    required = [
        "date", "target_date",
        "Actual", "Predicted"
    ]

    assert set(required).issubset(data.columns)

    assert not data.duplicated(
        ["date", "target_date"]
    ).any()

    aligned = meta[
        ["date", "target_date", "target"]
    ].merge(
        data[required],
        on=["date", "target_date"],
        how="left",
        validate="one_to_one"
    )

    assert aligned["Predicted"].notna().all()

    np.testing.assert_allclose(
        aligned["Actual"],
        aligned["target"],
        rtol=1e-6
    )

    print(f"{model_key} alignment: PASSED")

    return aligned["Predicted"].to_numpy()


print("\n--- PREVIOUS MODEL ALIGNMENT ---")

previous_predictions = {
    "Persistence": load_previous_predictions(
        "Persistence"
    ),

    "Ridge Regression": load_previous_predictions(
        "Ridge"
    ),

    "Random Forest": load_previous_predictions(
        "Random_Forest"
    )
}


# ============================================================
# 6. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

# Reconstruct the original Stage 5-7 calendar folds.
# Do not recalculate boundaries using reduced LSTM data.

original_train = h1[
    h1["split"] == "train"
]

calendar = pd.date_range(
    original_train["date"].min(),
    original_train["date"].max(),
    freq="D"
)

blocks = np.array_split(
    calendar.to_numpy(), 6
)

folds = []
fold_summary = []

print("\n--- CHRONOLOGICAL CV FOLDS ---")

for fold_number in range(1, 6):

    fold_start = pd.Timestamp(
        blocks[fold_number][0]
    )

    fold_end = pd.Timestamp(
        blocks[fold_number][-1]
    )

    outer_train = np.flatnonzero(
        (
            meta["split"].eq("train")
            & (meta["target_date"] < fold_start)
        ).to_numpy()
    )

    outer_val = np.flatnonzero(
        (
            meta["split"].eq("train")
            & (meta["date"] >= fold_start)
            & (meta["target_date"] <= fold_end)
        ).to_numpy()
    )

    assert len(outer_train) > 0
    assert len(outer_val) > 0

    assert (
        meta.iloc[outer_train]["target_date"].max()
        < meta.iloc[outer_val]["date"].min()
    )

    folds.append((outer_train, outer_val))

    fold_summary.append({
        "Fold": fold_number,
        "Train_Samples": len(outer_train),
        "Validation_Samples": len(outer_val),
        "Validation_Start": fold_start,
        "Validation_End": fold_end
    })

    print(
        f"Fold {fold_number}: "
        f"Train={len(outer_train)}, "
        f"Validation={len(outer_val)}"
    )

save_table(
    pd.DataFrame(fold_summary),
    "03_chronological_folds.csv"
)


# ============================================================
# 7. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residual = predicted - actual

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                residual[nonzero] / actual[nonzero]
            )
        ) * 100
        if nonzero.any() else np.nan
    )

    denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape = np.mean(
        np.divide(
            200 * np.abs(residual),
            denominator,
            out=np.zeros_like(residual),
            where=denominator != 0
        )
    )

    r2 = (
        r2_score(actual, predicted)
        if len(actual) > 1
        and np.std(actual) > 0
        else np.nan
    )

    correlation = (
        pearsonr(actual, predicted)[0]
        if len(actual) > 1
        and np.std(actual) > 0
        and np.std(predicted) > 0
        else np.nan
    )

    return {
        "Samples": len(actual),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "sMAPE": smape,
        "MBE": np.mean(residual),
        "Pearson_r": correlation
    }


def skill(model_rmse, baseline_rmse):

    return (
        1 - model_rmse / baseline_rmse
        if baseline_rmse > 0
        else np.nan
    )


# ============================================================
# 8. TRAINING-ONLY SCALING
# ============================================================

def fit_scalers(X, y, indices):

    feature_count = X.shape[-1]

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(
        X[indices].reshape(-1, feature_count)
    )

    y_scaler.fit(
        y[indices].reshape(-1, 1)
    )

    return x_scaler, y_scaler


def transform_X(X, scaler):

    original_shape = X.shape

    transformed = scaler.transform(
        X.reshape(-1, original_shape[-1])
    )

    return transformed.reshape(
        original_shape
    ).astype(np.float32)


def transform_y(y, scaler):

    return scaler.transform(
        y.reshape(-1, 1)
    ).astype(np.float32)


def inverse_y(y, scaler):

    return scaler.inverse_transform(
        np.asarray(y).reshape(-1, 1)
    ).ravel()


# ============================================================
# 9. BUILD LSTM MODEL
# ============================================================

def build_model(input_shape, config):

    model = Sequential()

    model.add(Input(shape=input_shape))

    if config["layers"] == 2:

        model.add(
            LSTM(
                config["units"],
                return_sequences=True
            )
        )

        model.add(
            Dropout(config["dropout"])
        )

        model.add(
            LSTM(max(config["units"] // 2, 16))
        )

    else:

        model.add(
            LSTM(config["units"])
        )

    model.add(
        Dropout(config["dropout"])
    )

    model.add(
        Dense(16, activation="relu")
    )

    model.add(Dense(1, activation="linear"))

    optimizer = Adam(
        learning_rate=config["learning_rate"],
        clipnorm=1.0
    )

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"]
    )

    return model


# ============================================================
# 10. INTERNAL EARLY-STOPPING SPLIT
# ============================================================

# Outer CV validation data is never used for early stopping.
# A chronological tail of the outer training set is used.

def internal_split(indices):

    cut = int(len(indices) * 0.85)

    inner_val = indices[cut:]

    if len(inner_val) == 0:
        raise ValueError("Empty internal validation set")

    first_val_origin = meta.iloc[
        inner_val
    ]["date"].min()

    candidate_train = indices[:cut]

    inner_train = candidate_train[
        (
            meta.iloc[candidate_train]["target_date"]
            < first_val_origin
        ).to_numpy()
    ]

    assert len(inner_train) > 0

    assert (
        meta.iloc[inner_train]["target_date"].max()
        < first_val_origin
    )

    return inner_train, inner_val


def choose_epochs(X, y, indices, config, seed):

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    inner_train, inner_val = internal_split(indices)

    xs, ys = fit_scalers(
        X, y, inner_train
    )

    X_train = transform_X(
        X[inner_train], xs
    )

    X_val = transform_X(
        X[inner_val], xs
    )

    y_train = transform_y(
        y[inner_train], ys
    )

    y_val = transform_y(
        y[inner_val], ys
    )

    model = build_model(
        X.shape[1:], config
    )

    stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        min_delta=1e-5
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=config["batch_size"],
        callbacks=[stopping],
        shuffle=False,
        verbose=0
    )

    best_epoch = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    history_data = pd.DataFrame(
        history.history
    )

    history_data["Epoch"] = np.arange(
        1, len(history_data) + 1
    )

    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return best_epoch, history_data


def fit_fixed_epochs(
    X, y, indices, config, epochs, seed
):

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    xs, ys = fit_scalers(
        X, y, indices
    )

    X_train = transform_X(
        X[indices], xs
    )

    y_train = transform_y(
        y[indices], ys
    )

    model = build_model(
        X.shape[1:], config
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=config["batch_size"],
        shuffle=False,
        verbose=0
    )

    return model, xs, ys, history


# ============================================================
# 11. HYPERPARAMETER SEARCH FUNCTION
# ============================================================

search_results = []
fold_results = []
cv_prediction_frames = []

configuration_id = 0

search_start = time.perf_counter()


def evaluate_configuration(config, phase):

    global configuration_id

    configuration_id += 1

    cid = configuration_id

    X = get_sequences(
        config["feature_set"],
        config["sequence_length"]
    )

    local_results = []

    for fold_number, (tr, va) in enumerate(
        folds, start=1
    ):

        start_time = time.perf_counter()

        seed = SEED + fold_number

        best_epoch, _ = choose_epochs(
            X, y_all, tr, config, seed
        )

        model, xs, ys, _ = fit_fixed_epochs(
            X, y_all, tr,
            config, best_epoch, seed
        )

        prediction = inverse_y(
            model.predict(
                transform_X(X[va], xs),
                verbose=0
            ),
            ys
        )

        assert np.isfinite(prediction).all()

        metrics = calculate_metrics(
            y_all[va], prediction
        )

        baseline_rmse = calculate_metrics(
            y_all[va],
            previous_predictions["Persistence"][va]
        )["RMSE"]

        elapsed = time.perf_counter() - start_time

        row = {
            "Config_ID": cid,
            "Phase": phase,
            "Feature_Set": config["feature_set"],
            "Sequence_Length": config["sequence_length"],
            "Fold": fold_number,
            "Train_Samples": len(tr),
            "Best_Epoch": best_epoch,
            **metrics,
            "Baseline_RMSE": baseline_rmse,
            "Forecast_Skill": skill(
                metrics["RMSE"], baseline_rmse
            ),
            "Training_Time_Seconds": elapsed
        }

        local_results.append(row)
        fold_results.append(row)

        cv_frame = meta.iloc[va][
            ["date", "target_date", "split"]
        ].copy()

        cv_frame["Config_ID"] = cid
        cv_frame["Fold"] = fold_number
        cv_frame["Actual"] = y_all[va]
        cv_frame["Predicted"] = prediction

        cv_prediction_frames.append(cv_frame)

        print(
            f"  Fold {fold_number}/5 | "
            f"Epochs={best_epoch:3d} | "
            f"RMSE={metrics['RMSE']:.4f} | "
            f"Time={elapsed:.1f}s",
            flush=True
        )

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    fold_df = pd.DataFrame(local_results)

    summary = {
        "Config_ID": cid,
        "Phase": phase,
        "Feature_Set": config["feature_set"],
        "Feature_Count": X.shape[-1],
        "Sequence_Length": config["sequence_length"],
        "Units": config["units"],
        "Layers": config["layers"],
        "Dropout": config["dropout"],
        "Learning_Rate": config["learning_rate"],
        "Batch_Size": config["batch_size"],
        "Mean_CV_MAE": fold_df["MAE"].mean(),
        "Mean_CV_RMSE": fold_df["RMSE"].mean(),
        "Std_CV_RMSE": fold_df["RMSE"].std(),
        "Mean_CV_R2": fold_df["R2"].mean(),
        "Mean_CV_Skill": fold_df[
            "Forecast_Skill"
        ].mean(),
        "Median_Best_Epoch": fold_df[
            "Best_Epoch"
        ].median(),
        "Parameters": json.dumps(config)
    }

    search_results.append(summary)

    # Save checkpoints after every configuration.

    pd.DataFrame(search_results).to_csv(
        TABLE_DIR / "search_checkpoint.csv",
        index=False
    )

    pd.DataFrame(fold_results).to_csv(
        TABLE_DIR / "fold_checkpoint.csv",
        index=False
    )

    print(
        f"Configuration {cid} completed | "
        f"Mean CV RMSE="
        f"{summary['Mean_CV_RMSE']:.4f}",
        flush=True
    )

    return summary


# ============================================================
# 12. PHASE 1 - FEATURE AND SEQUENCE SCREENING
# ============================================================

print("\n--- PHASE 1: FEATURE AND SEQUENCE SCREENING ---")

screening_configs = []

for feature_set in ["F1", "F4", "F5", "F6"]:

    for length in SEQUENCE_LENGTHS:

        screening_configs.append({
            "feature_set": feature_set,
            "sequence_length": length,
            "units": 32,
            "layers": 1,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 32
        })

print("Screening configurations:",
      len(screening_configs))

for i, config in enumerate(
    screening_configs, start=1
):

    print(
        f"\nScreening {i}/{len(screening_configs)} | "
        f"{config}",
        flush=True
    )

    evaluate_configuration(
        config, "Screening"
    )


# ============================================================
# 13. PHASE 2 - ARCHITECTURE OPTIMIZATION
# ============================================================

screening_df = pd.DataFrame(search_results)

best_pairs = (
    screening_df
    .sort_values("Mean_CV_RMSE")
    .head(2)
)

architecture_candidates = [
    {
        "units": 64,
        "layers": 1,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 32
    },
    {
        "units": 32,
        "layers": 2,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 32
    },
    {
        "units": 64,
        "layers": 2,
        "dropout": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 32
    },
    {
        "units": 32,
        "layers": 1,
        "dropout": 0.1,
        "learning_rate": 0.0005,
        "batch_size": 64
    }
]

detailed_configs = []

for _, pair in best_pairs.iterrows():

    for architecture in architecture_candidates:

        detailed_configs.append({
            "feature_set": pair["Feature_Set"],
            "sequence_length": int(
                pair["Sequence_Length"]
            ),
            **architecture
        })

print("\n--- PHASE 2: ARCHITECTURE OPTIMIZATION ---")

print(
    best_pairs[
        [
            "Feature_Set",
            "Sequence_Length",
            "Mean_CV_RMSE"
        ]
    ].to_string(index=False)
)

for i, config in enumerate(
    detailed_configs, start=1
):

    print(
        f"\nDetailed {i}/{len(detailed_configs)} | "
        f"{config}",
        flush=True
    )

    evaluate_configuration(
        config, "Detailed"
    )


# ============================================================
# 14. MATCHED MISSING-FEATURE ABLATION
# ============================================================

print("\n--- MATCHED MISSING-FEATURE ABLATION ---")

current_search = pd.DataFrame(search_results)

reference = (
    current_search[
        current_search["Feature_Set"].isin(
            ["F5", "F6"]
        )
    ]
    .sort_values("Mean_CV_RMSE")
    .iloc[0]
)

reference_config = json.loads(
    reference["Parameters"]
)

ablation_ids = {}

for feature_set in ["F5", "F6"]:

    config = reference_config.copy()

    config["feature_set"] = feature_set

    existing = [
        row for row in search_results
        if json.loads(row["Parameters"]) == config
    ]

    if existing:

        result = existing[0]

    else:

        result = evaluate_configuration(
            config, "Ablation"
        )

    ablation_ids[feature_set] = result["Config_ID"]

search_time = time.perf_counter() - search_start

search_df = (
    pd.DataFrame(search_results)
    .sort_values("Mean_CV_RMSE")
    .reset_index(drop=True)
)

search_df.insert(
    0, "Rank",
    np.arange(1, len(search_df) + 1)
)

fold_df = pd.DataFrame(fold_results)

save_table(
    search_df,
    "04_hyperparameter_search.csv"
)

save_table(
    fold_df,
    "05_all_cv_fold_results.csv"
)

ablation = search_df[
    search_df["Config_ID"].isin(
        ablation_ids.values()
    )
].copy()

without_missing = ablation.loc[
    ablation["Feature_Set"] == "F5",
    "Mean_CV_RMSE"
].iloc[0]

with_missing = ablation.loc[
    ablation["Feature_Set"] == "F6",
    "Mean_CV_RMSE"
].iloc[0]

ablation_reduction = 100 * skill(
    with_missing, without_missing
)

save_table(
    ablation,
    "06_missing_feature_ablation.csv"
)

print("Without missing features:", without_missing)
print("With missing features:", with_missing)

print(
    "Matched RMSE reduction:",
    round(ablation_reduction, 4), "%"
)


# ============================================================
# 15. SELECT OPTIMAL CONFIGURATION
# ============================================================

best = search_df.iloc[0]

best_config = json.loads(
    best["Parameters"]
)

best_id = int(best["Config_ID"])

selected_features = feature_sets[
    best_config["feature_set"]
]

X_selected = get_sequences(
    best_config["feature_set"],
    best_config["sequence_length"]
)

selected_cv = fold_df[
    fold_df["Config_ID"] == best_id
].copy()

cv_summary = selected_cv[
    [
        "MAE", "RMSE", "R2",
        "MAPE", "MBE", "Forecast_Skill"
    ]
].agg(["mean", "std"]).T

feature_comparison = (
    search_df
    .sort_values("Mean_CV_RMSE")
    .groupby("Feature_Set", sort=False)
    .head(1)
)

sequence_comparison = (
    search_df[
        search_df["Phase"] == "Screening"
    ]
    .sort_values("Mean_CV_RMSE")
    .groupby("Sequence_Length")
    .head(1)
)

save_table(
    feature_comparison,
    "07_feature_set_comparison.csv"
)

save_table(
    sequence_comparison,
    "08_sequence_length_comparison.csv"
)

save_table(
    selected_cv,
    "09_selected_cv_results.csv"
)

save_table(
    cv_summary,
    "10_cv_summary.csv",
    index=True
)

all_cv_predictions = pd.concat(
    cv_prediction_frames,
    ignore_index=True
)

selected_cv_predictions = all_cv_predictions[
    all_cv_predictions["Config_ID"] == best_id
]

selected_cv_predictions.to_csv(
    PRED_DIR / "LSTM_H1_CV_Predictions.csv",
    index=False
)

print("\n--- TOP 10 CONFIGURATIONS ---")

print(
    search_df[
        [
            "Rank", "Feature_Set",
            "Sequence_Length", "Units",
            "Layers", "Dropout",
            "Mean_CV_RMSE", "Std_CV_RMSE"
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\n--- SELECTED CONFIGURATION ---")

for key, value in best_config.items():
    print(f"{key}: {value}")

print("Input features:", len(selected_features))
print("Mean CV RMSE:", round(best["Mean_CV_RMSE"], 4))
print("CV RMSE SD:", round(best["Std_CV_RMSE"], 4))
print("Search time:", round(search_time, 2), "seconds")

print("\n--- SELECTED CV PERFORMANCE ---")

print(
    selected_cv[
        [
            "Fold", "Train_Samples",
            "Samples", "Best_Epoch",
            "MAE", "RMSE", "R2",
            "Forecast_Skill"
        ]
    ].round(4).to_string(index=False)
)

print("\nCross-validation summary:")

print(cv_summary.round(4))


# ============================================================
# 16. FINAL MODEL TRAINING
# ============================================================

print("\n--- FINAL MODEL TRAINING ---")

final_start = time.perf_counter()

final_epochs, stopping_history = choose_epochs(
    X_selected,
    y_all,
    train_idx,
    best_config,
    SEED
)

final_model, x_scaler, y_scaler, final_history = (
    fit_fixed_epochs(
        X_selected,
        y_all,
        train_idx,
        best_config,
        final_epochs,
        SEED
    )
)

training_time = time.perf_counter() - final_start

print("Training samples:", len(train_idx))
print("Sequence length:", best_config["sequence_length"])
print("Selected features:", len(selected_features))
print("Selected epochs:", final_epochs)

final_model.summary()

save_table(
    stopping_history,
    "11_early_stopping_history.csv"
)

final_history_df = pd.DataFrame(
    final_history.history
)

final_history_df["Epoch"] = np.arange(
    1, len(final_history_df) + 1
)

save_table(
    final_history_df,
    "12_final_training_history.csv"
)


# ============================================================
# 17. GENERATE FINAL PREDICTIONS
# ============================================================

X_scaled = transform_X(
    X_selected, x_scaler
)

predictions = inverse_y(
    final_model.predict(
        X_scaled,
        batch_size=64,
        verbose=0
    ),
    y_scaler
)

assert np.isfinite(predictions).all()

results = meta[
    [
        "date", "target_date", "split",
        "pm25_current", "pm25_missing_current",
        "gap_age_current",
        "observed_fraction_7",
        "observed_fraction_30"
    ]
].copy()

results["Actual"] = y_all
results["Predicted"] = predictions

results["Model"] = MODEL_NAME
results["Horizon_Days"] = HORIZON

results["Residual"] = (
    results["Predicted"] - results["Actual"]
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

results.to_csv(
    PRED_DIR / "LSTM_H1_All_Predictions.csv",
    index=False
)

for split in SPLITS:

    results[
        results["split"] == split
    ].to_csv(
        PRED_DIR / f"LSTM_H1_{split}_Predictions.csv",
        index=False
    )


# ============================================================
# 18. OVERALL MODEL COMPARISON
# ============================================================

all_predictions = {
    **previous_predictions,
    "LSTM": predictions
}

comparison_rows = []

for split in SPLITS:

    idx = np.flatnonzero(
        meta["split"].eq(split).to_numpy()
    )

    baseline_rmse = calculate_metrics(
        y_all[idx],
        all_predictions["Persistence"][idx]
    )["RMSE"]

    ridge_rmse = calculate_metrics(
        y_all[idx],
        all_predictions["Ridge Regression"][idx]
    )["RMSE"]

    rf_rmse = calculate_metrics(
        y_all[idx],
        all_predictions["Random Forest"][idx]
    )["RMSE"]

    for name, pred in all_predictions.items():

        metrics = calculate_metrics(
            y_all[idx], pred[idx]
        )

        comparison_rows.append({
            "Split": split,
            "Model": name,
            **metrics,
            "Forecast_Skill": skill(
                metrics["RMSE"], baseline_rmse
            ),
            "Skill_vs_Ridge": skill(
                metrics["RMSE"], ridge_rmse
            ),
            "Skill_vs_RF": skill(
                metrics["RMSE"], rf_rmse
            )
        })

comparison = pd.DataFrame(comparison_rows)

lstm_performance = comparison[
    comparison["Model"] == "LSTM"
].copy()

save_table(
    lstm_performance,
    "13_lstm_performance.csv"
)

save_table(
    comparison,
    "14_model_comparison.csv"
)

print("\n--- LSTM PERFORMANCE ---")

print(
    lstm_performance.round(4)
    .to_string(index=False)
)

print("\n--- MODEL COMPARISON: COMMON DATES ---")

print(
    comparison[
        [
            "Split", "Model", "Samples",
            "MAE", "RMSE", "R2",
            "Forecast_Skill"
        ]
    ].round(4).to_string(index=False)
)


# ============================================================
# 19. BASELINE CV COMPARISON
# ============================================================

cv_comparison_rows = []

for fold_number, (_, va) in enumerate(
    folds, start=1
):

    baseline_metrics = calculate_metrics(
        y_all[va],
        previous_predictions["Persistence"][va]
    )

    cv_comparison_rows.append({
        "Fold": fold_number,
        "Model": "Persistence",
        **baseline_metrics
    })

    lstm_row = selected_cv[
        selected_cv["Fold"] == fold_number
    ].iloc[0]

    cv_comparison_rows.append({
        "Fold": fold_number,
        "Model": "LSTM",
        "Samples": lstm_row["Samples"],
        "MAE": lstm_row["MAE"],
        "RMSE": lstm_row["RMSE"],
        "R2": lstm_row["R2"]
    })

cv_comparison = pd.DataFrame(
    cv_comparison_rows
)

save_table(
    cv_comparison,
    "15_cv_baseline_comparison.csv"
)


# ============================================================
# 20. SEASONAL AND MISSING-DATA ANALYSIS
# ============================================================

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


results["Season"] = (
    results["target_date"].dt.month.map(get_season)
)

results["Month"] = (
    results["target_date"].dt.month
)

results["Reliability_Group"] = pd.cut(
    results["observed_fraction_7"],
    bins=[-0.001, 0.5, 0.999999, 1.000001],
    labels=[
        "Low",
        "Moderate",
        "Fully Observed"
    ]
)


def subgroup_analysis(group_column):

    rows = []

    for split in SPLITS:

        subset = results[
            results["split"] == split
        ]

        for group, group_data in subset.groupby(
            group_column, observed=True
        ):

            idx = group_data.index.to_numpy()

            baseline_rmse = calculate_metrics(
                y_all[idx],
                all_predictions["Persistence"][idx]
            )["RMSE"]

            for model_name, pred in all_predictions.items():

                metrics = calculate_metrics(
                    y_all[idx], pred[idx]
                )

                rows.append({
                    "Split": split,
                    group_column: group,
                    "Model": model_name,
                    **metrics,
                    "Forecast_Skill": skill(
                        metrics["RMSE"],
                        baseline_rmse
                    )
                })

    return pd.DataFrame(rows)


missing_analysis = subgroup_analysis(
    "Origin_Status"
)

reliability_analysis = subgroup_analysis(
    "Reliability_Group"
)

seasonal_analysis = subgroup_analysis(
    "Season"
)

monthly_analysis = subgroup_analysis(
    "Month"
)

save_table(
    missing_analysis,
    "16_missing_data_robustness.csv"
)

save_table(
    reliability_analysis,
    "17_historical_reliability.csv"
)

save_table(
    seasonal_analysis,
    "18_seasonal_performance.csv"
)

save_table(
    monthly_analysis,
    "19_monthly_performance.csv"
)

for title, data, group in [
    (
        "MISSING-DATA ROBUSTNESS",
        missing_analysis,
        "Origin_Status"
    ),
    (
        "HISTORICAL RELIABILITY",
        reliability_analysis,
        "Reliability_Group"
    ),
    (
        "SEASONAL PERFORMANCE",
        seasonal_analysis,
        "Season"
    )
]:

    print(f"\n--- {title}: TEST DATA ---")

    print(
        data.loc[
            data["Split"] == "test",
            [
                group, "Model", "Samples",
                "MAE", "RMSE", "Forecast_Skill"
            ]
        ].round(4).to_string(index=False)
    )


# ============================================================
# 21. VALIDATION PERMUTATION IMPORTANCE
# ============================================================

print("\n--- SEQUENCE FEATURE IMPORTANCE ---")

rng = np.random.default_rng(SEED)

X_val = X_scaled[validation_idx].copy()
y_val = y_all[validation_idx]

reference_rmse = calculate_metrics(
    y_val,
    predictions[validation_idx]
)["RMSE"]

importance_rows = []

N_REPEATS = 5

for feature_number, feature_name in enumerate(
    selected_features
):

    increases = []

    for repeat in range(N_REPEATS):

        permuted = X_val.copy()

        order = rng.permutation(len(X_val))

        # Shuffle the complete feature trajectory
        # across samples, preserving its internal order.

        permuted[:, :, feature_number] = (
            X_val[order, :, feature_number]
        )

        permuted_pred = inverse_y(
            final_model.predict(
                permuted,
                batch_size=64,
                verbose=0
            ),
            y_scaler
        )

        permuted_rmse = calculate_metrics(
            y_val, permuted_pred
        )["RMSE"]

        increases.append(
            permuted_rmse - reference_rmse
        )

    importance_rows.append({
        "Feature": feature_name,
        "Permutation_RMSE_Increase": np.mean(
            increases
        ),
        "Permutation_Std": np.std(
            increases, ddof=1
        )
    })

importance = (
    pd.DataFrame(importance_rows)
    .sort_values(
        "Permutation_RMSE_Increase",
        ascending=False
    )
)

save_table(
    importance,
    "20_sequence_feature_importance.csv"
)

print(
    importance.head(15)
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 22. TEMPORAL OCCLUSION ANALYSIS
# ============================================================

# Replace each historical timestep with standardized
# training means to estimate temporal sensitivity.

temporal_rows = []

sequence_length = best_config["sequence_length"]

for position in range(sequence_length):

    occluded = X_val.copy()

    occluded[:, position, :] = 0.0

    occluded_pred = inverse_y(
        final_model.predict(
            occluded,
            batch_size=64,
            verbose=0
        ),
        y_scaler
    )

    occluded_rmse = calculate_metrics(
        y_val, occluded_pred
    )["RMSE"]

    temporal_rows.append({
        "Days_Before_Origin": (
            sequence_length - position - 1
        ),
        "RMSE_Increase": (
            occluded_rmse - reference_rmse
        )
    })

temporal_importance = pd.DataFrame(
    temporal_rows
)

save_table(
    temporal_importance,
    "21_temporal_occlusion.csv"
)


# ============================================================
# 23. RESIDUAL ANALYSIS
# ============================================================

test_results = results[
    results["split"] == "test"
].copy()

residual_series = (
    test_results.set_index("target_date")["Residual"]
    .asfreq("D")
)

acf_rows = []

for lag in range(1, 31):

    pairs = pd.concat(
        [
            residual_series,
            residual_series.shift(lag)
        ],
        axis=1
    ).dropna()

    acf = (
        pairs.iloc[:, 0].corr(pairs.iloc[:, 1])
        if len(pairs) > 2
        else np.nan
    )

    acf_rows.append({
        "Lag_Days": lag,
        "Autocorrelation": acf,
        "Valid_Pairs": len(pairs)
    })

residual_acf = pd.DataFrame(acf_rows)

save_table(
    residual_acf,
    "22_residual_autocorrelation.csv"
)

save_table(
    test_results.nlargest(
        20, "Absolute_Error"
    ),
    "23_largest_test_errors.csv"
)


# ============================================================
# 24. SAVE MODEL AND SCALERS
# ============================================================

model_path = MODEL_DIR / "LSTM_H1_Model.keras"

scaler_path = MODEL_DIR / "LSTM_H1_Scalers.joblib"

config_path = MODEL_DIR / "LSTM_H1_Configuration.json"

final_model.save(model_path)

joblib.dump(
    {
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "features": selected_features,
        "sequence_length": sequence_length
    },
    scaler_path
)

with open(config_path, "w") as file:

    json.dump(
        {
            **best_config,
            "epochs": final_epochs,
            "forecast_horizon": HORIZON,
            "features": selected_features
        },
        file,
        indent=4
    )


# ============================================================
# 25. COMPUTATIONAL COST
# ============================================================

X_test_scaled = X_scaled[test_idx]

# Warm-up inference

_ = final_model(
    X_test_scaled,
    training=False
).numpy()

inference_times = []

for repeat in range(30):

    start = time.perf_counter()

    _ = final_model(
        X_test_scaled,
        training=False
    ).numpy()

    inference_times.append(
        (time.perf_counter() - start) * 1000
    )

median_batch_ms = np.median(inference_times)

cost = {
    "Training_Time_Seconds": training_time,
    "Search_Time_Seconds": search_time,
    "Median_Test_Batch_ms": median_batch_ms,
    "Amortized_Per_Sample_ms": (
        median_batch_ms / len(test_idx)
    ),
    "Learnable_Parameters": final_model.count_params(),
    "Model_Size_KB": model_path.stat().st_size / 1024,
    "Scaler_Size_KB": scaler_path.stat().st_size / 1024,
    "Sequence_Length": sequence_length,
    "Input_Features": len(selected_features),
    "Final_Epochs": final_epochs,
    "Configurations": len(search_df),
    "CV_Evaluations": len(fold_df),
    "CV_Neural_Network_Fits": len(fold_df) * 2
}

save_table(
    pd.DataFrame([cost]),
    "24_computational_cost.csv"
)

print("\n--- COMPUTATIONAL COST ---")

for key, value in cost.items():

    print(f"{key}: {value}")


# ============================================================
# 26. GENERATE FIGURES
# ============================================================

print("\n--- GENERATING FIGURES ---")

# Figure 1: Sequence availability

availability = pd.DataFrame(split_summary)

availability.set_index("Split")[
    ["Original_Samples", "LSTM_Samples"]
].plot(
    kind="bar",
    figsize=(9, 5),
    color=["#94A3B8", "#9333EA"]
)

plt.title("Forecasting Sample Availability")
plt.ylabel("Number of Samples")
plt.xticks(rotation=0)

save_figure("01_sequence_availability.png")


# Figure 2: Feature configurations

plt.figure(figsize=(9, 5))

sns.barplot(
    data=feature_comparison,
    x="Feature_Set",
    y="Mean_CV_RMSE",
    color="#9333EA"
)

plt.title("LSTM Feature Configuration Comparison")
plt.ylabel("Mean CV RMSE")

save_figure("02_feature_set_comparison.png")


# Figure 3: Sequence length comparison

plt.figure(figsize=(9, 5))

sns.barplot(
    data=sequence_comparison,
    x="Sequence_Length",
    y="Mean_CV_RMSE",
    color="#2563EB"
)

plt.title("Historical Sequence Length Comparison")
plt.xlabel("Sequence Length (Days)")
plt.ylabel("Mean CV RMSE")

save_figure("03_sequence_length_comparison.png")


# Figure 4: Screening heatmap

heatmap_data = screening_df.pivot(
    index="Feature_Set",
    columns="Sequence_Length",
    values="Mean_CV_RMSE"
)

plt.figure(figsize=(8, 5))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="viridis_r"
)

plt.title("Feature and Sequence Screening")

save_figure("04_screening_heatmap.png")


# Figure 5: Hyperparameter search

plt.figure(figsize=(12, 5))

search_plot = search_df.sort_values("Config_ID")

plt.plot(
    search_plot["Config_ID"],
    search_plot["Mean_CV_RMSE"],
    marker="o",
    color="#9333EA"
)

plt.axhline(
    best["Mean_CV_RMSE"],
    linestyle="--",
    color="#059669",
    label="Optimal Configuration"
)

plt.xlabel("Configuration ID")
plt.ylabel("Mean CV RMSE")
plt.title("LSTM Hyperparameter Optimization")
plt.legend()

save_figure("05_hyperparameter_search.png")


# Figure 6: Missing-feature ablation

plt.figure(figsize=(8, 5))

sns.barplot(
    data=ablation,
    x="Feature_Set",
    y="Mean_CV_RMSE",
    color="#9333EA"
)

plt.title("Matched Missing-Feature Ablation")
plt.ylabel("Mean CV RMSE")

save_figure("06_missing_feature_ablation.png")


# Figure 7: Early stopping loss

plt.figure(figsize=(10, 5))

plt.plot(
    stopping_history["Epoch"],
    stopping_history["loss"],
    label="Internal Training Loss"
)

plt.plot(
    stopping_history["Epoch"],
    stopping_history["val_loss"],
    label="Internal Validation Loss"
)

plt.axvline(
    final_epochs,
    color="black",
    linestyle="--",
    label="Selected Epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Standardized MSE")
plt.title("Early Stopping Learning Curves")
plt.legend()

save_figure("07_early_stopping_loss.png")


# Figure 8: Final training loss

plt.figure(figsize=(10, 5))

plt.plot(
    final_history_df["Epoch"],
    final_history_df["loss"],
    color="#9333EA"
)

plt.xlabel("Epoch")
plt.ylabel("Standardized MSE")
plt.title("Final LSTM Training Loss")

save_figure("08_final_training_loss.png")


# Figure 9: CV performance

plt.figure(figsize=(10, 5))

sns.lineplot(
    data=cv_comparison,
    x="Fold",
    y="RMSE",
    hue="Model",
    marker="o",
    palette=COLORS
)

plt.xticks(range(1, 6))
plt.title("Chronological Cross-Validation Performance")

save_figure("09_cross_validation.png")


# Figures 10-12: Actual vs predicted

for number, split in enumerate(
    SPLITS, start=10
):

    subset = results[
        results["split"] == split
    ]

    plt.figure(figsize=(14, 5))

    plt.plot(
        subset["target_date"],
        subset["Actual"],
        color="#334155",
        label="Actual",
        linewidth=1.2
    )

    plt.plot(
        subset["target_date"],
        subset["Predicted"],
        color="#9333EA",
        label="LSTM",
        linewidth=1.1
    )

    plt.title(
        f"Actual vs LSTM Forecasts - {split.title()}"
    )

    plt.ylabel("PM2.5")
    plt.xlabel("Target Date")
    plt.legend()

    save_figure(
        f"{number:02d}_{split}_forecasts.png"
    )


# Figure 13: Test scatter

plt.figure(figsize=(7, 7))

plt.scatter(
    test_results["Actual"],
    test_results["Predicted"],
    alpha=0.65,
    color="#9333EA"
)

minimum = min(
    test_results["Actual"].min(),
    test_results["Predicted"].min()
)

maximum = max(
    test_results["Actual"].max(),
    test_results["Predicted"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "k--"
)

plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("LSTM Test Prediction Scatter")

save_figure("13_test_prediction_scatter.png")


# Figures 14-17: Model comparison metrics

for number, metric in enumerate(
    ["RMSE", "MAE", "R2", "Forecast_Skill"],
    start=14
):

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=comparison,
        x="Split",
        y=metric,
        hue="Model",
        palette=COLORS
    )

    plt.title(f"Model Comparison - {metric}")
    plt.legend(title="Model")

    save_figure(
        f"{number:02d}_comparison_{metric}.png"
    )


# Figures 18-21: Subgroup performance

subgroup_figures = [
    (
        18, seasonal_analysis,
        "Season", "Seasonal Performance"
    ),
    (
        19, missing_analysis,
        "Origin_Status", "Missing-Data Robustness"
    ),
    (
        20, reliability_analysis,
        "Reliability_Group", "Historical Reliability"
    ),
    (
        21, monthly_analysis,
        "Month", "Monthly Performance"
    )
]

for number, data, group, title in subgroup_figures:

    subset = data[data["Split"] == "test"]

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=subset,
        x=group,
        y="RMSE",
        hue="Model",
        palette=COLORS
    )

    plt.title(f"{title} - Test Dataset")
    plt.ylabel("RMSE")
    plt.legend(title="Model")

    save_figure(
        f"{number:02d}_{group}_performance.png"
    )


# Figure 22: Feature importance

top_features = (
    importance.head(15)
    .sort_values("Permutation_RMSE_Increase")
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Feature"],
    top_features["Permutation_RMSE_Increase"],
    xerr=top_features["Permutation_Std"],
    color="#9333EA",
    alpha=0.85
)

plt.xlabel("Increase in Validation RMSE")
plt.title("LSTM Sequence Permutation Importance")

save_figure("22_sequence_feature_importance.png")


# Figure 23: Temporal sensitivity

plt.figure(figsize=(11, 5))

plt.bar(
    temporal_importance["Days_Before_Origin"],
    temporal_importance["RMSE_Increase"],
    color="#2563EB"
)

plt.xlabel("Days Before Forecast Origin")
plt.ylabel("Increase in Validation RMSE")
plt.title("Temporal Occlusion Sensitivity")
plt.axhline(0, color="black", linewidth=0.8)

save_figure("23_temporal_occlusion.png")


# Figure 24: Residual distribution

plt.figure(figsize=(9, 5))

sns.histplot(
    test_results["Residual"],
    kde=True,
    color="#9333EA"
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Prediction Error")
plt.title("LSTM Test Residual Distribution")

save_figure("24_residual_distribution.png")


# Figure 25: Residual autocorrelation

plt.figure(figsize=(11, 5))

plt.bar(
    residual_acf["Lag_Days"],
    residual_acf["Autocorrelation"],
    color="#9333EA"
)

plt.axhline(0, color="black")
plt.xlabel("Calendar Lag (Days)")
plt.ylabel("Autocorrelation")
plt.title("Test Residual Autocorrelation")

save_figure("25_residual_autocorrelation.png")


# Figure 26: Error ECDF

plt.figure(figsize=(10, 6))

for name, pred in all_predictions.items():

    errors = np.sort(
        np.abs(pred[test_idx] - y_all[test_idx])
    )

    cumulative = (
        np.arange(1, len(errors) + 1)
        / len(errors)
    )

    plt.step(
        errors,
        cumulative,
        label=name,
        color=COLORS[name]
    )

plt.xlabel("Absolute Forecast Error")
plt.ylabel("Cumulative Probability")
plt.title("Cumulative Forecast Error Distribution")
plt.legend()

save_figure("26_error_ecdf.png")


# Figure 27: Residual versus predicted

plt.figure(figsize=(9, 6))

plt.scatter(
    test_results["Predicted"],
    test_results["Residual"],
    color="#9333EA",
    alpha=0.65
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Predicted PM2.5")
plt.ylabel("Residual")
plt.title("Residual vs Predicted PM2.5")

save_figure("27_residual_vs_prediction.png")


# Figure 28: Test forecast comparison

plt.figure(figsize=(15, 6))

plt.plot(
    meta.iloc[test_idx]["target_date"],
    y_all[test_idx],
    color="black",
    linewidth=1.8,
    label="Actual"
)

for name, pred in all_predictions.items():

    plt.plot(
        meta.iloc[test_idx]["target_date"],
        pred[test_idx],
        color=COLORS[name],
        linewidth=1.0,
        alpha=0.8,
        label=name
    )

plt.xlabel("Target Date")
plt.ylabel("PM2.5")
plt.title("All Models - One-Day-Ahead Test Forecasts")
plt.legend(ncol=3)

save_figure("28_all_model_test_forecasts.png")


# ============================================================
# 27. DATA INTEGRITY CHECKS
# ============================================================

print("\n--- DATA INTEGRITY CHECKS ---")

assert len(folds) == 5

print("Five chronological folds: PASSED")

assert len(fold_df) == len(search_df) * 5

print("All CV configurations evaluated: PASSED")

assert np.isfinite(X_selected).all()

print("Finite sequence inputs: PASSED")

assert X_selected.shape[1] == sequence_length

print("Sequence length verification: PASSED")

assert X_selected.shape[2] == len(selected_features)

print("Feature count verification: PASSED")

assert (
    results["target_date"] - results["date"]
).eq(pd.Timedelta(days=1)).all()

print("One-day forecast horizon: PASSED")

assert not results["target_date"].duplicated().any()

print("Unique target dates: PASSED")

np.testing.assert_allclose(
    results["Actual"],
    master.loc[
        pd.DatetimeIndex(results["target_date"]),
        "pm25_observed"
    ].to_numpy(),
    rtol=1e-6
)

print("Genuine target preservation: PASSED")

assert np.isfinite(predictions).all()

print("Finite predictions: PASSED")

expected_mean = X_selected[train_idx].reshape(
    -1, X_selected.shape[-1]
).mean(
    axis=0, dtype=np.float64
)

np.testing.assert_allclose(
    x_scaler.mean_,
    expected_mean,
    rtol=1e-6,
    atol=1e-6
)

print("Training-only feature scaler: PASSED")

np.testing.assert_allclose(
    y_scaler.mean_[0],
    y_all[train_idx].mean(dtype=np.float64),
    rtol=1e-6
)

print("Training-only target scaler: PASSED")

loaded_model = tf.keras.models.load_model(
    model_path
)

loaded_scalers = joblib.load(
    scaler_path
)

reloaded_predictions = inverse_y(
    loaded_model.predict(
        transform_X(
            X_selected[test_idx],
            loaded_scalers["x_scaler"]
        ),
        verbose=0
    ),
    loaded_scalers["y_scaler"]
)

np.testing.assert_allclose(
    reloaded_predictions,
    predictions[test_idx],
    rtol=1e-4,
    atol=1e-3
)

print("Saved model reproducibility: PASSED")


# ============================================================
# 28. FINAL SUMMARY
# ============================================================

test_metrics = lstm_performance[
    lstm_performance["Split"] == "test"
].iloc[0]

overview = {
    "Model": MODEL_NAME,
    "Horizon_Days": HORIZON,
    "Selected_Feature_Set": best_config["feature_set"],
    "Selected_Features": len(selected_features),
    "Sequence_Length": sequence_length,
    "LSTM_Units": best_config["units"],
    "LSTM_Layers": best_config["layers"],
    "Dropout": best_config["dropout"],
    "Learning_Rate": best_config["learning_rate"],
    "Batch_Size": best_config["batch_size"],
    "Final_Epochs": final_epochs,
    "Total_Predictions": len(results),
    "Mean_CV_RMSE": best["Mean_CV_RMSE"],
    "CV_RMSE_SD": best["Std_CV_RMSE"],
    "Test_MAE": test_metrics["MAE"],
    "Test_RMSE": test_metrics["RMSE"],
    "Test_R2": test_metrics["R2"],
    "Test_MAPE": test_metrics["MAPE"],
    "Test_Skill": test_metrics["Forecast_Skill"],
    "Matched_Ablation_Reduction_Percent": (
        ablation_reduction
    )
}

save_table(
    pd.DataFrame([overview]),
    "25_lstm_overview.csv"
)

print("\n" + "=" * 70)
print("STAGE 08 COMPLETED SUCCESSFULLY")
print("=" * 70)

for key, value in overview.items():

    if isinstance(value, (float, np.floating)):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

print("\n--- FINAL TEST PERFORMANCE ---")

for metric in [
    "MAE", "MSE", "RMSE", "R2",
    "MAPE", "sMAPE", "MBE",
    "Pearson_r", "Forecast_Skill"
]:

    print(f"{metric}: {test_metrics[metric]:.4f}")

print("\n--- COMPARISON AGAINST PREVIOUS MODELS ---")

print(
    comparison[
        comparison["Split"] == "test"
    ][
        [
            "Model", "Samples",
            "MAE", "RMSE", "R2",
            "Forecast_Skill"
        ]
    ].round(4).to_string(index=False)
)

print(
    "\nRMSE reduction vs Persistence:",
    round(100 * test_metrics["Forecast_Skill"], 4),
    "%"
)

print(
    "RMSE reduction vs Ridge:",
    round(100 * test_metrics["Skill_vs_Ridge"], 4),
    "%"
)

print(
    "RMSE reduction vs Random Forest:",
    round(100 * test_metrics["Skill_vs_RF"], 4),
    "%"
)

print("\nFigures generated:", figure_count)
print("Final tables generated:", table_count)
print("Additional search checkpoint tables: 2")
print("Prediction files generated: 5")
print("Model and supporting files generated: 3")

print("\nModel saved at:")
print(model_path)

print("\nFigures saved in:")
print(FIG_DIR)

print("\nTables saved in:")
print(TABLE_DIR)

print("\nPredictions saved in:")
print(PRED_DIR)

print("\nOriginal datasets unchanged.")

print("\nNext stage:")
print("Original Proposed Missing-Data-Aware Forecasting Model")
