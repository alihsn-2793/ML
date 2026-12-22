
# ============================================================
# KARACHI AIR QUALITY FORECASTING CEP
# STAGE 10A.2 - FIVE-RUN REPEATED EVALUATION
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import ast
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

SOURCE = Path(__file__).resolve().parent

DATA = ROOT / "processed_data"
MODELS = ROOT / "models"
PRED = ROOT / "predictions"

TABLES = ROOT / "tables" / "Repeated_Evaluation"
FIGURES = ROOT / "figures" / "Repeated_Evaluation"

for folder in [TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026, 3407, 777]

GARA_SOURCE = SOURCE / "09_gara_net.py"
LSTM_SOURCE = SOURCE / "08_lstm.py"

for path in [GARA_SOURCE, LSTM_SOURCE]:
    if not path.exists():
        raise FileNotFoundError(path)

START = time.perf_counter()

print("=" * 75)
print("STAGE 10A.2 - REPEATED MODEL EVALUATION")
print("Five independent training repetitions")
print("Forecast horizon: 1 day")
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

train = data[data.split == "train"].copy()
val = data[data.split == "validation"].copy()

assert len(train) == 1271
assert len(val) == 304
assert len(features) == 107

assert train.target_date.max() < val.date.min()

assert (
    data.target_date - data.date
).eq(pd.Timedelta(days=1)).all()

assert master.index.equals(processed.index)

print("Training samples:", len(train))
print("Validation samples:", len(val))

# ============================================================
# 3. LOAD FINALIZED MODEL CONFIGURATIONS
# ============================================================

ridge_artifact = joblib.load(
    MODELS / "Ridge_H1_Model.joblib"
)

rf_artifact = joblib.load(
    MODELS / "Random_Forest_H1_Model.joblib"
)

gara_artifact = joblib.load(
    MODELS / "GARA_Net_V2_H1_Model.joblib"
)

gara_config = gara_artifact["Configuration"]

expert_names = list(
    gara_artifact["Meta_Model"]["Experts"]
)

assert set(expert_names) == {"RF", "Ridge"}

print("\nGARA-Net V2 configuration:")

for key, value in gara_config.items():
    print(key, ":", value)

# ============================================================
# 4. LOAD ORIGINAL FUNCTIONS WITHOUT RUNNING SEARCH
# ============================================================

def load_functions(path, names, namespace):

    source = path.read_text(encoding="utf-8-sig")

    tree = ast.parse(source)

    available = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }

    missing = set(names) - set(available)

    if missing:
        raise ValueError(
            f"Missing functions in {path.name}: {missing}"
        )

    selected_nodes = [
        available[name] for name in names
    ]

    module = ast.Module(
        body=selected_nodes,
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return namespace


from scipy.special import softmax
from scipy.optimize import minimize

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.ensemble import (
    HistGradientBoostingRegressor
)

# ============================================================
# 5. ORIGINAL GARA-NET V2 FUNCTIONS
# ============================================================

gara_namespace = {
    "np": np,
    "pd": pd,
    "clone": clone,
    "processed": processed,
    "master": master,
    "features": features,
    "SEED": 42,
    "GAP_LENGTHS": [1, 3, 7, 14, 30, 63],
    "GAP_REPETITIONS": 8,
    "StandardScaler": StandardScaler,
    "Ridge": Ridge,
    "make_pipeline": make_pipeline,
    "HistGradientBoostingRegressor":
        HistGradientBoostingRegressor,
    "softmax": softmax,
    "minimize": minimize
}

# Recover the original context definitions.

gara_tree = ast.parse(
    GARA_SOURCE.read_text(encoding="utf-8-sig")
)

# Import literal constants defined in Stage 9B.
# This does not execute the original training script.

for node in gara_tree.body:

    if isinstance(node, ast.Assign):

        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue

        for target in node.targets:

            if isinstance(target, ast.Name):

                if target.id not in gara_namespace:

                    gara_namespace[target.id] = value

gara_functions = [
    "adaptive_imputation",
    "rebuild_pm_features",
    "generate_augmented_origins",
    "fit_experts",
    "predict_experts",
    "gate_context",
    "fit_meta",
    "meta_components",
    "combine"
]

load_functions(
    GARA_SOURCE,
    gara_functions,
    gara_namespace
)

print("\nOriginal GARA-Net V2 functions loaded.")

# ============================================================
# 6. RECONSTRUCT CHRONOLOGICAL FOLDS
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

    tr = train[
        train.target_date < row.Validation_Start
    ].copy()

    va = train[
        (train.date >= row.Validation_Start)
        & (train.target_date <= row.Validation_End)
    ].copy()

    assert len(tr) == int(row.Train_Samples)
    assert len(va) == int(row.Samples)

    assert tr.target_date.max() < va.date.min()

    folds.append(
        (int(row.Fold), tr, va)
    )

assert len(folds) == 5

# ============================================================
# 7. RECONSTRUCT ORIGINAL LSTM SEQUENCES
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

lstm_features = (
    history + rolling + dynamics
    + cyclical + weather_current
)

assert len(lstm_features) == 43

lstm_config = {
    "feature_set": "F4",
    "sequence_length": 7,
    "units": 32,
    "layers": 1,
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 32
}

# Retain the original 30-day common eligibility
# requirement used during LSTM optimization.

master_values = master[features].to_numpy(
    dtype=np.float32
)

positions = master.index.get_indexer(
    pd.DatetimeIndex(data.date)
)

feature_positions = [
    features.index(f) for f in lstm_features
]

valid_rows = []
sequences = []

for i, position in enumerate(positions):

    if position < 29:
        continue

    sequence = master_values[
        position - 29:position + 1
    ]

    if not np.isfinite(sequence).all():
        continue

    valid_rows.append(i)

    sequences.append(
        sequence[-7:, feature_positions]
    )

meta = data.iloc[valid_rows].reset_index(drop=True)

X_lstm = np.stack(sequences).astype(np.float32)

y_lstm = meta.target.to_numpy(
    dtype=np.float32
)

lstm_train_idx = np.flatnonzero(
    meta.split.eq("train").to_numpy()
)

lstm_val_idx = np.flatnonzero(
    meta.split.eq("validation").to_numpy()
)

assert len(lstm_train_idx) == 1242
assert len(lstm_val_idx) == 304

assert np.array_equal(
    meta.iloc[lstm_val_idx].target_date.to_numpy(),
    val.target_date.to_numpy()
)

print("LSTM sequence shape:", X_lstm.shape)

# ============================================================
# 8. LOAD ORIGINAL LSTM TRAINING FUNCTIONS
# ============================================================

from tensorflow.keras import Sequential

from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout
)

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

lstm_namespace = {
    "np": np,
    "pd": pd,
    "tf": tf,
    "gc": gc,
    "meta": meta,
    "StandardScaler": StandardScaler,
    "Sequential": Sequential,
    "Input": Input,
    "LSTM": LSTM,
    "Dense": Dense,
    "Dropout": Dropout,
    "EarlyStopping": EarlyStopping,
    "Adam": Adam,
    "MAX_EPOCHS": 100,
    "PATIENCE": 10
}

load_functions(
    LSTM_SOURCE,
    [
        "fit_scalers",
        "transform_X",
        "transform_y",
        "inverse_y",
        "build_model",
        "internal_split",
        "choose_epochs",
        "fit_fixed_epochs"
    ],
    lstm_namespace
)

print("Original LSTM functions loaded.")

# ============================================================
# 9. PERFORMANCE METRICS
# ============================================================

def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    assert len(actual) == len(predicted)
    assert np.isfinite(predicted).all()

    error = predicted - actual

    nonzero = actual != 0

    return {
        "Samples": len(actual),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "MAPE": 100 * np.mean(
            np.abs(error[nonzero] / actual[nonzero])
        ),
        "MBE": error.mean()
    }

# ============================================================
# 10. TRAIN GARA-NET V2 FOR ONE SEED
# ============================================================

def train_gara(seed):

    ns = gara_namespace

    ns["SEED"] = seed

    rf_template = clone(
        rf_artifact["model"]
    ).set_params(
        random_state=seed
    )

    ridge_template = clone(
        ridge_artifact["model"]
    )

    # Only the two finalized experts are required.
    # The other Stage 9B candidates are not retrained.

    ns["expert_templates"] = {
        "RF": (
            rf_template,
            rf_artifact["feature_columns"]
        ),
        "Ridge": (
            ridge_template,
            ridge_artifact["feature_columns"]
        )
    }

    clean_frames = []
    augmented_frames = []

    for fold, tr, va in folds:

        fitted = ns["fit_experts"](tr)

        clean = ns["predict_experts"](
            va, fitted
        )

        clean["Fold"] = fold
        clean["Scenario"] = "Natural"
        clean["Artificial_Gap"] = 0

        clean_frames.append(clean)

        augmented = ns[
            "generate_augmented_origins"
        ](
            va,
            8,
            seed + fold
        )

        if len(augmented):

            augmented = ns["predict_experts"](
                augmented, fitted
            )

            augmented["Fold"] = fold

            augmented_frames.append(augmented)

        print(
            f"  GARA Fold {fold}/5 | "
            f"Natural={len(clean)} | "
            f"Augmented={len(augmented)}",
            flush=True
        )

    oof = pd.concat(
        clean_frames,
        ignore_index=True
    )

    augmented_oof = pd.concat(
        augmented_frames,
        ignore_index=True
    )

    assert oof.split.eq("train").all()
    assert augmented_oof.split.eq("train").all()

    assert len(oof) == 1038
    assert oof.date.is_unique

    np.testing.assert_allclose(
        augmented_oof.target,
        processed.pm25_observed.reindex(
            augmented_oof.target_date
        ).to_numpy()
    )

    assert (
        augmented_oof.gap_age_current
        == augmented_oof.Artificial_Gap
    ).all()

    # Train the original meta-learning architecture.

    meta_model = ns["fit_meta"](
        oof,
        augmented_oof,
        expert_names,
        float(gara_config["Augmentation_Weight"]),
        bool(gara_config["Reliability"]),
        gara_config["Error_Learner"],
        gara_config["Residual_Learner"]
    )

    final_experts = ns["fit_experts"](train)

    final_frame = ns["predict_experts"](
        val,
        final_experts
    )

    components = ns["meta_components"](
        meta_model,
        final_frame
    )

    prediction, weights = ns["combine"](
        components,
        gara_config["Gate"],
        float(gara_config["Temperature"]),
        float(gara_config["Alpha"]),
        float(gara_config["Beta"])
    )

    np.testing.assert_allclose(
        weights.sum(axis=1),
        1.0,
        atol=1e-10
    )

    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()

    return prediction, len(augmented_oof)

# ============================================================
# 11. TRAIN LSTM FOR ONE SEED
# ============================================================

def train_lstm(seed):

    ns = lstm_namespace

    epochs, _ = ns["choose_epochs"](
        X_lstm,
        y_lstm,
        lstm_train_idx,
        lstm_config,
        seed
    )

    model, xs, ys, _ = ns["fit_fixed_epochs"](
        X_lstm,
        y_lstm,
        lstm_train_idx,
        lstm_config,
        epochs,
        seed
    )

    scaled = ns["transform_X"](
        X_lstm[lstm_val_idx],
        xs
    )

    prediction = ns["inverse_y"](
        model.predict(
            scaled,
            batch_size=64,
            verbose=0
        ),
        ys
    )

    del model

    tf.keras.backend.clear_session()
    gc.collect()

    return prediction, epochs

# ============================================================
# 12. REPRODUCIBILITY CHECK
# ============================================================

def check_original(model_key, prediction, atol=1e-4):

    saved = pd.read_csv(
        PRED / f"{model_key}_H1_validation_Predictions.csv",
        parse_dates=["date", "target_date"]
    )

    aligned = val[
        ["date", "target_date", "target"]
    ].merge(
        saved[
            ["date", "target_date", "Actual", "Predicted"]
        ],
        on=["date", "target_date"],
        validate="one_to_one"
    )

    assert len(aligned) == len(val)

    np.testing.assert_allclose(
        aligned.target,
        aligned.Actual,
        atol=1e-5
    )

    difference = np.max(
        np.abs(
            prediction - aligned.Predicted.to_numpy()
        )
    )

    passed = np.allclose(
        prediction,
        aligned.Predicted.to_numpy(),
        rtol=1e-5,
        atol=atol
    )

    print(
        f"{model_key} reproduction: "
        f"{'PASSED' if passed else 'MISMATCH'} | "
        f"Maximum difference={difference:.6f}"
    )

    return {
        "Model": model_key,
        "Passed": passed,
        "Maximum_Difference": difference
    }

# ============================================================
# 13. FIVE-RUN EXPERIMENT
# ============================================================

records = []
prediction_frames = []
reproduction_records = []

actual = val.target.to_numpy()

def record_result(
    name, prediction, seed, run,
    elapsed, epochs=np.nan,
    augmented_samples=np.nan
):

    result = {
        "Run": run,
        "Seed": seed,
        "Model": name,
        **metrics(actual, prediction),
        "Training_Time_Seconds": elapsed,
        "LSTM_Epochs": epochs,
        "Augmented_OOF_Samples": augmented_samples
    }

    records.append(result)

    frame = val[
        ["date", "target_date"]
    ].copy()

    frame["Run"] = run
    frame["Seed"] = seed
    frame["Model"] = name
    frame["Actual"] = actual
    frame["Predicted"] = prediction

    prediction_frames.append(frame)

    print(
        f"{name:20s} | "
        f"RMSE={result['RMSE']:.4f} | "
        f"MAE={result['MAE']:.4f} | "
        f"R2={result['R2']:.4f} | "
        f"Time={elapsed:.2f}s",
        flush=True
    )


for run, seed in enumerate(SEEDS, start=1):

    print("\n" + "=" * 75)
    print(f"RUN {run}/5 | RANDOM SEED = {seed}")
    print("=" * 75)

    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    # --------------------------------------------------------
    # Persistence
    # --------------------------------------------------------

    start = time.perf_counter()

    persistence_prediction = val.pm25_current.to_numpy()

    record_result(
        "Persistence",
        persistence_prediction,
        seed,
        run,
        time.perf_counter() - start
    )

    # --------------------------------------------------------
    # Ridge Regression
    # --------------------------------------------------------

    start = time.perf_counter()

    ridge = clone(ridge_artifact["model"])
    ridge_cols = ridge_artifact["feature_columns"]

    ridge.fit(
        train[ridge_cols],
        train.target
    )

    ridge_prediction = ridge.predict(
        val[ridge_cols]
    )

    record_result(
        "Ridge Regression",
        ridge_prediction,
        seed,
        run,
        time.perf_counter() - start
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    start = time.perf_counter()

    rf = clone(
        rf_artifact["model"]
    ).set_params(
        random_state=seed
    )

    rf_cols = rf_artifact["feature_columns"]

    rf.fit(
        train[rf_cols],
        train.target
    )

    rf_prediction = rf.predict(
        val[rf_cols]
    )

    record_result(
        "Random Forest",
        rf_prediction,
        seed,
        run,
        time.perf_counter() - start
    )

    # --------------------------------------------------------
    # GARA-Net V2
    # --------------------------------------------------------

    start = time.perf_counter()

    gara_prediction, augmented_count = train_gara(
        seed
    )

    record_result(
        "GARA-Net V2",
        gara_prediction,
        seed,
        run,
        time.perf_counter() - start,
        augmented_samples=augmented_count
    )

    # --------------------------------------------------------
    # LSTM
    # --------------------------------------------------------

    start = time.perf_counter()

    lstm_prediction, epochs = train_lstm(seed)

    record_result(
        "LSTM",
        lstm_prediction,
        seed,
        run,
        time.perf_counter() - start,
        epochs=epochs
    )

    # --------------------------------------------------------
    # Confirm seed 42 reproduces original models
    # --------------------------------------------------------

    if run == 1:

        checks = [
            ("Persistence", persistence_prediction),
            ("Ridge", ridge_prediction),
            ("Random_Forest", rf_prediction),
            ("GARA_Net_V2", gara_prediction),
            ("LSTM", lstm_prediction)
        ]

        for key, prediction in checks:

            reproduction_records.append(
                check_original(
                    key,
                    prediction,
                    atol=1e-3 if key == "LSTM" else 1e-4
                )
            )

        reproduction = pd.DataFrame(
            reproduction_records
        )

        reproduction.to_csv(
            TABLES / "01_reproduction_checks.csv",
            index=False
        )

        # Save first-run diagnostics before stopping
        # if any implementation mismatch is detected.

        pd.DataFrame(records).to_csv(
            TABLES / "02_run_checkpoint.csv",
            index=False
        )

        if not reproduction.Passed.all():

            raise RuntimeError(
                "Original model reproduction mismatch. "
                "Inspect 01_reproduction_checks.csv "
                "before continuing."
            )

    # --------------------------------------------------------
    # Save checkpoints after every completed run
    # --------------------------------------------------------

    pd.DataFrame(records).to_csv(
        TABLES / "02_run_checkpoint.csv",
        index=False
    )

    pd.concat(
        prediction_frames,
        ignore_index=True
    ).to_csv(
        TABLES / "03_prediction_checkpoint.csv",
        index=False
    )

    print(f"\nRun {run} completed and saved.")

# ============================================================
# 14. COMPLETE REPEATED EVALUATION RESULTS
# ============================================================

results = pd.DataFrame(records)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

assert len(results) == 25

assert len(predictions) == 25 * 304

assert results.groupby("Model").size().eq(5).all()

results.to_csv(
    TABLES / "04_all_run_metrics.csv",
    index=False
)

predictions.to_csv(
    TABLES / "05_all_validation_predictions.csv",
    index=False
)

# ============================================================
# 15. MEAN AND STANDARD DEVIATION
# ============================================================

summary = results.groupby(
    "Model", as_index=False
).agg(
    Runs=("Run", "count"),
    Mean_RMSE=("RMSE", "mean"),
    Std_RMSE=("RMSE", "std"),
    Mean_MAE=("MAE", "mean"),
    Std_MAE=("MAE", "std"),
    Mean_R2=("R2", "mean"),
    Std_R2=("R2", "std"),
    Mean_MAPE=("MAPE", "mean"),
    Std_MAPE=("MAPE", "std"),
    Mean_Training_Time=(
        "Training_Time_Seconds", "mean"
    ),
    Best_RMSE=("RMSE", "min"),
    Worst_RMSE=("RMSE", "max")
)

summary = summary.sort_values(
    "Mean_RMSE"
).reset_index(drop=True)

summary.insert(
    0,
    "Rank",
    np.arange(1, len(summary) + 1)
)

baseline_rmse = summary.loc[
    summary.Model == "Persistence",
    "Mean_RMSE"
].iloc[0]

rf_rmse = summary.loc[
    summary.Model == "Random Forest",
    "Mean_RMSE"
].iloc[0]

summary["Improvement_vs_Persistence_Percent"] = (
    100 * (1 - summary.Mean_RMSE / baseline_rmse)
)

summary["Improvement_vs_RF_Percent"] = (
    100 * (1 - summary.Mean_RMSE / rf_rmse)
)

summary.to_csv(
    TABLES / "06_repeated_evaluation_summary.csv",
    index=False
)

print("\n--- FIVE-RUN PERFORMANCE SUMMARY ---")

print(
    summary.round(4).to_string(index=False)
)

# ============================================================
# 16. PAIRED SEED COMPARISON
# ============================================================

paired = results.pivot(
    index=["Run", "Seed"],
    columns="Model",
    values="RMSE"
).reset_index()

paired["GARA_Improvement_vs_RF_Percent"] = (
    100 * (
        1 - paired["GARA-Net V2"]
        / paired["Random Forest"]
    )
)

paired["GARA_Beats_RF"] = (
    paired["GARA-Net V2"]
    < paired["Random Forest"]
)

paired.to_csv(
    TABLES / "07_paired_seed_comparison.csv",
    index=False
)

wins = int(paired.GARA_Beats_RF.sum())

print("\n--- PAIRED SEED COMPARISON ---")

print(paired.round(4).to_string(index=False))

print(
    "\nGARA-Net V2 beats Random Forest:",
    f"{wins}/5 runs"
)

# ============================================================
# 17. VISUALIZATIONS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

colors = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#DC2626"
}

def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Generated:", name)

# Figure 1: Mean RMSE and standard deviation

plt.figure(figsize=(10, 6))

plt.bar(
    summary.Model,
    summary.Mean_RMSE,
    yerr=summary.Std_RMSE,
    capsize=5,
    color=[
        colors[name] for name in summary.Model
    ]
)

plt.ylabel("Validation RMSE")
plt.title("Five-Run Validation RMSE: Mean ± SD")
plt.xticks(rotation=20)

save_figure("01_mean_rmse_std.png")

# Figure 2: RMSE across random seeds

plt.figure(figsize=(11, 6))

for name, group in results.groupby("Model"):

    plt.plot(
        group.Run,
        group.RMSE,
        marker="o",
        linewidth=2,
        label=name,
        color=colors[name]
    )

plt.xticks(range(1, 6))
plt.xlabel("Training repetition")
plt.ylabel("Validation RMSE")
plt.title("Forecast Accuracy Across Five Runs")
plt.legend()

save_figure("02_rmse_across_runs.png")

# Figure 3: RMSE distribution

plt.figure(figsize=(11, 6))

order = summary.Model.tolist()

plt.boxplot(
    [
        results.loc[
            results.Model == name, "RMSE"
        ].to_numpy()
        for name in order
    ],
    tick_labels=order
)

plt.ylabel("Validation RMSE")
plt.title("Repeated Training Performance Distribution")
plt.xticks(rotation=20)

save_figure("03_rmse_boxplot.png")

# Figure 4: Mean MAE

plt.figure(figsize=(10, 6))

plt.bar(
    summary.Model,
    summary.Mean_MAE,
    yerr=summary.Std_MAE,
    capsize=5,
    color=[
        colors[name] for name in summary.Model
    ]
)

plt.ylabel("Validation MAE")
plt.title("Five-Run Mean Absolute Error")
plt.xticks(rotation=20)

save_figure("04_mean_mae.png")

# Figure 5: Mean R-squared

plt.figure(figsize=(10, 6))

plt.bar(
    summary.Model,
    summary.Mean_R2,
    yerr=summary.Std_R2,
    capsize=5,
    color=[
        colors[name] for name in summary.Model
    ]
)

plt.ylabel("R-squared")
plt.title("Five-Run Coefficient of Determination")
plt.xticks(rotation=20)

save_figure("05_mean_r2.png")

# Figure 6: GARA-Net V2 vs RF

plt.figure(figsize=(9, 5))

improvements = paired[
    "GARA_Improvement_vs_RF_Percent"
]

plt.bar(
    paired.Run,
    improvements,
    color=[
        "#059669" if value >= 0 else "#DC2626"
        for value in improvements
    ]
)

plt.axhline(0, color="black", linewidth=1)
plt.xticks(range(1, 6))
plt.xlabel("Training repetition")
plt.ylabel("RMSE reduction (%)")
plt.title("GARA-Net V2 Improvement over Random Forest")

save_figure("06_gara_vs_rf.png")

# Figure 7: Training stability

plt.figure(figsize=(10, 6))

plt.bar(
    summary.Model,
    summary.Std_RMSE,
    color=[
        colors[name] for name in summary.Model
    ]
)

plt.ylabel("RMSE standard deviation")
plt.title("Sensitivity to Training Randomness")
plt.xticks(rotation=20)

save_figure("07_training_stability.png")

# ============================================================
# 18. FINAL OVERVIEW
# ============================================================

gara_row = summary.loc[
    summary.Model == "GARA-Net V2"
].iloc[0]

overview = {
    "Model": "GARA-Net V2",
    "Horizon_Days": 1,
    "Repeated_Runs": 5,
    "Validation_Samples_Per_Run": 304,
    "Mean_Validation_RMSE": gara_row.Mean_RMSE,
    "Std_Validation_RMSE": gara_row.Std_RMSE,
    "Mean_Validation_MAE": gara_row.Mean_MAE,
    "Mean_Validation_R2": gara_row.Mean_R2,
    "Mean_Validation_MAPE": gara_row.Mean_MAPE,
    "RMSE_Reduction_vs_RF_Percent":
        gara_row.Improvement_vs_RF_Percent,
    "RMSE_Reduction_vs_Persistence_Percent":
        gara_row.Improvement_vs_Persistence_Percent,
    "Wins_Against_RF": wins,
    "Original_Test_Results_Modified": False,
    "Original_Models_Overwritten": False,
    "Runtime_Minutes":
        (time.perf_counter() - START) / 60
}

pd.DataFrame([overview]).to_csv(
    TABLES / "08_final_overview.csv",
    index=False
)

print("\n" + "=" * 75)
print("STAGE 10A.2 COMPLETED SUCCESSFULLY")
print("=" * 75)

print(
    pd.Series(overview).to_string()
)

print("\nTables saved to:", TABLES)
print("Figures saved to:", FIGURES)
