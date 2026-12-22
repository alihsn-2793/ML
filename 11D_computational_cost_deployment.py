
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 11D - COMPUTATIONAL COST AND DEPLOYMENT FEASIBILITY
# ============================================================

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import ast
import gc
import sys
import time
import platform
import warnings

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import psutil
import tensorflow as tf

from scipy.special import softmax
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

TABLES = ROOT / "tables" / "Computational_Cost"
FIGURES = ROOT / "figures" / "Computational_Cost"

for folder in [TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

WARMUP_RUNS = 10
SINGLE_REPEATS = 100
BATCH_REPEATS = 20
LOAD_REPEATS = 3

BATCH_SIZES = [1, 7, 30, 100, 230]

MODEL_NAMES = [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V2"
]

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#D97706",
    "Random Forest": "#2563EB",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#059669"
}

PROCESS = psutil.Process(os.getpid())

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
print("STAGE 11D - COMPUTATIONAL COST AND DEPLOYMENT")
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


def rss_mb():

    return PROCESS.memory_info().rss / 1024**2


def rmse(actual, predicted):

    return np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


def package_version(package):

    try:
        return version(package)

    except Exception:
        return "Unavailable"


def summarize_latency(values):

    values = np.asarray(
        values,
        dtype=float
    )

    return {
        "Mean_ms": values.mean(),
        "Median_ms": np.median(values),
        "SD_ms": values.std(ddof=1),
        "Minimum_ms": values.min(),
        "Maximum_ms": values.max(),
        "P95_ms": np.percentile(values, 95),
        "P99_ms": np.percentile(values, 99)
    }


# ============================================================
# 3. HARDWARE AND SOFTWARE ENVIRONMENT
# ============================================================

hardware = pd.DataFrame([
    {
        "Property": "Operating system",
        "Value": platform.platform()
    },
    {
        "Property": "Processor",
        "Value": platform.processor()
    },
    {
        "Property": "Architecture",
        "Value": platform.machine()
    },
    {
        "Property": "Physical CPU cores",
        "Value": psutil.cpu_count(logical=False)
    },
    {
        "Property": "Logical CPU cores",
        "Value": psutil.cpu_count(logical=True)
    },
    {
        "Property": "Installed RAM GiB",
        "Value": round(
            psutil.virtual_memory().total / 1024**3,
            3
        )
    },
    {
        "Property": "Python",
        "Value": sys.version
    },
    {
        "Property": "TensorFlow visible GPUs",
        "Value": str(
            tf.config.list_physical_devices("GPU")
        )
    },
    {
        "Property": "Benchmark execution device",
        "Value": "CPU"
    }
])

for package in [
    "numpy",
    "pandas",
    "scikit-learn",
    "tensorflow",
    "joblib",
    "scipy",
    "matplotlib",
    "psutil"
]:

    hardware.loc[len(hardware)] = {
        "Property": package,
        "Value": package_version(package)
    }

save_table(
    hardware,
    "01_hardware_software_environment.csv"
)

print("\n--- HARDWARE AND SOFTWARE ---")

print(
    hardware.to_string(index=False)
)

# ============================================================
# 4. LOAD DATASETS
# ============================================================

dataset = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv",
    parse_dates=["date", "target_date"]
)

master = pd.read_csv(
    DATA / "Karachi_Master_Feature_Dataset.csv",
    parse_dates=["date"]
)

features = pd.read_csv(
    DATA / "Feature_Columns.csv"
)["Feature"].tolist()

dataset = dataset.sort_values(
    "date"
).reset_index(drop=True)

master = master.sort_values(
    "date"
).set_index("date")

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

assert master.index.is_unique

assert np.isfinite(
    test[features].to_numpy(dtype=float)
).all()

print("\nTraining samples:", len(train))
print("Validation samples:", len(validation))
print("Test samples:", len(test))

# ============================================================
# 5. MODEL ARTIFACT DEFINITIONS
# ============================================================

artifact_paths = {
    "Persistence": [],

    "Ridge Regression": [
        MODELS / "Ridge_H1_Model.joblib"
    ],

    "Random Forest": [
        MODELS / "Random_Forest_H1_Model.joblib"
    ],

    "LSTM": [
        MODELS / "LSTM_H1_Model.keras",
        MODELS / "LSTM_H1_Scalers.joblib"
    ],

    "GARA-Net V2": [
        MODELS / "GARA_Net_V2_H1_Model.joblib"
    ]
}

for name, paths in artifact_paths.items():

    for path in paths:

        assert path.exists(), (
            f"Missing model artifact: {path}"
        )


def load_artifact(name):

    if name == "Persistence":

        return None

    if name == "LSTM":

        with tf.device("/CPU:0"):

            model = tf.keras.models.load_model(
                artifact_paths[name][0],
                compile=False
            )

        scalers = joblib.load(
            artifact_paths[name][1]
        )

        return {
            "Model": model,
            "Scalers": scalers
        }

    return joblib.load(
        artifact_paths[name][0]
    )


# ============================================================
# 6. MODEL STORAGE REQUIREMENTS
# ============================================================

storage_rows = []
file_rows = []

for name, paths in artifact_paths.items():

    total_bytes = sum(
        path.stat().st_size
        for path in paths
    )

    storage_rows.append({
        "Model": name,
        "Artifact_Count": len(paths),
        "Size_Bytes": total_bytes,
        "Size_KiB": total_bytes / 1024,
        "Size_MiB": total_bytes / 1024**2
    })

    for path in paths:

        file_rows.append({
            "Model": name,
            "Artifact": path.name,
            "Size_Bytes": path.stat().st_size,
            "Size_MiB":
                path.stat().st_size / 1024**2
        })

storage = pd.DataFrame(storage_rows)

save_table(
    storage,
    "02_model_storage_requirements.csv"
)

save_table(
    pd.DataFrame(file_rows),
    "03_individual_artifact_sizes.csv"
)

# ============================================================
# 7. MODEL LOADING AND MEMORY BENCHMARK
# ============================================================
#
# Memory is measured in the shared Python process.
# These are approximate RSS changes, not isolated
# peak memory requirements.
#
# Loading times are warm-filesystem measurements.
# ============================================================

load_rows = []

print("\n--- MODEL LOADING BENCHMARK ---")

for name in MODEL_NAMES:

    for repeat in range(1, LOAD_REPEATS + 1):

        gc.collect()

        if name == "LSTM":
            tf.keras.backend.clear_session()

        before = rss_mb()

        t0 = time.perf_counter_ns()

        artifact = load_artifact(name)

        elapsed = (
            time.perf_counter_ns() - t0
        ) / 1e6

        after = rss_mb()

        load_rows.append({
            "Model": name,
            "Repeat": repeat,
            "Load_Time_ms": elapsed,
            "RSS_Before_MiB": before,
            "RSS_After_MiB": after,
            "RSS_Change_MiB": after - before
        })

        del artifact

        gc.collect()

    print("Completed loading benchmark:", name)

load_raw = pd.DataFrame(load_rows)

load_summary = load_raw.groupby(
    "Model",
    as_index=False
).agg(
    Mean_Load_Time_ms=("Load_Time_ms", "mean"),
    Median_Load_Time_ms=("Load_Time_ms", "median"),
    SD_Load_Time_ms=("Load_Time_ms", "std"),
    Mean_RSS_Change_MiB=("RSS_Change_MiB", "mean"),
    Maximum_RSS_Change_MiB=("RSS_Change_MiB", "max")
)

save_table(
    load_raw,
    "04_model_loading_raw.csv"
)

save_table(
    load_summary,
    "05_model_loading_summary.csv"
)

# ============================================================
# 8. LOAD FROZEN MODELS FOR INFERENCE
# ============================================================

tf.keras.backend.clear_session()

gc.collect()

shared_memory_before = rss_mb()

artifacts = {}

for name in MODEL_NAMES:

    artifacts[name] = load_artifact(name)

shared_memory_after = rss_mb()

rf_artifact = artifacts["Random Forest"]

ridge_artifact = artifacts["Ridge Regression"]

lstm_artifact = artifacts["LSTM"]

gara_artifact = artifacts["GARA-Net V2"]

rf_model = rf_artifact["model"]

rf_features = rf_artifact["feature_columns"]

ridge_model = ridge_artifact["model"]

ridge_features = ridge_artifact["feature_columns"]

lstm_model = lstm_artifact["Model"]

lstm_scalers = lstm_artifact["Scalers"]

lstm_features = lstm_scalers["features"]

sequence_length = int(
    lstm_scalers["sequence_length"]
)

x_scaler = lstm_scalers["x_scaler"]

y_scaler = lstm_scalers["y_scaler"]

experts = gara_artifact["Experts"]

meta_model = gara_artifact["Meta_Model"]

config = gara_artifact["Configuration"]

expert_names = meta_model["Experts"]

assert sequence_length == 7
assert expert_names == ["RF", "Ridge"]

print("\nAll frozen models loaded.")

# ============================================================
# 9. RECOVER ORIGINAL GARA-NET V2 INFERENCE
# ============================================================

source_path = SCRIPT_DIR / "09_gara_net.py"

assert source_path.exists(), (
    "Original Stage 9B script is required."
)

tree = ast.parse(
    source_path.read_text(
        encoding="utf-8-sig"
    )
)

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
        f"Missing original definition: {name}"
    )

meta_components = namespace["meta_components"]

combine = namespace["combine"]

print("Original GARA-Net V2 inference recovered.")

# ============================================================
# 10. MODEL PREDICTION FUNCTIONS
# ============================================================

def predict_persistence(frame):

    return frame["pm25_current"].to_numpy(
        dtype=float
    )


def predict_ridge(frame):

    return ridge_model.predict(
        frame[ridge_features]
    )


def predict_rf(frame):

    return rf_model.predict(
        frame[rf_features]
    )


def predict_gara(frame):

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
        float(config["Temperature"]),
        float(config["Alpha"]),
        float(config["Beta"])
    )

    return np.asarray(prediction).reshape(-1)


# ============================================================
# 11. LSTM SEQUENCE PREPARATION
# ============================================================
#
# Use consecutive calendar days ending at the
# forecast origin, not merely consecutive
# eligible forecasting rows.
# ============================================================

def prepare_lstm_sequences(frame):

    sequences = []

    for origin in frame["date"]:

        dates = pd.date_range(
            end=origin,
            periods=sequence_length,
            freq="D"
        )

        sequence = master.loc[
            dates,
            lstm_features
        ].to_numpy(dtype=float)

        assert sequence.shape == (
            sequence_length,
            len(lstm_features)
        )

        assert np.isfinite(sequence).all()

        sequences.append(sequence)

    return np.asarray(
        sequences,
        dtype=np.float32
    )


def predict_lstm_sequences(sequences):

    n, steps, dimensions = sequences.shape

    scaled = x_scaler.transform(
        sequences.reshape(
            -1,
            dimensions
        )
    ).reshape(
        n,
        steps,
        dimensions
    ).astype(np.float32)

    with tf.device("/CPU:0"):

        prediction = lstm_model(
            scaled,
            training=False
        ).numpy()

    prediction = y_scaler.inverse_transform(
        prediction.reshape(-1, 1)
    ).reshape(-1)

    return np.maximum(
        prediction,
        0
    )


def predict_lstm(frame):

    sequences = prepare_lstm_sequences(
        frame
    )

    return predict_lstm_sequences(
        sequences
    )


PREDICTORS = {
    "Persistence": predict_persistence,
    "Ridge Regression": predict_ridge,
    "Random Forest": predict_rf,
    "LSTM": predict_lstm,
    "GARA-Net V2": predict_gara
}

# ============================================================
# 12. VERIFY PREDICTION REPRODUCTION
# ============================================================

reproduction_rows = []
accuracy_rows = []

print("\n--- PREDICTION REPRODUCTION ---")

for split_name, frame in [
    ("validation", validation),
    ("test", test)
]:

    reference = pd.read_csv(
        ROOT / "tables"
        / "Statistical_Significance"
        / f"01_aligned_{split_name}_predictions.csv",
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

        tolerance = (
            0.01 if name == "LSTM" else 1e-5
        )

        passed = difference <= tolerance

        reproduction_rows.append({
            "Model": name,
            "Split": split_name,
            "Samples": len(frame),
            "Maximum_Prediction_Difference":
                difference,
            "Tolerance": tolerance,
            "Status": "PASS" if passed else "FAIL"
        })

        accuracy_rows.append({
            "Model": name,
            "Split": split_name,
            "Samples": len(frame),
            "RMSE": rmse(
                frame["target"],
                predicted
            ),
            "MAE": mean_absolute_error(
                frame["target"],
                predicted
            ),
            "R2": r2_score(
                frame["target"],
                predicted
            )
        })

reproduction = pd.DataFrame(
    reproduction_rows
)

accuracy = pd.DataFrame(
    accuracy_rows
)

save_table(
    reproduction,
    "06_prediction_reproduction.csv"
)

save_table(
    accuracy,
    "07_verified_model_accuracy.csv"
)

print(
    reproduction.round(8).to_string(index=False)
)

assert reproduction["Status"].eq("PASS").all(), (
    "Prediction reproduction failed. "
    "Stop before computational benchmarking."
)

# ============================================================
# 13. MODEL STRUCTURAL COMPLEXITY
# ============================================================

complexity_rows = []


def inspect_estimator(
    model_name,
    component,
    estimator
):

    row = {
        "Model": model_name,
        "Component": component,
        "Estimator_Type":
            type(estimator).__name__,
        "Trees": 0,
        "Tree_Nodes": 0,
        "Maximum_Tree_Depth": 0,
        "Linear_Coefficients": 0,
        "Linear_Intercepts": 0,
        "Scaler_Statistics": 0,
        "Neural_Parameters": 0
    }

    if hasattr(estimator, "steps"):

        for _, step in estimator.steps:

            for attribute in [
                "mean_",
                "scale_",
                "var_"
            ]:

                value = getattr(
                    step,
                    attribute,
                    None
                )

                if value is not None:

                    row["Scaler_Statistics"] += (
                        np.asarray(value).size
                    )

        estimator = estimator.steps[-1][1]

        row["Estimator_Type"] = (
            type(estimator).__name__
        )

    if hasattr(estimator, "coef_"):

        row["Linear_Coefficients"] = (
            np.asarray(estimator.coef_).size
        )

        row["Linear_Intercepts"] = (
            np.asarray(estimator.intercept_).size
        )

    if hasattr(estimator, "estimators_"):

        trees = np.asarray(
            estimator.estimators_,
            dtype=object
        ).reshape(-1)

        trees = [
            tree for tree in trees
            if hasattr(tree, "tree_")
        ]

        row["Trees"] = len(trees)

        row["Tree_Nodes"] = sum(
            tree.tree_.node_count
            for tree in trees
        )

        if trees:

            row["Maximum_Tree_Depth"] = max(
                tree.tree_.max_depth
                for tree in trees
            )

    # Histogram Gradient Boosting.
    # Private attributes are used for inspection
    # only, not for prediction.

    if hasattr(estimator, "_predictors"):

        predictors = [
            tree
            for iteration in estimator._predictors
            for tree in iteration
        ]

        row["Trees"] = len(predictors)

        row["Tree_Nodes"] = sum(
            len(tree.nodes)
            for tree in predictors
        )

        depths = []

        for tree in predictors:

            if "depth" in tree.nodes.dtype.names:

                depths.append(
                    int(tree.nodes["depth"].max())
                )

        if depths:

            row["Maximum_Tree_Depth"] = max(
                depths
            )

    if isinstance(
        estimator,
        tf.keras.Model
    ):

        row["Neural_Parameters"] = (
            estimator.count_params()
        )

    return row


complexity_rows.append(
    inspect_estimator(
        "Persistence",
        "Previous observation",
        None
    )
)

complexity_rows.append(
    inspect_estimator(
        "Ridge Regression",
        "Ridge estimator",
        ridge_model
    )
)

complexity_rows.append(
    inspect_estimator(
        "Random Forest",
        "Forest estimator",
        rf_model
    )
)

complexity_rows.append(
    inspect_estimator(
        "LSTM",
        "Neural network",
        lstm_model
    )
)

for name in expert_names:

    complexity_rows.append(
        inspect_estimator(
            "GARA-Net V2",
            f"Expert: {name}",
            experts[name]["Model"]
        )
    )

error_models = meta_model["Error_Models"]

if isinstance(error_models, dict):

    error_items = error_models.items()

else:

    error_items = zip(
        expert_names,
        error_models
    )

for name, estimator in error_items:

    complexity_rows.append(
        inspect_estimator(
            "GARA-Net V2",
            f"Error learner: {name}",
            estimator
        )
    )

complexity_rows.append(
    inspect_estimator(
        "GARA-Net V2",
        "Residual learner",
        meta_model["Residual_Model"]
    )
)

complexity = pd.DataFrame(
    complexity_rows
)

complexity_summary = complexity.groupby(
    "Model",
    as_index=False
).agg(
    Components=("Component", "count"),
    Trees=("Trees", "sum"),
    Tree_Nodes=("Tree_Nodes", "sum"),
    Maximum_Tree_Depth=(
        "Maximum_Tree_Depth", "max"
    ),
    Linear_Coefficients=(
        "Linear_Coefficients", "sum"
    ),
    Linear_Intercepts=(
        "Linear_Intercepts", "sum"
    ),
    Scaler_Statistics=(
        "Scaler_Statistics", "sum"
    ),
    Neural_Parameters=(
        "Neural_Parameters", "sum"
    )
)

save_table(
    complexity,
    "08_component_complexity.csv"
)

save_table(
    complexity_summary,
    "09_model_complexity_summary.csv"
)

# ============================================================
# 14. PREPARE BENCHMARK INPUTS
# ============================================================
#
# All models receive identical test forecast origins.
#
# Primary inference timings exclude feature generation
# and LSTM calendar-sequence assembly.
#
# Feature selection, scaling, expert prediction,
# gating and residual correction remain included.
# ============================================================

test_sequences = prepare_lstm_sequences(
    test
)

assert test_sequences.shape == (
    230,
    sequence_length,
    len(lstm_features)
)

rng = np.random.default_rng(SEED)

single_indices = rng.integers(
    0,
    len(test),
    size=SINGLE_REPEATS
)

single_frames = [
    test.iloc[[index]].copy()
    for index in single_indices
]

single_sequences = [
    test_sequences[index:index + 1]
    for index in single_indices
]

batch_inputs = {}

for batch_size in BATCH_SIZES:

    batches = []

    for repeat in range(BATCH_REPEATS):

        indices = rng.choice(
            len(test),
            size=batch_size,
            replace=False
        )

        batches.append((
            test.iloc[indices].copy(),
            test_sequences[indices]
        ))

    batch_inputs[batch_size] = batches


def benchmark_predict(
    name,
    frame,
    sequences
):

    if name == "LSTM":

        return predict_lstm_sequences(
            sequences
        )

    return PREDICTORS[name](frame)


# ============================================================
# 15. SINGLE-SAMPLE INFERENCE BENCHMARK
# ============================================================

single_rows = []

print("\n--- SINGLE-SAMPLE INFERENCE ---")

for name in MODEL_NAMES:

    for _ in range(WARMUP_RUNS):

        benchmark_predict(
            name,
            single_frames[0],
            single_sequences[0]
        )

    gc.collect()

    memory_before = rss_mb()

    for repeat in range(SINGLE_REPEATS):

        frame = single_frames[repeat]

        sequences = single_sequences[repeat]

        t0 = time.perf_counter_ns()

        predicted = benchmark_predict(
            name,
            frame,
            sequences
        )

        elapsed = (
            time.perf_counter_ns() - t0
        ) / 1e6

        assert len(predicted) == 1

        single_rows.append({
            "Model": name,
            "Repeat": repeat + 1,
            "Origin_Date": frame["date"].iloc[0],
            "Latency_ms": elapsed,
            "Prediction": float(predicted[0])
        })

    memory_after = rss_mb()

    print(
        f"{name}: completed "
        f"{SINGLE_REPEATS} predictions; "
        f"RSS change = "
        f"{memory_after-memory_before:.3f} MiB",
        flush=True
    )

single_raw = pd.DataFrame(single_rows)

single_summary_rows = []

for name, group in single_raw.groupby(
    "Model"
):

    row = {
        "Model": name,
        "Repeats": len(group)
    }

    row.update(
        summarize_latency(
            group["Latency_ms"]
        )
    )

    single_summary_rows.append(row)

single_summary = pd.DataFrame(
    single_summary_rows
)

save_table(
    single_raw,
    "10_single_inference_raw.csv"
)

save_table(
    single_summary,
    "11_single_inference_summary.csv"
)

# ============================================================
# 16. BATCH INFERENCE BENCHMARK
# ============================================================

batch_rows = []

print("\n--- BATCH INFERENCE BENCHMARK ---")

for name in MODEL_NAMES:

    for batch_size in BATCH_SIZES:

        first_frame, first_sequence = (
            batch_inputs[batch_size][0]
        )

        for _ in range(3):

            benchmark_predict(
                name,
                first_frame,
                first_sequence
            )

        for repeat, (
            frame,
            sequences
        ) in enumerate(
            batch_inputs[batch_size],
            start=1
        ):

            t0 = time.perf_counter_ns()

            predicted = benchmark_predict(
                name,
                frame,
                sequences
            )

            elapsed = (
                time.perf_counter_ns() - t0
            ) / 1e6

            assert len(predicted) == batch_size

            batch_rows.append({
                "Model": name,
                "Batch_Size": batch_size,
                "Repeat": repeat,
                "Latency_ms": elapsed,
                "Latency_Per_Forecast_ms":
                    elapsed / batch_size,
                "Forecasts_Per_Second":
                    batch_size * 1000 / elapsed
            })

        print(
            name,
            "| Batch:",
            batch_size,
            "| Completed",
            flush=True
        )

batch_raw = pd.DataFrame(batch_rows)

batch_summary_rows = []

for (name, size), group in batch_raw.groupby(
    ["Model", "Batch_Size"]
):

    row = {
        "Model": name,
        "Batch_Size": size,
        "Repeats": len(group)
    }

    row.update(
        summarize_latency(
            group["Latency_ms"]
        )
    )

    row["Mean_ms_Per_Forecast"] = (
        group["Latency_Per_Forecast_ms"].mean()
    )

    row["Aggregate_Forecasts_Per_Second"] = (
        size * len(group) * 1000
        / group["Latency_ms"].sum()
    )

    batch_summary_rows.append(row)

batch_summary = pd.DataFrame(
    batch_summary_rows
)

save_table(
    batch_raw,
    "12_batch_inference_raw.csv"
)

save_table(
    batch_summary,
    "13_batch_inference_summary.csv"
)

# ============================================================
# 17. INFERENCE MEMORY OBSERVATIONS
# ============================================================
#
# These are RSS snapshots, not peak allocations.
# All five models are resident in the same process.
# ============================================================

memory_rows = []

for name in MODEL_NAMES:

    gc.collect()

    before = rss_mb()

    predicted = benchmark_predict(
        name,
        test,
        test_sequences
    )

    after = rss_mb()

    memory_rows.append({
        "Model": name,
        "Batch_Size": len(test),
        "RSS_Before_MiB": before,
        "RSS_After_MiB": after,
        "RSS_Change_MiB": after - before,
        "Measurement_Type":
            "Shared-process RSS snapshot"
    })

memory = pd.DataFrame(memory_rows)

save_table(
    memory,
    "14_inference_memory_observations.csv"
)

# ============================================================
# 18. LSTM SEQUENCE ASSEMBLY OVERHEAD
# ============================================================

sequence_rows = []

for size in BATCH_SIZES:

    frame = test.iloc[:size].copy()

    for repeat in range(1, 11):

        t0 = time.perf_counter_ns()

        sequences = prepare_lstm_sequences(
            frame
        )

        elapsed = (
            time.perf_counter_ns() - t0
        ) / 1e6

        sequence_rows.append({
            "Batch_Size": size,
            "Repeat": repeat,
            "Sequence_Assembly_ms": elapsed
        })

sequence_raw = pd.DataFrame(
    sequence_rows
)

sequence_summary = sequence_raw.groupby(
    "Batch_Size",
    as_index=False
).agg(
    Mean_Sequence_Assembly_ms=(
        "Sequence_Assembly_ms", "mean"
    ),
    Median_Sequence_Assembly_ms=(
        "Sequence_Assembly_ms", "median"
    ),
    SD_Sequence_Assembly_ms=(
        "Sequence_Assembly_ms", "std"
    )
)

save_table(
    sequence_raw,
    "15_LSTM_sequence_assembly_raw.csv"
)

save_table(
    sequence_summary,
    "16_LSTM_sequence_assembly_summary.csv"
)

# ============================================================
# 19. RECOVER PREVIOUS TRAINING TIME MEASUREMENTS
# ============================================================
#
# Stage 10A.2 measured five repeated runs.
#
# Do not invent missing training times.
# Do not retrain or overwrite the original models.
# ============================================================

training_path = (
    ROOT / "tables"
    / "Repeated_Evaluation"
    / "04_all_run_metrics.csv"
)

training_summary = pd.DataFrame({
    "Model": MODEL_NAMES,
    "Mean_Training_Time_s": np.nan,
    "SD_Training_Time_s": np.nan,
    "Training_Runs": 0
})

training_status = "Unavailable"

if training_path.exists():

    previous_runs = pd.read_csv(
        training_path
    )

    print(
        "\nStage 10A.2 columns:",
        previous_runs.columns.tolist()
    )

    def normalize_column(name):

        return "".join(
            character.lower()
            for character in str(name)
            if character.isalnum()
        )

    time_candidates = []

    for column in previous_runs.columns:

        normalized = normalize_column(column)

        if (
            ("training" in normalized
             or "train" in normalized
             or "fit" in normalized)
            and
            ("time" in normalized
             or "second" in normalized)
        ):

            time_candidates.append(column)

    preferred = [
        "Training_Time_s",
        "Training_Time_Seconds",
        "Train_Time_s",
        "Training_Seconds",
        "Fit_Time_s",
        "Fit_Seconds"
    ]

    time_column = next(
        (
            column for column in preferred
            if column in previous_runs.columns
        ),
        None
    )

    if (
        time_column is None
        and len(time_candidates) == 1
    ):

        time_column = time_candidates[0]

    if (
        "Model" in previous_runs.columns
        and time_column is not None
    ):

        previous_runs[time_column] = pd.to_numeric(
            previous_runs[time_column],
            errors="coerce"
        )

        training_summary = previous_runs.groupby(
            "Model",
            as_index=False
        ).agg(
            Mean_Training_Time_s=(
                time_column, "mean"
            ),
            SD_Training_Time_s=(
                time_column, "std"
            ),
            Training_Runs=(
                time_column, "count"
            )
        )

        training_status = (
            "Recovered from Stage 10A.2: "
            + time_column
        )

    else:

        training_status = (
            "Review Stage 10A.2 timing columns: "
            + str(time_candidates)
        )

training_summary["Timing_Source"] = (
    training_status
)

save_table(
    training_summary,
    "17_previous_training_time_summary.csv"
)

print("\nTraining time source:", training_status)

# ============================================================
# 20. ACCURACY-EFFICIENCY COMPARISON
# ============================================================

validation_accuracy = accuracy.loc[
    accuracy["Split"].eq("validation"),
    ["Model", "RMSE", "MAE", "R2"]
].rename(columns={
    "RMSE": "Validation_RMSE",
    "MAE": "Validation_MAE",
    "R2": "Validation_R2"
})

test_accuracy = accuracy.loc[
    accuracy["Split"].eq("test"),
    ["Model", "RMSE", "MAE", "R2"]
].rename(columns={
    "RMSE": "Test_RMSE",
    "MAE": "Test_MAE",
    "R2": "Test_R2"
})

large_batch = batch_summary.loc[
    batch_summary["Batch_Size"].eq(230),
    [
        "Model",
        "Mean_ms",
        "Mean_ms_Per_Forecast",
        "Aggregate_Forecasts_Per_Second"
    ]
].rename(columns={
    "Mean_ms": "Batch_230_Mean_ms",
    "Mean_ms_Per_Forecast":
        "Batch_230_ms_Per_Forecast",
    "Aggregate_Forecasts_Per_Second":
        "Batch_230_Forecasts_Per_Second"
})

comparison = (
    validation_accuracy
    .merge(test_accuracy, on="Model")
    .merge(storage, on="Model")
    .merge(
        single_summary[[
            "Model",
            "Mean_ms",
            "Median_ms",
            "P95_ms"
        ]],
        on="Model"
    )
    .merge(large_batch, on="Model")
    .merge(load_summary, on="Model")
    .merge(
        training_summary,
        on="Model",
        how="left"
    )
    .merge(
        complexity_summary,
        on="Model"
    )
)

comparison = comparison.rename(columns={
    "Mean_ms": "Single_Mean_ms",
    "Median_ms": "Single_Median_ms",
    "P95_ms": "Single_P95_ms"
})

baseline_rmse = comparison.loc[
    comparison["Model"].eq("Persistence"),
    "Test_RMSE"
].iloc[0]

comparison["Test_RMSE_Improvement_Percent"] = (
    100
    * (
        baseline_rmse
        - comparison["Test_RMSE"]
    )
    / baseline_rmse
)

# Model inference only.
# Excludes acquisition and feature generation.

comparison["Daily_Inference_Time_s"] = (
    comparison["Single_Mean_ms"] / 1000
)

comparison["Annual_Inference_Time_s"] = (
    comparison["Daily_Inference_Time_s"] * 365
)

comparison["Under_One_Second_P95"] = (
    comparison["Single_P95_ms"] < 1000
)

comparison["Under_100_MiB_Artifact"] = (
    comparison["Size_MiB"] < 100
)

comparison = comparison.sort_values(
    "Test_RMSE"
).reset_index(drop=True)

save_table(
    comparison,
    "18_complete_accuracy_efficiency_comparison.csv"
)

# ============================================================
# 21. PARETO FRONTIER ANALYSIS
# ============================================================
#
# A model is dominated if another model has
# no greater cost and no greater error, with
# a strict improvement in at least one.
# ============================================================

def pareto_flags(frame, error_column, cost_column):

    values = frame[[
        error_column,
        cost_column
    ]].to_numpy(dtype=float)

    flags = []

    for i, point in enumerate(values):

        dominated = False

        for j, alternative in enumerate(values):

            if i == j:
                continue

            if (
                np.all(alternative <= point)
                and np.any(alternative < point)
            ):

                dominated = True
                break

        flags.append(not dominated)

    return flags


pareto = comparison[[
    "Model",
    "Validation_RMSE",
    "Test_RMSE",
    "Single_Median_ms",
    "Single_P95_ms",
    "Size_MiB"
]].copy()

pareto["Validation_Latency_Pareto"] = (
    pareto_flags(
        pareto,
        "Validation_RMSE",
        "Single_Median_ms"
    )
)

pareto["Validation_Storage_Pareto"] = (
    pareto_flags(
        pareto,
        "Validation_RMSE",
        "Size_MiB"
    )
)

pareto["Test_Latency_Pareto"] = (
    pareto_flags(
        pareto,
        "Test_RMSE",
        "Single_Median_ms"
    )
)

pareto["Test_Storage_Pareto"] = (
    pareto_flags(
        pareto,
        "Test_RMSE",
        "Size_MiB"
    )
)

save_table(
    pareto,
    "19_pareto_frontier_analysis.csv"
)

# ============================================================
# 22. GARA-NET V2 VERSUS RANDOM FOREST
# ============================================================

gara = comparison.loc[
    comparison["Model"].eq("GARA-Net V2")
].iloc[0]

rf = comparison.loc[
    comparison["Model"].eq("Random Forest")
].iloc[0]

tradeoff_rows = []

for metric in [
    "Validation_RMSE",
    "Test_RMSE",
    "Size_MiB",
    "Single_Mean_ms",
    "Single_Median_ms",
    "Single_P95_ms",
    "Batch_230_Mean_ms",
    "Batch_230_Forecasts_Per_Second",
    "Mean_Load_Time_ms",
    "Mean_Training_Time_s",
    "Trees",
    "Tree_Nodes"
]:

    rf_value = float(rf[metric])

    gara_value = float(gara[metric])

    ratio = (
        gara_value / rf_value
        if np.isfinite(rf_value)
        and rf_value != 0
        else np.nan
    )

    tradeoff_rows.append({
        "Metric": metric,
        "Random_Forest": rf_value,
        "GARA_Net_V2": gara_value,
        "GARA_to_RF_Ratio": ratio,
        "GARA_Percent_Change":
            100 * (ratio - 1)
    })

tradeoff = pd.DataFrame(
    tradeoff_rows
)

save_table(
    tradeoff,
    "20_GARA_vs_RF_computational_tradeoff.csv"
)

# ============================================================
# 23. DEPLOYMENT FEASIBILITY
# ============================================================
#
# The latency and storage limits below are illustrative
# engineering budgets, not official regulatory limits.
# ============================================================

deployment = comparison[[
    "Model",
    "Single_P95_ms",
    "Size_MiB",
    "Daily_Inference_Time_s",
    "Annual_Inference_Time_s",
    "Under_One_Second_P95",
    "Under_100_MiB_Artifact"
]].copy()

deployment["Illustrative_Budget_Passed"] = (
    deployment["Under_One_Second_P95"]
    & deployment["Under_100_MiB_Artifact"]
)

deployment["Deployment_Assessment"] = np.where(
    deployment["Illustrative_Budget_Passed"],
    "Meets illustrative model-level CPU budget",
    "Review computational requirements"
)

deployment["Forecast_Horizon_Days"] = 1

deployment["Forecasts_Per_Day"] = 1

deployment["Budget_Latency_ms"] = 1000

deployment["Budget_Storage_MiB"] = 100

save_table(
    deployment,
    "21_deployment_feasibility.csv"
)

# ============================================================
# 24. DEPLOYMENT REQUIREMENTS AND LIMITATIONS
# ============================================================

requirements = pd.DataFrame([
    {
        "Component": "Data ingestion",
        "Requirement":
            "Daily PM2.5 and eight weather variables",
        "Status":
            "External acquisition not benchmarked"
    },
    {
        "Component": "Historical state",
        "Requirement":
            "Historical observations and seasonal "
            "imputation statistics",
        "Status":
            "Required for causal GASI preprocessing"
    },
    {
        "Component": "Feature engineering",
        "Requirement":
            "At least 30 previous calendar days "
            "plus current origin for lag features",
        "Status":
            "107 engineered features"
    },
    {
        "Component": "Model inference",
        "Requirement":
            "Frozen RF, Ridge, gate and residual learner",
        "Status":
            "CPU benchmark completed"
    },
    {
        "Component": "Warning decision",
        "Requirement":
            "Validation-calibrated GARA threshold "
            "approximately 156.9914",
        "Status":
            "Research threshold; not regulatory"
    },
    {
        "Component": "Missing observations",
        "Requirement":
            "Track gap duration and data reliability",
        "Status":
            "Extended gaps reduce confidence"
    },
    {
        "Component": "Model drift",
        "Requirement":
            "Monitor errors when genuine targets arrive",
        "Status":
            "Future operational validation required"
    },
    {
        "Component": "Extreme pollution",
        "Requirement":
            "Flag high uncertainty and missed peaks",
        "Status":
            "Known forecasting limitation"
    },
    {
        "Component": "Model updates",
        "Requirement":
            "Chronological retraining and validation",
        "Status":
            "No automatic retraining implemented"
    },
    {
        "Component": "Public communication",
        "Requirement":
            "Verify PM2.5 units and official warning rules",
        "Status":
            "Required before public deployment"
    }
])

save_table(
    requirements,
    "22_deployment_requirements.csv"
)

# ============================================================
# 25. FIGURES
# ============================================================

def model_bar(
    frame,
    column,
    ylabel,
    title,
    filename,
    log_scale=False
):

    frame = frame.set_index(
        "Model"
    ).reindex(
        MODEL_NAMES
    ).reset_index()

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        frame["Model"],
        frame[column],
        color=[
            COLORS[name]
            for name in frame["Model"]
        ]
    )

    plt.bar_label(
        bars,
        fmt="%.3g",
        padding=4
    )

    if log_scale:
        plt.yscale("log")

    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=15, ha="right")
    plt.margins(y=0.15)

    save_figure(filename)


# Figure 1: Storage

model_bar(
    comparison,
    "Size_MiB",
    "Serialized artifact size (MiB)",
    "Model Storage Requirements",
    "01_model_storage.png"
)

# Figure 2: Loading time

model_bar(
    comparison,
    "Mean_Load_Time_ms",
    "Mean loading time (ms)",
    "Model Loading Time",
    "02_model_loading_time.png"
)

# Figure 3: Single inference mean

model_bar(
    comparison,
    "Single_Mean_ms",
    "Mean inference latency (ms, log scale)",
    "Single-Forecast Inference Latency",
    "03_single_inference_latency.png",
    log_scale=True
)

# Figure 4: P95 inference

model_bar(
    comparison,
    "Single_P95_ms",
    "95th-percentile latency (ms, log scale)",
    "Single-Forecast P95 Latency",
    "04_P95_inference_latency.png",
    log_scale=True
)

# Figure 5: Latency distribution

plt.figure(figsize=(11, 7))

data = [
    single_raw.loc[
        single_raw["Model"].eq(name),
        "Latency_ms"
    ].to_numpy()
    for name in MODEL_NAMES
]

boxes = plt.boxplot(
    data,
    tick_labels=MODEL_NAMES,
    patch_artist=True,
    showfliers=True
)

for box, name in zip(
    boxes["boxes"],
    MODEL_NAMES
):

    box.set_facecolor(
        COLORS[name]
    )

    box.set_alpha(0.65)

plt.yscale("log")
plt.ylabel("Inference latency (ms, log scale)")
plt.title("Distribution of Single-Forecast Latency")
plt.xticks(rotation=15, ha="right")

save_figure("05_latency_distribution.png")

# Figure 6: Batch latency scaling

plt.figure(figsize=(10, 6))

for name in MODEL_NAMES:

    group = batch_summary.loc[
        batch_summary["Model"].eq(name)
    ].sort_values("Batch_Size")

    plt.plot(
        group["Batch_Size"],
        group["Mean_ms"],
        marker="o",
        linewidth=2,
        color=COLORS[name],
        label=name
    )

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Batch size")
plt.ylabel("Mean batch latency (ms)")
plt.title("Inference Latency versus Batch Size")
plt.legend()

save_figure("06_batch_latency_scaling.png")

# Figure 7: Batch throughput

plt.figure(figsize=(10, 6))

for name in MODEL_NAMES:

    group = batch_summary.loc[
        batch_summary["Model"].eq(name)
    ].sort_values("Batch_Size")

    plt.plot(
        group["Batch_Size"],
        group["Aggregate_Forecasts_Per_Second"],
        marker="o",
        linewidth=2,
        color=COLORS[name],
        label=name
    )

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Batch size")
plt.ylabel("Forecasts per second")
plt.title("Batch Inference Throughput")
plt.legend()

save_figure("07_batch_throughput.png")

# Figure 8: Accuracy versus latency

for split_name in ["Validation", "Test"]:

    plt.figure(figsize=(10, 7))

    for _, row in comparison.iterrows():

        name = row["Model"]

        plt.scatter(
            row["Single_Median_ms"],
            row[f"{split_name}_RMSE"],
            s=120,
            color=COLORS[name],
            edgecolor="black"
        )

        plt.annotate(
            name,
            (
                row["Single_Median_ms"],
                row[f"{split_name}_RMSE"]
            ),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=9
        )

    plt.xscale("log")
    plt.xlabel("Median inference latency (ms)")
    plt.ylabel(f"{split_name} RMSE")

    plt.title(
        f"{split_name}: Accuracy-Latency Trade-off"
    )

    save_figure(
        f"08_accuracy_latency_{split_name.lower()}.png"
    )

# Figure 9: Accuracy versus storage

plt.figure(figsize=(10, 7))

for _, row in comparison.iterrows():

    name = row["Model"]

    plt.scatter(
        row["Size_MiB"],
        row["Test_RMSE"],
        s=120,
        color=COLORS[name],
        edgecolor="black"
    )

    plt.annotate(
        name,
        (
            row["Size_MiB"],
            row["Test_RMSE"]
        ),
        xytext=(5, 8),
        textcoords="offset points",
        fontsize=9
    )

plt.xscale(
    "symlog",
    linthresh=0.001
)

plt.xlabel("Artifact size (MiB, symlog scale)")
plt.ylabel("Test RMSE")
plt.title("Accuracy-Storage Trade-off")

save_figure("09_accuracy_storage_tradeoff.png")

# Figure 10: Training time

if comparison["Mean_Training_Time_s"].notna().all():

    model_bar(
        comparison,
        "Mean_Training_Time_s",
        "Mean training time (seconds)",
        "Training Time Across Five Previous Runs",
        "10_training_time.png"
    )

# Figure 11: Tree complexity

tree_models = comparison.loc[
    comparison["Trees"] > 0
].copy()

plt.figure(figsize=(9, 6))

bars = plt.bar(
    tree_models["Model"],
    tree_models["Tree_Nodes"],
    color=[
        COLORS[name]
        for name in tree_models["Model"]
    ]
)

plt.bar_label(
    bars,
    fmt="%.0f",
    padding=4
)

plt.ylabel("Total tree nodes")
plt.title("Tree-Based Model Structural Complexity")
plt.margins(y=0.15)

save_figure("11_tree_complexity.png")

# Figure 12: GARA component complexity

gara_components = complexity.loc[
    complexity["Model"].eq("GARA-Net V2")
].copy()

plt.figure(figsize=(10, 6))

plt.barh(
    gara_components["Component"],
    gara_components["Tree_Nodes"],
    color="#059669"
)

plt.xlabel("Number of tree nodes")
plt.title("GARA-Net V2: Tree-Based Component Complexity")

save_figure("12_GARA_component_complexity.png")

# Figure 13: LSTM sequence assembly

plt.figure(figsize=(9, 6))

plt.errorbar(
    sequence_summary["Batch_Size"],
    sequence_summary["Mean_Sequence_Assembly_ms"],
    yerr=sequence_summary["SD_Sequence_Assembly_ms"],
    marker="o",
    capsize=4,
    color="#9333EA"
)

plt.xlabel("Batch size")
plt.ylabel("Sequence assembly time (ms)")
plt.title("LSTM Calendar Sequence Assembly Overhead")

save_figure("13_LSTM_sequence_assembly.png")

# Figure 14: Loading RSS change

model_bar(
    comparison,
    "Mean_RSS_Change_MiB",
    "Mean observed RSS change (MiB)",
    "Model Loading: Shared-Process Memory Change",
    "14_loading_memory_change.png"
)

# Figure 15: Daily inference cost

model_bar(
    comparison,
    "Annual_Inference_Time_s",
    "Annual model inference time (seconds)",
    "Projected Annual Inference Cost: One Forecast Daily",
    "15_annual_inference_cost.png"
)

# Figure 16: Relative GARA/RF computational cost

selected_metrics = [
    "Size_MiB",
    "Single_Median_ms",
    "Single_P95_ms",
    "Batch_230_Mean_ms",
    "Mean_Load_Time_ms",
    "Mean_Training_Time_s"
]

plot_tradeoff = tradeoff.loc[
    tradeoff["Metric"].isin(selected_metrics)
    & tradeoff["GARA_to_RF_Ratio"].notna()
].copy()

plt.figure(figsize=(10, 6))

plt.barh(
    plot_tradeoff["Metric"],
    plot_tradeoff["GARA_to_RF_Ratio"],
    color="#059669"
)

plt.axvline(
    1,
    color="black",
    linestyle="--",
    label="Random Forest reference"
)

plt.xlabel("GARA-Net V2 / Random Forest cost ratio")
plt.title("Relative Computational Cost of GARA-Net V2")
plt.legend()

save_figure("16_GARA_RF_cost_ratio.png")

# ============================================================
# 26. INTEGRITY CHECKS
# ============================================================

checks = []


def check(name, condition):

    checks.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL"
    })


check(
    "All original predictions reproduced",
    reproduction["Status"].eq("PASS").all()
)

check(
    "All five models evaluated",
    set(comparison["Model"]) == set(MODEL_NAMES)
)

check(
    "Correct single inference experiment count",
    len(single_raw)
    == len(MODEL_NAMES) * SINGLE_REPEATS
)

check(
    "Correct batch inference experiment count",
    len(batch_raw)
    == len(MODEL_NAMES)
    * len(BATCH_SIZES)
    * BATCH_REPEATS
)

check(
    "Correct model loading experiment count",
    len(load_raw)
    == len(MODEL_NAMES) * LOAD_REPEATS
)

check(
    "All single latencies positive",
    single_raw["Latency_ms"].gt(0).all()
)

check(
    "All batch latencies positive",
    batch_raw["Latency_ms"].gt(0).all()
)

check(
    "Finite single inference results",
    np.isfinite(
        single_raw["Prediction"]
    ).all()
)

check(
    "Finite throughput measurements",
    np.isfinite(
        batch_raw["Forecasts_Per_Second"]
    ).all()
)

check(
    "All storage measurements nonnegative",
    storage["Size_Bytes"].ge(0).all()
)

check(
    "Persistence requires no trained artifact",
    storage.loc[
        storage["Model"].eq("Persistence"),
        "Size_Bytes"
    ].iloc[0] == 0
)

check(
    "LSTM parameter count positive",
    complexity_summary.loc[
        complexity_summary["Model"].eq("LSTM"),
        "Neural_Parameters"
    ].iloc[0] > 0
)

check(
    "Random Forest tree count positive",
    complexity_summary.loc[
        complexity_summary["Model"].eq("Random Forest"),
        "Trees"
    ].iloc[0] > 0
)

check(
    "Correct LSTM calendar sequence length",
    test_sequences.shape[1] == 7
)

check(
    "All five deployment assessments generated",
    len(deployment) == 5
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "23_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all()

# ============================================================
# 27. FINAL RESULTS
# ============================================================

print("\n--- MODEL STORAGE REQUIREMENTS ---")

print(
    storage.round(5).to_string(index=False)
)

print("\n--- MODEL LOADING TIME ---")

print(
    load_summary.round(4).to_string(index=False)
)

print("\n--- STRUCTURAL COMPLEXITY ---")

print(
    complexity.round(4).to_string(index=False)
)

print("\n--- SINGLE INFERENCE LATENCY ---")

print(
    single_summary.round(5).to_string(index=False)
)

print("\n--- BATCH INFERENCE PERFORMANCE ---")

print(
    batch_summary.round(5).to_string(index=False)
)

print("\n--- PREVIOUS TRAINING TIME ---")

print(
    training_summary.round(5).to_string(index=False)
)

print("\n--- LSTM SEQUENCE ASSEMBLY ---")

print(
    sequence_summary.round(5).to_string(index=False)
)

print("\n--- ACCURACY-EFFICIENCY LEADERBOARD ---")

print(
    comparison[[
        "Model",
        "Validation_RMSE",
        "Test_RMSE",
        "Size_MiB",
        "Mean_Training_Time_s",
        "Single_Median_ms",
        "Single_P95_ms",
        "Batch_230_Forecasts_Per_Second"
    ]].round(5).to_string(index=False)
)

print("\n--- PARETO FRONTIER ANALYSIS ---")

print(
    pareto.round(5).to_string(index=False)
)

print("\n--- GARA-NET V2 VS RANDOM FOREST ---")

print(
    tradeoff.round(5).to_string(index=False)
)

print("\n--- DEPLOYMENT FEASIBILITY ---")

print(
    deployment.round(5).to_string(index=False)
)

# ============================================================
# 28. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{
    "Forecast_Horizon_Days": 1,
    "Models_Evaluated": len(MODEL_NAMES),
    "Single_Inference_Experiments": len(single_raw),
    "Batch_Inference_Experiments": len(batch_raw),
    "Model_Loading_Experiments": len(load_raw),
    "Batch_Sizes": str(BATCH_SIZES),
    "Single_Repeats_Per_Model": SINGLE_REPEATS,
    "Batch_Repeats_Per_Size": BATCH_REPEATS,
    "GARA_Test_RMSE": gara["Test_RMSE"],
    "GARA_Storage_MiB": gara["Size_MiB"],
    "GARA_Median_Latency_ms":
        gara["Single_Median_ms"],
    "GARA_P95_Latency_ms":
        gara["Single_P95_ms"],
    "GARA_Batch_230_Throughput":
        gara["Batch_230_Forecasts_Per_Second"],
    "GARA_Mean_Training_Time_s":
        gara["Mean_Training_Time_s"],
    "Shared_RSS_Before_Model_Loading_MiB":
        shared_memory_before,
    "Shared_RSS_After_Model_Loading_MiB":
        shared_memory_after,
    "Training_Time_Source": training_status,
    "Models_Meeting_Illustrative_Budget":
        int(
            deployment[
                "Illustrative_Budget_Passed"
            ].sum()
        ),
    "Integrity_Checks_Passed":
        int(integrity["Status"].eq("PASS").sum()),
    "Models_Retrained": False,
    "Architecture_Changed": False,
    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "24_final_computational_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 11D COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print("\nTables:", TABLES)
print("Figures:", FIGURES)

print("\nSCIENTIFIC NOTES:")

print(
    "1. All models were evaluated using "
    "their original frozen artifacts."
)

print(
    "2. TensorFlow inference was explicitly "
    "placed on CPU."
)

print(
    "3. Original estimator parallelism "
    "settings were retained."
)

print(
    "4. Inference latency excludes data "
    "acquisition and feature generation."
)

print(
    "5. LSTM sequence assembly was "
    "benchmarked separately."
)

print(
    "6. Loading times are warm-filesystem "
    "measurements."
)

print(
    "7. RSS measurements are shared-process "
    "snapshots, not isolated peak memory."
)

print(
    "8. Storage excludes Python, libraries, "
    "source code and historical datasets."
)

print(
    "9. Persistence has no trained artifact "
    "but still requires input observations."
)

print(
    "10. Previous training times exclude "
    "the complete hyperparameter search."
)

print(
    "11. Tree nodes, coefficients and neural "
    "parameters are not directly equivalent."
)

print(
    "12. The deployment budgets are illustrative "
    "engineering assumptions."
)

print(
    "13. Operational deployment requires "
    "unit verification, monitoring and "
    "prospective validation."
)

print(
    "14. No model selection or architecture "
    "modification was performed."
)
