
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 10B - STATISTICAL SIGNIFICANCE TESTING
# ============================================================
#
# Statistical methods:
# 1. Diebold-Mariano test
# 2. Calendar-aware HAC variance estimation
# 3. Holm multiple-comparison correction
# 4. Paired circular block bootstrap
# 5. Confidence intervals
# 6. Effect-size analysis
# 7. Forecast bias analysis
# 8. Error autocorrelation
# 9. Monthly performance analysis
# 10. Cumulative loss differential
#
# No model retraining.
# No modification of original predictions.
# ============================================================

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t, norm
from statsmodels.stats.multitest import multipletests

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore", category=FutureWarning)

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

PRED = ROOT / "predictions"

TABLES = ROOT / "tables" / "Statistical_Significance"

FIGURES = ROOT / "figures" / "Statistical_Significance"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
ALPHA = 0.05
HORIZON = 1

BOOTSTRAP_REPETITIONS = 10000

BLOCK_LENGTHS = [7, 14, 30]
PRIMARY_BLOCK_LENGTH = 14

HAC_LAGS = [0, 7, 14, 30]
PRIMARY_HAC_LAG = 7

SPLITS = ["validation", "test"]

EXPECTED_COUNTS = {
    "validation": 304,
    "test": 230
}

PROPOSED = "GARA-Net V2"

MODEL_FILES = {
    "Persistence": "Persistence",
    "Ridge Regression": "Ridge",
    "Random Forest": "Random_Forest",
    "LSTM": "LSTM",
    "GARA-Net V2": "GARA_Net_V2"
}

REFERENCES = [
    name for name in MODEL_FILES
    if name != PROPOSED
]

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#DC2626"
}

EXPECTED_RMSE = {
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

plt.style.use("seaborn-v0_8-whitegrid")

print("=" * 85)
print("STAGE 10B - STATISTICAL SIGNIFICANCE TESTING")
print("=" * 85)

print("Forecast horizon:", HORIZON, "day")
print("Significance level:", ALPHA)
print("Bootstrap repetitions:", BOOTSTRAP_REPETITIONS)
print("Bootstrap block lengths:", BLOCK_LENGTHS)
print("HAC lags:", HAC_LAGS)

# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def save_table(data, filename):

    path = TABLES / filename

    data.to_csv(path, index=False)

    print("Saved table:", filename)


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved figure:", filename)


def rmse(actual, predicted):

    return np.sqrt(
        mean_squared_error(actual, predicted)
    )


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

        "RMSE": rmse(actual, predicted),

        "MSE": mean_squared_error(
            actual, predicted
        ),

        "R2": r2_score(
            actual, predicted
        ),

        "MAPE": (
            100 * np.mean(
                np.abs(
                    error[nonzero] / actual[nonzero]
                )
            )
            if nonzero.any()
            else np.nan
        ),

        "Mean_Bias_Error": np.mean(error),

        "Error_SD": np.std(error, ddof=1),

        "Median_Absolute_Error":
            np.median(np.abs(error)),

        "P95_Absolute_Error":
            np.percentile(np.abs(error), 95),

        "Maximum_Absolute_Error":
            np.max(np.abs(error))
    }


# ============================================================
# 3. LOAD ORIGINAL MODEL PREDICTIONS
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
        (p for p in candidates if p.exists()),
        None
    )

    if path is None:

        raise FileNotFoundError(
            f"Predictions not found: {model}, {split}"
        )

    df = pd.read_csv(path)

    if "split" in df.columns:

        df = df[
            df["split"]
            .astype(str)
            .str.lower()
            .eq(split)
        ].copy()

    required = [
        "date",
        "target_date",
        "Actual",
        "Predicted"
    ]

    missing = set(required) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    df = df[required].copy()

    df["date"] = pd.to_datetime(df["date"])

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df = df.sort_values(
        "target_date"
    ).reset_index(drop=True)

    assert len(df) == EXPECTED_COUNTS[split], (
        f"Unexpected sample count: {model}, {split}"
    )

    assert df["date"].is_unique

    assert df["target_date"].is_unique

    assert (
        df["target_date"] - df["date"]
    ).eq(
        pd.Timedelta(days=HORIZON)
    ).all()

    assert np.isfinite(
        df[["Actual", "Predicted"]]
        .to_numpy(dtype=float)
    ).all()

    return df


# ============================================================
# 4. ALIGN ALL MODELS ON IDENTICAL DATES
# ============================================================

aligned_data = {}

print("\n--- PREDICTION ALIGNMENT ---")

for split in SPLITS:

    aligned = None

    for model in MODEL_FILES:

        df = load_predictions(model, split)

        if aligned is None:

            aligned = df.rename(
                columns={"Predicted": model}
            )

        else:

            df = df.rename(columns={
                "Actual": "Reference_Actual",
                "Predicted": model
            })

            aligned = aligned.merge(
                df,
                on=["date", "target_date"],
                how="inner",
                validate="one_to_one"
            )

            np.testing.assert_allclose(
                aligned["Actual"],
                aligned["Reference_Actual"],
                rtol=1e-8,
                atol=1e-6
            )

            aligned = aligned.drop(
                columns="Reference_Actual"
            )

    assert len(aligned) == EXPECTED_COUNTS[split]

    assert aligned["target_date"].is_unique

    assert aligned.notna().all().all()

    aligned = aligned.sort_values(
        "target_date"
    ).reset_index(drop=True)

    aligned_data[split] = aligned

    save_table(
        aligned,
        f"01_aligned_{split}_predictions.csv"
    )

    print(
        f"{split.upper()}: "
        f"{len(aligned)} identical evaluation samples"
    )

    # Confirm reproduction of original results.

    for model in MODEL_FILES:

        value = rmse(
            aligned["Actual"],
            aligned[model]
        )

        expected = EXPECTED_RMSE[split][model]

        assert np.isclose(
            value,
            expected,
            atol=0.005,
            rtol=0
        ), (
            f"RMSE mismatch: {model}, {split}, "
            f"Actual={value}, Expected={expected}"
        )

        print(
            f"  {model:20s} "
            f"RMSE={value:.4f} | VERIFIED"
        )


# ============================================================
# 5. COMPLETE PERFORMANCE METRICS
# ============================================================

performance_rows = []

for split, df in aligned_data.items():

    for model in MODEL_FILES:

        performance_rows.append({
            "Split": split,
            "Model": model,

            **calculate_metrics(
                df["Actual"],
                df[model]
            )
        })

performance = pd.DataFrame(
    performance_rows
)

save_table(
    performance,
    "02_complete_performance.csv"
)

print("\n--- VERIFIED MODEL PERFORMANCE ---")

print(
    performance[[
        "Split",
        "Model",
        "Samples",
        "MAE",
        "RMSE",
        "R2",
        "MAPE",
        "Mean_Bias_Error"
    ]].round(4).to_string(index=False)
)


# ============================================================
# 6. CALENDAR-AWARE HAC VARIANCE
# ============================================================
#
# HAC = Heteroskedasticity and Autocorrelation Consistent.
#
# Missing calendar dates are retained as gaps.
# They contribute no observed loss to the variance estimate.
#
# This avoids treating observations separated by missing days
# as if they were consecutive daily observations.
# ============================================================

def calendar_hac_variance(
    values,
    dates,
    max_lag
):

    values = np.asarray(
        values,
        dtype=float
    )

    dates = pd.DatetimeIndex(dates)

    series = pd.Series(
        values,
        index=dates
    ).sort_index().asfreq("D")

    observed = series.notna()

    n = int(observed.sum())

    if n < 2:

        return np.nan

    mean_value = series.mean()

    centered = (
        series - mean_value
    ).fillna(0).to_numpy()

    max_lag = min(
        int(max_lag),
        len(centered) - 1
    )

    variance_sum = np.dot(
        centered,
        centered
    )

    for lag in range(1, max_lag + 1):

        bartlett_weight = (
            1 - lag / (max_lag + 1)
        )

        covariance_sum = np.dot(
            centered[lag:],
            centered[:-lag]
        )

        variance_sum += (
            2
            * bartlett_weight
            * covariance_sum
        )

    variance_mean = variance_sum / n**2

    return max(
        float(variance_mean),
        0.0
    )


# ============================================================
# 7. DIEBOLD-MARIANO TEST
# ============================================================
#
# Loss differential:
#
# d = Reference loss - Proposed loss
#
# Positive mean differential favors GARA-Net V2.
#
# H0: Equal expected forecasting loss.
# H1: Different expected forecasting loss.
#
# HLN finite-sample correction is applied.
# With calendar gaps and HAC estimation, inference is
# approximate rather than an exact finite-sample test.
# ============================================================

def diebold_mariano(
    actual,
    reference,
    proposed,
    dates,
    loss="squared",
    hac_lag=7,
    horizon=1
):

    actual = np.asarray(actual, dtype=float)

    reference = np.asarray(
        reference, dtype=float
    )

    proposed = np.asarray(
        proposed, dtype=float
    )

    reference_error = actual - reference

    proposed_error = actual - proposed

    if loss == "squared":

        reference_loss = reference_error**2
        proposed_loss = proposed_error**2

    elif loss == "absolute":

        reference_loss = np.abs(reference_error)
        proposed_loss = np.abs(proposed_error)

    else:

        raise ValueError("Unknown loss function")

    differential = (
        reference_loss - proposed_loss
    )

    n = len(differential)

    mean_differential = differential.mean()

    variance = calendar_hac_variance(
        differential,
        dates,
        hac_lag
    )

    if not np.isfinite(variance) or variance <= 0:

        return {
            "Samples": n,
            "Mean_Loss_Differential":
                mean_differential,
            "HAC_SE": np.nan,
            "DM_Statistic": np.nan,
            "DM_HLN_Statistic": np.nan,
            "Normal_P_Value": np.nan,
            "P_Value": np.nan
        }

    standard_error = np.sqrt(variance)

    dm_statistic = (
        mean_differential / standard_error
    )

    correction = np.sqrt(
        (
            n + 1
            - 2 * horizon
            + horizon * (horizon - 1) / n
        ) / n
    )

    dm_hln = dm_statistic * correction

    normal_p = 2 * norm.sf(
        abs(dm_statistic)
    )

    p_value = 2 * t.sf(
        abs(dm_hln),
        df=n - 1
    )

    return {
        "Samples": n,

        "Mean_Loss_Differential":
            mean_differential,

        "HAC_SE": standard_error,

        "DM_Statistic": dm_statistic,

        "DM_HLN_Statistic": dm_hln,

        "Normal_P_Value": normal_p,

        "P_Value": p_value
    }


# ============================================================
# 8. RUN ALL DIEBOLD-MARIANO SPECIFICATIONS
# ============================================================

dm_rows = []

print("\n--- DIEBOLD-MARIANO TESTS ---")

for split, df in aligned_data.items():

    for reference in REFERENCES:

        for loss in ["squared", "absolute"]:

            for hac_lag in HAC_LAGS:

                result = diebold_mariano(
                    actual=df["Actual"],
                    reference=df[reference],
                    proposed=df[PROPOSED],
                    dates=df["target_date"],
                    loss=loss,
                    hac_lag=hac_lag,
                    horizon=HORIZON
                )

                dm_rows.append({
                    "Split": split,

                    "Proposed_Model": PROPOSED,

                    "Reference_Model": reference,

                    "Loss": loss,

                    "HAC_Lag": hac_lag,

                    **result
                })

dm_results = pd.DataFrame(dm_rows)

assert len(dm_results) == 64


# ============================================================
# 9. HOLM MULTIPLE-COMPARISON CORRECTION
# ============================================================
#
# Correction is applied across four reference models
# separately for each split, loss and HAC specification.
# ============================================================

dm_results["Holm_Adjusted_P"] = np.nan

for _, group in dm_results.groupby(
    ["Split", "Loss", "HAC_Lag"]
):

    valid = group["P_Value"].notna()

    if not valid.any():

        continue

    # Undefined tests are conservatively included as p=1
    # in the correction family.

    p_values = group["P_Value"].fillna(
        1.0
    ).to_numpy()

    adjusted = multipletests(
        p_values,
        alpha=ALPHA,
        method="holm"
    )[1]

    adjusted = pd.Series(
        adjusted,
        index=group.index
    )

    dm_results.loc[
        group.index[valid],
        "Holm_Adjusted_P"
    ] = adjusted.loc[
        group.index[valid]
    ]


def dm_conclusion(row):

    p = row["Holm_Adjusted_P"]

    differential = row[
        "Mean_Loss_Differential"
    ]

    if not np.isfinite(p):

        return "Undefined"

    if p >= ALPHA:

        return "Inconclusive"

    if differential > 0:

        return "GARA-Net V2 Superior"

    if differential < 0:

        return "Reference Superior"

    return "Inconclusive"


dm_results["Conclusion"] = dm_results.apply(
    dm_conclusion,
    axis=1
)

dm_results["Significant"] = (
    dm_results["Holm_Adjusted_P"] < ALPHA
)

save_table(
    dm_results,
    "03_all_DM_tests.csv"
)

primary_dm = dm_results[
    dm_results["Loss"].eq("squared")
    & dm_results["HAC_Lag"].eq(
        PRIMARY_HAC_LAG
    )
].copy()

assert len(primary_dm) == 8

save_table(
    primary_dm,
    "04_primary_DM_results.csv"
)

print("\n--- PRIMARY DIEBOLD-MARIANO RESULTS ---")

print(
    primary_dm[[
        "Split",
        "Reference_Model",
        "Mean_Loss_Differential",
        "DM_HLN_Statistic",
        "P_Value",
        "Holm_Adjusted_P",
        "Conclusion"
    ]].round(6).to_string(index=False)
)


# ============================================================
# 10. PAIRED CIRCULAR CALENDAR BLOCK BOOTSTRAP
# ============================================================
#
# Both models are resampled using identical calendar blocks.
#
# Missing dates remain missing and are excluded from the
# calculation within each resampled sequence.
#
# Positive RMSE difference favors GARA-Net V2.
# ============================================================

def paired_block_bootstrap(
    actual,
    reference,
    proposed,
    dates,
    block_length,
    repetitions,
    seed
):

    frame = pd.DataFrame({
        "Actual": np.asarray(actual, dtype=float),

        "Reference":
            np.asarray(reference, dtype=float),

        "Proposed":
            np.asarray(proposed, dtype=float)

    }, index=pd.DatetimeIndex(dates))

    frame = frame.sort_index().asfreq("D")

    reference_error = (
        frame["Actual"] - frame["Reference"]
    ).to_numpy()

    proposed_error = (
        frame["Actual"] - frame["Proposed"]
    ).to_numpy()

    calendar_size = len(frame)

    blocks_required = int(
        np.ceil(calendar_size / block_length)
    )

    rng = np.random.default_rng(seed)

    rmse_differences = []

    mae_differences = []

    relative_improvements = []

    offsets = np.arange(block_length)

    for _ in range(repetitions):

        starts = rng.integers(
            0,
            calendar_size,
            size=blocks_required
        )

        indices = (
            starts[:, None] + offsets[None, :]
        ) % calendar_size

        indices = indices.ravel()[
            :calendar_size
        ]

        er = reference_error[indices]

        ep = proposed_error[indices]

        valid = (
            np.isfinite(er)
            & np.isfinite(ep)
        )

        if valid.sum() < 2:

            continue

        er = er[valid]
        ep = ep[valid]

        reference_rmse = np.sqrt(
            np.mean(er**2)
        )

        proposed_rmse = np.sqrt(
            np.mean(ep**2)
        )

        reference_mae = np.mean(
            np.abs(er)
        )

        proposed_mae = np.mean(
            np.abs(ep)
        )

        rmse_differences.append(
            reference_rmse - proposed_rmse
        )

        mae_differences.append(
            reference_mae - proposed_mae
        )

        if reference_rmse > 0:

            relative_improvements.append(
                100 * (
                    1 - proposed_rmse
                    / reference_rmse
                )
            )

    rd = np.asarray(rmse_differences)

    md = np.asarray(mae_differences)

    ri = np.asarray(relative_improvements)

    lower = 100 * ALPHA / 2

    upper = 100 * (1 - ALPHA / 2)

    actual_rmse_difference = (
        rmse(actual, reference)
        - rmse(actual, proposed)
    )

    ci_low, ci_high = np.percentile(
        rd,
        [lower, upper]
    )

    if ci_low > 0:

        conclusion = "GARA-Net V2 Superior"

    elif ci_high < 0:

        conclusion = "Reference Superior"

    else:

        conclusion = "Inconclusive"

    return {
        "Block_Length": block_length,

        "Requested_Repetitions": repetitions,

        "Valid_Repetitions": len(rd),

        "Calendar_Days": calendar_size,

        "Observed_Samples": len(actual),

        "Observed_RMSE_Difference":
            actual_rmse_difference,

        "Bootstrap_Mean_RMSE_Difference":
            rd.mean(),

        "RMSE_Difference_SD":
            rd.std(ddof=1),

        "RMSE_CI_Lower": ci_low,

        "RMSE_CI_Upper": ci_high,

        "Bootstrap_Mean_MAE_Difference":
            md.mean(),

        "MAE_CI_Lower":
            np.percentile(md, lower),

        "MAE_CI_Upper":
            np.percentile(md, upper),

        "Mean_RMSE_Reduction_Percent":
            ri.mean(),

        "Reduction_CI_Lower":
            np.percentile(ri, lower),

        "Reduction_CI_Upper":
            np.percentile(ri, upper),

        # Descriptive bootstrap proportion, not a p-value.

        "Bootstrap_Positive_Fraction":
            np.mean(rd > 0),

        "Bootstrap_Conclusion": conclusion
    }


bootstrap_rows = []

experiment_id = 0

print("\n--- PAIRED BLOCK BOOTSTRAPPING ---")

for split, df in aligned_data.items():

    for reference in REFERENCES:

        for block_length in BLOCK_LENGTHS:

            experiment_id += 1

            result = paired_block_bootstrap(
                actual=df["Actual"],
                reference=df[reference],
                proposed=df[PROPOSED],
                dates=df["target_date"],
                block_length=block_length,
                repetitions=BOOTSTRAP_REPETITIONS,
                seed=SEED + experiment_id
            )

            bootstrap_rows.append({
                "Split": split,

                "Proposed_Model": PROPOSED,

                "Reference_Model": reference,

                **result
            })

            print(
                f"[{experiment_id:02d}/24] "
                f"{split:10s} | "
                f"{reference:20s} | "
                f"Block={block_length:2d} | "
                f"Difference="
                f"{result['Observed_RMSE_Difference']:.4f} | "
                f"CI=["
                f"{result['RMSE_CI_Lower']:.4f}, "
                f"{result['RMSE_CI_Upper']:.4f}]",
                flush=True
            )

bootstrap_results = pd.DataFrame(
    bootstrap_rows
)

assert len(bootstrap_results) == 24

save_table(
    bootstrap_results,
    "05_block_bootstrap_results.csv"
)

primary_bootstrap = bootstrap_results[
    bootstrap_results["Block_Length"].eq(
        PRIMARY_BLOCK_LENGTH
    )
].copy()


# ============================================================
# 11. EFFECT-SIZE ANALYSIS
# ============================================================

effect_rows = []

for split, df in aligned_data.items():

    actual = df["Actual"].to_numpy()

    proposed = df[PROPOSED].to_numpy()

    proposed_error = proposed - actual

    proposed_rmse = np.sqrt(
        np.mean(proposed_error**2)
    )

    proposed_mae = np.mean(
        np.abs(proposed_error)
    )

    proposed_mse = np.mean(
        proposed_error**2
    )

    for reference in REFERENCES:

        reference_error = (
            df[reference].to_numpy() - actual
        )

        reference_rmse = np.sqrt(
            np.mean(reference_error**2)
        )

        reference_mae = np.mean(
            np.abs(reference_error)
        )

        reference_mse = np.mean(
            reference_error**2
        )

        absolute_difference = (
            np.abs(reference_error)
            - np.abs(proposed_error)
        )

        squared_difference = (
            reference_error**2
            - proposed_error**2
        )

        sd = absolute_difference.std(ddof=1)

        cohen_dz = (
            absolute_difference.mean() / sd
            if sd > 0
            else np.nan
        )

        ties = np.isclose(
            absolute_difference,
            0,
            atol=1e-8,
            rtol=0
        )

        wins = (
            (absolute_difference > 0)
            & ~ties
        )

        losses = (
            (absolute_difference < 0)
            & ~ties
        )

        effect_rows.append({
            "Split": split,

            "Reference_Model": reference,

            "Reference_RMSE": reference_rmse,

            "GARA_RMSE": proposed_rmse,

            "RMSE_Difference":
                reference_rmse - proposed_rmse,

            "RMSE_Reduction_Percent":
                100 * (
                    1 - proposed_rmse
                    / reference_rmse
                ),

            "MAE_Difference":
                reference_mae - proposed_mae,

            "MAE_Reduction_Percent":
                100 * (
                    1 - proposed_mae
                    / reference_mae
                ),

            "MSE_Reduction_Percent":
                100 * (
                    1 - proposed_mse
                    / reference_mse
                ),

            "Mean_Absolute_Loss_Difference":
                absolute_difference.mean(),

            "Mean_Squared_Loss_Difference":
                squared_difference.mean(),

            "Paired_Cohen_Dz_Absolute_Loss":
                cohen_dz,

            "GARA_Wins": int(wins.sum()),

            "Reference_Wins": int(losses.sum()),

            "Ties": int(ties.sum()),

            "GARA_Win_Percent":
                100 * wins.mean()
        })

effect_sizes = pd.DataFrame(effect_rows)

save_table(
    effect_sizes,
    "06_effect_size_analysis.csv"
)

print("\n--- EFFECT-SIZE ANALYSIS ---")

print(
    effect_sizes[[
        "Split",
        "Reference_Model",
        "RMSE_Difference",
        "RMSE_Reduction_Percent",
        "MAE_Reduction_Percent",
        "GARA_Win_Percent"
    ]].round(4).to_string(index=False)
)


# ============================================================
# 12. FORECAST BIAS ANALYSIS
# ============================================================
#
# Error = Predicted - Actual
#
# Positive bias: Overprediction.
# Negative bias: Underprediction.
# ============================================================

bias_rows = []

for split, df in aligned_data.items():

    for model in MODEL_FILES:

        error = (
            df[model] - df["Actual"]
        ).to_numpy()

        bias = error.mean()

        variance = calendar_hac_variance(
            error,
            df["target_date"],
            PRIMARY_HAC_LAG
        )

        se = np.sqrt(variance)

        if np.isfinite(se) and se > 0:

            statistic = bias / se

            p_value = 2 * norm.sf(
                abs(statistic)
            )

            ci_low = bias - norm.ppf(
                1 - ALPHA / 2
            ) * se

            ci_high = bias + norm.ppf(
                1 - ALPHA / 2
            ) * se

        else:

            statistic = np.nan
            p_value = np.nan
            ci_low = np.nan
            ci_high = np.nan

        bias_rows.append({
            "Split": split,

            "Model": model,

            "Mean_Bias_Error": bias,

            "HAC_SE": se,

            "Z_Statistic": statistic,

            "P_Value": p_value,

            "CI_Lower": ci_low,

            "CI_Upper": ci_high,

            "Overprediction_Percent":
                100 * np.mean(error > 0),

            "Underprediction_Percent":
                100 * np.mean(error < 0)
        })

bias_results = pd.DataFrame(bias_rows)

bias_results["Holm_Adjusted_P"] = np.nan

for _, group in bias_results.groupby("Split"):

    valid = group["P_Value"].notna()

    if valid.any():

        adjusted = multipletests(
            group["P_Value"].fillna(1.0),
            alpha=ALPHA,
            method="holm"
        )[1]

        adjusted = pd.Series(
            adjusted,
            index=group.index
        )

        bias_results.loc[
            group.index[valid],
            "Holm_Adjusted_P"
        ] = adjusted.loc[
            group.index[valid]
        ]


def bias_conclusion(row):

    p = row["Holm_Adjusted_P"]

    if not np.isfinite(p):

        return "Undefined"

    if p >= ALPHA:

        return "No Significant Bias Detected"

    if row["Mean_Bias_Error"] > 0:

        return "Significant Overprediction"

    return "Significant Underprediction"


bias_results["Conclusion"] = (
    bias_results.apply(
        bias_conclusion,
        axis=1
    )
)

save_table(
    bias_results,
    "07_forecast_bias.csv"
)


# ============================================================
# 13. CALENDAR-AWARE ERROR AUTOCORRELATION
# ============================================================

acf_rows = []

for split, df in aligned_data.items():

    for model in MODEL_FILES:

        error = pd.Series(
            (
                df[model] - df["Actual"]
            ).to_numpy(),

            index=pd.DatetimeIndex(
                df["target_date"]
            )
        ).sort_index().asfreq("D")

        for lag in range(1, 31):

            paired = pd.concat(
                [
                    error.rename("Current"),
                    error.shift(lag).rename("Lagged")
                ],
                axis=1
            ).dropna()

            if len(paired) >= 3:

                correlation = paired[
                    "Current"
                ].corr(
                    paired["Lagged"]
                )

            else:

                correlation = np.nan

            acf_rows.append({
                "Split": split,

                "Model": model,

                "Lag_Days": lag,

                "Available_Pairs": len(paired),

                "Error_Autocorrelation":
                    correlation
            })

acf_results = pd.DataFrame(acf_rows)

save_table(
    acf_results,
    "08_error_autocorrelation.csv"
)


# ============================================================
# 14. CUMULATIVE SQUARED-LOSS DIFFERENTIAL
# ============================================================
#
# Increasing positive cumulative loss differential means
# that GARA-Net V2 has accumulated lower squared error.
# ============================================================

cumulative_frames = []

for split, df in aligned_data.items():

    proposed_loss = (
        df["Actual"] - df[PROPOSED]
    )**2

    for reference in REFERENCES:

        reference_loss = (
            df["Actual"] - df[reference]
        )**2

        differential = (
            reference_loss - proposed_loss
        )

        frame = pd.DataFrame({
            "Split": split,

            "Target_Date": df["target_date"],

            "Reference_Model": reference,

            "Loss_Differential": differential,

            "Cumulative_Loss_Differential":
                differential.cumsum()
        })

        cumulative_frames.append(frame)

cumulative_results = pd.concat(
    cumulative_frames,
    ignore_index=True
)

save_table(
    cumulative_results,
    "09_cumulative_error_analysis.csv"
)


# ============================================================
# 15. MONTHLY PERFORMANCE ANALYSIS
# ============================================================

monthly_rows = []

for split, df in aligned_data.items():

    monthly = df.copy()

    monthly["Month"] = (
        monthly["target_date"]
        .dt.to_period("M")
        .astype(str)
    )

    for month, group in monthly.groupby("Month"):

        for model in MODEL_FILES:

            monthly_rows.append({
                "Split": split,

                "Month": month,

                "Model": model,

                "Samples": len(group),

                "RMSE": rmse(
                    group["Actual"],
                    group[model]
                ),

                "MAE": mean_absolute_error(
                    group["Actual"],
                    group[model]
                )
            })

monthly_results = pd.DataFrame(
    monthly_rows
)

save_table(
    monthly_results,
    "10_monthly_performance.csv"
)


# ============================================================
# 16. FIGURE 1 - VALIDATION AND TEST RMSE
# ============================================================

model_order = list(MODEL_FILES)

x = np.arange(len(model_order))

width = 0.36

plt.figure(figsize=(12, 6))

for i, split in enumerate(SPLITS):

    values = performance[
        performance["Split"].eq(split)
    ].set_index("Model").loc[
        model_order,
        "RMSE"
    ]

    bars = plt.bar(
        x + (i - 0.5) * width,
        values,
        width=width,
        label=split.title(),
        color=["#2563EB", "#D97706"][i]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

plt.xticks(
    x,
    model_order,
    rotation=15
)

plt.ylabel("RMSE")

plt.title(
    "Verified One-Day Forecasting Performance"
)

plt.legend()

plt.ylim(
    0,
    performance["RMSE"].max() * 1.18
)

save_figure("01_rmse_comparison.png")


# ============================================================
# 17. FIGURE 2 - R-SQUARED COMPARISON
# ============================================================

plt.figure(figsize=(12, 6))

for i, split in enumerate(SPLITS):

    values = performance[
        performance["Split"].eq(split)
    ].set_index("Model").loc[
        model_order,
        "R2"
    ]

    bars = plt.bar(
        x + (i - 0.5) * width,
        values,
        width=width,
        label=split.title(),
        color=["#2563EB", "#D97706"][i]
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

plt.xticks(
    x,
    model_order,
    rotation=15
)

plt.ylabel("R-squared")

plt.title(
    "Validation and Test Explained Variance"
)

plt.ylim(0, 1)

plt.legend()

save_figure("02_r2_comparison.png")


# ============================================================
# 18. FIGURES 3-4 - BOOTSTRAP FOREST PLOTS
# ============================================================

for split in SPLITS:

    subset = primary_bootstrap[
        primary_bootstrap["Split"].eq(split)
    ].set_index(
        "Reference_Model"
    ).loc[REFERENCES].reset_index()

    plt.figure(figsize=(10, 6))

    for i, row in subset.iterrows():

        center = row[
            "Observed_RMSE_Difference"
        ]

        low = row["RMSE_CI_Lower"]

        high = row["RMSE_CI_Upper"]

        color = (
            "#059669" if low > 0
            else "#DC2626" if high < 0
            else "#64748B"
        )

        plt.hlines(
            i,
            low,
            high,
            color=color,
            linewidth=2.5
        )

        plt.scatter(
            center,
            i,
            color=color,
            s=65,
            zorder=3
        )

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.yticks(
        range(len(subset)),
        subset["Reference_Model"]
    )

    plt.xlabel(
        "Reference RMSE - GARA-Net V2 RMSE"
    )

    plt.title(
        f"{split.title()}: Paired Block Bootstrap "
        f"95% Confidence Intervals"
    )

    plt.gca().invert_yaxis()

    save_figure(
        f"03_bootstrap_forest_{split}.png"
    )


# ============================================================
# 19. FIGURES 5-6 - ADJUSTED P-VALUES
# ============================================================

for split in SPLITS:

    subset = primary_dm[
        primary_dm["Split"].eq(split)
    ].set_index(
        "Reference_Model"
    ).loc[REFERENCES].reset_index()

    plt.figure(figsize=(10, 5))

    values = subset["Holm_Adjusted_P"]

    bars = plt.bar(
        subset["Reference_Model"],
        values,
        color=[
            "#059669"
            if np.isfinite(p) and p < ALPHA
            else "#94A3B8"
            for p in values
        ]
    )

    for bar, p in zip(bars, values):

        if np.isfinite(p):

            plt.text(
                bar.get_x() + bar.get_width() / 2,
                p + 0.025,
                f"{p:.4g}",
                ha="center",
                fontsize=9
            )

    plt.axhline(
        ALPHA,
        color="#DC2626",
        linestyle="--",
        label="Significance threshold = 0.05"
    )

    plt.ylim(0, 1.12)

    plt.ylabel("Holm-adjusted p-value")

    plt.title(
        f"{split.title()}: Diebold-Mariano Test"
    )

    plt.xticks(rotation=15)

    plt.legend()

    save_figure(
        f"04_adjusted_p_values_{split}.png"
    )


# ============================================================
# 20. FIGURES 7-8 - ABSOLUTE ERROR DISTRIBUTIONS
# ============================================================

for split, df in aligned_data.items():

    errors = [
        np.abs(
            df[model] - df["Actual"]
        ).to_numpy()

        for model in model_order
    ]

    plt.figure(figsize=(12, 6))

    boxplot = plt.boxplot(
        errors,
        patch_artist=True,
        showfliers=True
    )

    for patch, model in zip(
        boxplot["boxes"],
        model_order
    ):

        patch.set_facecolor(
            COLORS[model]
        )

        patch.set_alpha(0.65)

    plt.xticks(
        range(1, len(model_order) + 1),
        model_order,
        rotation=15
    )

    plt.ylabel("Absolute Forecast Error")

    plt.title(
        f"{split.title()}: Forecast Error Distribution"
    )

    save_figure(
        f"05_error_distribution_{split}.png"
    )


# ============================================================
# 21. FIGURES 9-10 - ERROR AUTOCORRELATION
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(12, 6))

    subset = acf_results[
        acf_results["Split"].eq(split)
    ]

    for model in model_order:

        group = subset[
            subset["Model"].eq(model)
        ]

        plt.plot(
            group["Lag_Days"],
            group["Error_Autocorrelation"],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=model,
            color=COLORS[model]
        )

    plt.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel("Calendar Lag (Days)")

    plt.ylabel("Error Autocorrelation")

    plt.title(
        f"{split.title()}: Temporal Error Dependence"
    )

    plt.legend()

    save_figure(
        f"06_error_autocorrelation_{split}.png"
    )


# ============================================================
# 22. FIGURES 11-12 - CUMULATIVE LOSS DIFFERENTIAL
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(14, 6))

    subset = cumulative_results[
        cumulative_results["Split"].eq(split)
    ]

    for reference in REFERENCES:

        group = subset[
            subset["Reference_Model"].eq(reference)
        ]

        plt.plot(
            group["Target_Date"],
            group["Cumulative_Loss_Differential"],
            linewidth=1.8,
            color=COLORS[reference],
            label=f"GARA vs {reference}"
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Target Date")

    plt.ylabel(
        "Cumulative Reference Loss - GARA Loss"
    )

    plt.title(
        f"{split.title()}: Cumulative Squared-Loss Advantage"
    )

    plt.legend()

    save_figure(
        f"07_cumulative_loss_{split}.png"
    )


# ============================================================
# 23. FIGURES 13-14 - FORECAST BIAS
# ============================================================

for split in SPLITS:

    subset = bias_results[
        bias_results["Split"].eq(split)
    ].set_index("Model").loc[
        model_order
    ].reset_index()

    plt.figure(figsize=(11, 6))

    for i, row in subset.iterrows():

        plt.hlines(
            i,
            row["CI_Lower"],
            row["CI_Upper"],
            color=COLORS[row["Model"]],
            linewidth=2
        )

        plt.scatter(
            row["Mean_Bias_Error"],
            i,
            color=COLORS[row["Model"]],
            s=65
        )

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.yticks(
        range(len(subset)),
        subset["Model"]
    )

    plt.xlabel(
        "Mean Forecast Bias (Predicted - Actual)"
    )

    plt.title(
        f"{split.title()}: Forecast Bias with 95% HAC CI"
    )

    plt.gca().invert_yaxis()

    save_figure(
        f"08_forecast_bias_{split}.png"
    )


# ============================================================
# 24. FIGURES 15-16 - MONTHLY RMSE
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(14, 6))

    subset = monthly_results[
        monthly_results["Split"].eq(split)
    ]

    for model in model_order:

        group = subset[
            subset["Model"].eq(model)
        ].sort_values("Month")

        plt.plot(
            group["Month"],
            group["RMSE"],
            marker="o",
            linewidth=1.8,
            label=model,
            color=COLORS[model]
        )

    plt.xticks(rotation=45)

    plt.xlabel("Month")

    plt.ylabel("Monthly RMSE")

    plt.title(
        f"{split.title()}: Temporal Forecasting Performance"
    )

    plt.legend()

    save_figure(
        f"09_monthly_rmse_{split}.png"
    )


# ============================================================
# 25. FIGURE 17 - RELATIVE RMSE IMPROVEMENT
# ============================================================

plt.figure(figsize=(12, 6))

x_ref = np.arange(len(REFERENCES))

for i, split in enumerate(SPLITS):

    subset = effect_sizes[
        effect_sizes["Split"].eq(split)
    ].set_index(
        "Reference_Model"
    ).loc[REFERENCES]

    bars = plt.bar(
        x_ref + (i - 0.5) * width,
        subset["RMSE_Reduction_Percent"],
        width=width,
        label=split.title(),
        color=["#2563EB", "#D97706"][i]
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

plt.axhline(
    0,
    color="black",
    linewidth=1
)

plt.xticks(
    x_ref,
    REFERENCES,
    rotation=15
)

plt.ylabel("RMSE Reduction (%)")

plt.title(
    "GARA-Net V2 Relative Forecasting Improvement"
)

plt.legend()

save_figure("10_relative_rmse_improvement.png")


# ============================================================
# 26. FIGURE 18 - DAILY FORECAST WINS
# ============================================================

plt.figure(figsize=(12, 6))

labels = []

wins = []

losses = []

ties = []

for _, row in effect_sizes.iterrows():

    total = (
        row["GARA_Wins"]
        + row["Reference_Wins"]
        + row["Ties"]
    )

    labels.append(
        f"{row['Split'].title()}\n"
        f"{row['Reference_Model']}"
    )

    wins.append(
        100 * row["GARA_Wins"] / total
    )

    losses.append(
        100 * row["Reference_Wins"] / total
    )

    ties.append(
        100 * row["Ties"] / total
    )

wins = np.asarray(wins)

losses = np.asarray(losses)

ties = np.asarray(ties)

positions = np.arange(len(labels))

plt.bar(
    positions,
    wins,
    color="#059669",
    label="GARA-Net V2 Wins"
)

plt.bar(
    positions,
    losses,
    bottom=wins,
    color="#DC2626",
    label="Reference Wins"
)

plt.bar(
    positions,
    ties,
    bottom=wins + losses,
    color="#94A3B8",
    label="Ties"
)

plt.axhline(
    50,
    color="black",
    linestyle="--",
    linewidth=0.8
)

plt.xticks(
    positions,
    labels,
    rotation=25,
    ha="right"
)

plt.ylabel("Evaluation Days (%)")

plt.title(
    "Paired Daily Absolute-Error Comparison"
)

plt.legend()

save_figure("11_daily_forecast_wins.png")


# ============================================================
# 27. CONSOLIDATED STATISTICAL SUMMARY
# ============================================================

summary = primary_dm[[
    "Split",
    "Reference_Model",
    "DM_HLN_Statistic",
    "P_Value",
    "Holm_Adjusted_P",
    "Conclusion"
]].rename(columns={
    "Conclusion": "DM_Conclusion"
})

summary = summary.merge(
    effect_sizes[[
        "Split",
        "Reference_Model",
        "Reference_RMSE",
        "GARA_RMSE",
        "RMSE_Difference",
        "RMSE_Reduction_Percent",
        "MAE_Reduction_Percent",
        "Paired_Cohen_Dz_Absolute_Loss",
        "GARA_Win_Percent"
    ]],

    on=["Split", "Reference_Model"],

    validate="one_to_one"
)

summary = summary.merge(
    primary_bootstrap[[
        "Split",
        "Reference_Model",
        "RMSE_CI_Lower",
        "RMSE_CI_Upper",
        "Bootstrap_Positive_Fraction",
        "Bootstrap_Conclusion"
    ]],

    on=["Split", "Reference_Model"],

    validate="one_to_one"
)


def combined_conclusion(row):

    dm = row["DM_Conclusion"]

    bootstrap = row["Bootstrap_Conclusion"]

    superior = "GARA-Net V2 Superior"

    inferior = "Reference Superior"

    # Explicitly handle conflicting directions.

    if (
        dm == superior and bootstrap == inferior
    ) or (
        dm == inferior and bootstrap == superior
    ):

        return "Conflicting Statistical Evidence"

    if dm == superior and bootstrap == superior:

        return "Consistent Evidence of GARA Superiority"

    if dm == inferior and bootstrap == inferior:

        return "Consistent Evidence of Reference Superiority"

    if dm == superior or bootstrap == superior:

        return "Partial Evidence of GARA Superiority"

    if dm == inferior or bootstrap == inferior:

        return "Partial Evidence of Reference Superiority"

    return "Insufficient Evidence of a Difference"


summary["Combined_Conclusion"] = summary.apply(
    combined_conclusion,
    axis=1
)

save_table(
    summary,
    "11_final_statistical_summary.csv"
)


# ============================================================
# 28. STATISTICAL SENSITIVITY SUMMARY
# ============================================================

sensitivity_rows = []

for split in SPLITS:

    for reference in REFERENCES:

        dm_subset = dm_results[
            dm_results["Split"].eq(split)
            & dm_results["Reference_Model"].eq(
                reference
            )
        ]

        bootstrap_subset = bootstrap_results[
            bootstrap_results["Split"].eq(split)
            & bootstrap_results["Reference_Model"].eq(
                reference
            )
        ]

        sensitivity_rows.append({
            "Split": split,

            "Reference_Model": reference,

            "DM_Specifications": len(dm_subset),

            "DM_Significant_GARA": int(
                dm_subset["Conclusion"].eq(
                    "GARA-Net V2 Superior"
                ).sum()
            ),

            "DM_Significant_Reference": int(
                dm_subset["Conclusion"].eq(
                    "Reference Superior"
                ).sum()
            ),

            "DM_Inconclusive": int(
                dm_subset["Conclusion"].eq(
                    "Inconclusive"
                ).sum()
            ),

            "DM_Undefined": int(
                dm_subset["Conclusion"].eq(
                    "Undefined"
                ).sum()
            ),

            "Bootstrap_Specifications":
                len(bootstrap_subset),

            "Bootstrap_GARA_Superior": int(
                bootstrap_subset[
                    "Bootstrap_Conclusion"
                ].eq(
                    "GARA-Net V2 Superior"
                ).sum()
            ),

            "Bootstrap_Reference_Superior": int(
                bootstrap_subset[
                    "Bootstrap_Conclusion"
                ].eq(
                    "Reference Superior"
                ).sum()
            ),

            "Bootstrap_Inconclusive": int(
                bootstrap_subset[
                    "Bootstrap_Conclusion"
                ].eq(
                    "Inconclusive"
                ).sum()
            )
        })

sensitivity = pd.DataFrame(
    sensitivity_rows
)

save_table(
    sensitivity,
    "12_statistical_sensitivity.csv"
)


# ============================================================
# 29. FINAL INTEGRITY CHECKS
# ============================================================

checks = []

def integrity_check(name, condition):

    checks.append({
        "Check": name,

        "Status":
            "PASS" if condition else "FAIL"
    })


integrity_check(
    "Validation sample count",
    len(aligned_data["validation"]) == 304
)

integrity_check(
    "Test sample count",
    len(aligned_data["test"]) == 230
)

integrity_check(
    "Validation dates unique",
    aligned_data["validation"][
        "target_date"
    ].is_unique
)

integrity_check(
    "Test dates unique",
    aligned_data["test"][
        "target_date"
    ].is_unique
)

integrity_check(
    "Chronological separation",

    aligned_data["validation"][
        "target_date"
    ].max()

    < aligned_data["test"][
        "target_date"
    ].min()
)

integrity_check(
    "Identical evaluation dates for all models",

    all(
        df[list(MODEL_FILES)]
        .notna().all().all()

        for df in aligned_data.values()
    )
)

integrity_check(
    "One-day forecast horizon",

    all(
        (
            df["target_date"] - df["date"]
        ).eq(
            pd.Timedelta(days=1)
        ).all()

        for df in aligned_data.values()
    )
)

integrity_check(
    "64 DM specifications completed",
    len(dm_results) == 64
)

integrity_check(
    "Eight primary DM comparisons",
    len(primary_dm) == 8
)

integrity_check(
    "24 bootstrap experiments completed",
    len(bootstrap_results) == 24
)

integrity_check(
    "All bootstrap repetitions completed",

    bootstrap_results[
        "Valid_Repetitions"
    ].eq(
        BOOTSTRAP_REPETITIONS
    ).all()
)

integrity_check(
    "Eight consolidated comparisons",
    len(summary) == 8
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "13_integrity_checks.csv"
)

print("\n--- FINAL INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all(), (
    "One or more statistical integrity checks failed."
)


# ============================================================
# 30. FINAL STATISTICAL SIGNIFICANCE RESULTS
# ============================================================

print("\n" + "=" * 85)

print("FINAL STATISTICAL SIGNIFICANCE RESULTS")

print("=" * 85)

display_columns = [
    "Split",
    "Reference_Model",
    "Reference_RMSE",
    "GARA_RMSE",
    "RMSE_Reduction_Percent",
    "DM_HLN_Statistic",
    "Holm_Adjusted_P",
    "RMSE_CI_Lower",
    "RMSE_CI_Upper",
    "Combined_Conclusion"
]

print(
    summary[display_columns]
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 31. INTERPRET INDIVIDUAL TEST COMPARISONS
# ============================================================

print("\n--- TEST SET CONCLUSIONS ---")

test_summary = summary[
    summary["Split"].eq("test")
]

for _, row in test_summary.iterrows():

    print("\nGARA-Net V2 vs", row["Reference_Model"])

    print(
        "  Reference RMSE:",
        round(row["Reference_RMSE"], 4)
    )

    print(
        "  GARA-Net V2 RMSE:",
        round(row["GARA_RMSE"], 4)
    )

    print(
        "  RMSE reduction:",
        f"{row['RMSE_Reduction_Percent']:.4f}%"
    )

    print(
        "  Holm-adjusted p-value:",
        f"{row['Holm_Adjusted_P']:.6g}"
    )

    print(
        "  95% bootstrap CI:",
        f"[{row['RMSE_CI_Lower']:.4f}, "
        f"{row['RMSE_CI_Upper']:.4f}]"
    )

    print(
        "  DM conclusion:",
        row["DM_Conclusion"]
    )

    print(
        "  Bootstrap conclusion:",
        row["Bootstrap_Conclusion"]
    )

    print(
        "  Overall:",
        row["Combined_Conclusion"]
    )


# ============================================================
# 32. PRIMARY RANDOM FOREST COMPARISON
# ============================================================

rf_summary = summary[
    summary["Reference_Model"].eq(
        "Random Forest"
    )
]

print("\n" + "=" * 85)

print("KEY COMPARISON: GARA-NET V2 VS RANDOM FOREST")

print("=" * 85)

print(
    rf_summary[[
        "Split",
        "Reference_RMSE",
        "GARA_RMSE",
        "RMSE_Reduction_Percent",
        "Holm_Adjusted_P",
        "RMSE_CI_Lower",
        "RMSE_CI_Upper",
        "Combined_Conclusion"
    ]].round(6).to_string(index=False)
)

print("\n--- SENSITIVITY ANALYSIS ---")

print(
    sensitivity.to_string(index=False)
)


# ============================================================
# 33. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{
    "Forecast_Horizon_Days": HORIZON,

    "Validation_Samples": 304,

    "Test_Samples": 230,

    "Total_Models": len(MODEL_FILES),

    "Reference_Models": len(REFERENCES),

    "Significance_Level": ALPHA,

    "Confidence_Level": 1 - ALPHA,

    "Primary_HAC_Lag": PRIMARY_HAC_LAG,

    "Primary_Bootstrap_Block":
        PRIMARY_BLOCK_LENGTH,

    "DM_Specifications": len(dm_results),

    "Bootstrap_Experiments":
        len(bootstrap_results),

    "Total_Bootstrap_Resamples": int(
        bootstrap_results[
            "Valid_Repetitions"
        ].sum()
    ),

    "Validation_DM_Significant_GARA": int(
        primary_dm[
            primary_dm["Split"].eq("validation")
        ]["Conclusion"].eq(
            "GARA-Net V2 Superior"
        ).sum()
    ),

    "Test_DM_Significant_GARA": int(
        primary_dm[
            primary_dm["Split"].eq("test")
        ]["Conclusion"].eq(
            "GARA-Net V2 Superior"
        ).sum()
    ),

    "Integrity_Checks_Passed": int(
        integrity["Status"].eq("PASS").sum()
    ),

    "Original_Models_Modified": False,

    "Original_Predictions_Modified": False,

    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "14_final_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 10B COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(
        header=False
    )
)

print("\nRuntime:", round(runtime, 2), "seconds")

print("Tables saved to:", TABLES)

print("Figures saved to:", FIGURES)

print("\nIMPORTANT SCIENTIFIC NOTES:")

print(
    "1. Positive loss and RMSE differences favor GARA-Net V2."
)

print(
    "2. Holm correction is applied within each "
    "split/loss/HAC comparison family."
)

print(
    "3. Bootstrap confidence intervals are individual, "
    "not simultaneous multiple-comparison intervals."
)

print(
    "4. Bootstrap positive fractions are descriptive "
    "and are not hypothesis-test p-values."
)

print(
    "5. Calendar gaps are preserved in HAC and "
    "block-bootstrap calculations."
)

print(
    "6. Previously inspected evaluation periods "
    "provide retrospective statistical evidence."
)

print(
    "7. Failure to reject equal accuracy does not "
    "establish equivalence."
)

print(
    "8. No original model, dataset or prediction "
    "has been modified."
)
