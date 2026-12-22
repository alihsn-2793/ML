
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 10C - COST AND RISK EVALUATION
# ============================================================
#
# 1. Training-derived pollution event thresholds
# 2. Asymmetric false-negative and false-positive costs
# 3. Validation-only warning threshold optimization
# 4. Fixed-threshold test evaluation
# 5. Confusion matrices and classification metrics
# 6. ROC and precision-recall analysis
# 7. Cost-ratio sensitivity
# 8. Event-threshold sensitivity
# 9. Operational baseline comparisons
# 10. Final integrity checks
#
# No model retraining.
# No test-set threshold optimization.
# ============================================================

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

DATA = ROOT / "processed_data"

PRED = ROOT / "predictions"

STAT_TABLES = (
    ROOT / "tables" / "Statistical_Significance"
)

TABLES = ROOT / "tables" / "Cost_Risk_Evaluation"

FIGURES = ROOT / "figures" / "Cost_Risk_Evaluation"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42

HORIZON = 1

PRIMARY_PERCENTILE = 90

PRIMARY_COST_RATIO = 5

EVENT_PERCENTILES = [75, 90, 95]

COST_RATIOS = [1, 2, 5, 10, 20]

FALSE_POSITIVE_COST = 1

SPLITS = ["validation", "test"]

PROPOSED = "GARA-Net V2"

MODELS = [
    "Persistence",
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "GARA-Net V2"
]

COLORS = {
    "Persistence": "#64748B",
    "Ridge Regression": "#2563EB",
    "Random Forest": "#059669",
    "LSTM": "#9333EA",
    "GARA-Net V2": "#DC2626"
}

EXPECTED_COUNTS = {
    "train": 1271,
    "validation": 304,
    "test": 230
}

plt.style.use("seaborn-v0_8-whitegrid")

print("=" * 85)
print("STAGE 10C - COST AND RISK EVALUATION")
print("=" * 85)

print("Forecast horizon:", HORIZON, "day")
print("Event percentiles:", EVENT_PERCENTILES)
print("Cost ratios:", COST_RATIOS)
print("Primary percentile:", PRIMARY_PERCENTILE)
print("Primary FN:FP cost ratio:", PRIMARY_COST_RATIO)


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def save_table(df, filename):

    df.to_csv(
        TABLES / filename,
        index=False
    )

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


# ============================================================
# 3. LOAD TRAINING TARGETS
# ============================================================

dataset = pd.read_csv(
    DATA / "Karachi_Forecasting_H1.csv"
)

dataset["date"] = pd.to_datetime(
    dataset["date"]
)

dataset["target_date"] = pd.to_datetime(
    dataset["target_date"]
)

dataset["split"] = (
    dataset["split"]
    .astype(str)
    .str.lower()
)

training = dataset[
    dataset["split"].eq("train")
].copy()

training = training.sort_values(
    "target_date"
)

assert len(training) == EXPECTED_COUNTS["train"]

assert training["target"].notna().all()

assert np.isfinite(
    training["target"].to_numpy(dtype=float)
).all()

assert training["target_date"].is_unique

print("\n--- TRAINING DATA ---")

print("Training samples:", len(training))

print(
    "Training target period:",
    training["target_date"].min().date(),
    "to",
    training["target_date"].max().date()
)


# ============================================================
# 4. LOAD ALIGNED STAGE 10B PREDICTIONS
# ============================================================

aligned_data = {}

print("\n--- LOADING VERIFIED PREDICTIONS ---")

for split in SPLITS:

    path = STAT_TABLES / (
        f"01_aligned_{split}_predictions.csv"
    )

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df = df.sort_values(
        "target_date"
    ).reset_index(drop=True)

    required = [
        "date",
        "target_date",
        "Actual",
        *MODELS
    ]

    assert set(required).issubset(df.columns)

    assert len(df) == EXPECTED_COUNTS[split]

    assert df["target_date"].is_unique

    assert df["date"].is_unique

    assert np.isfinite(
        df[["Actual", *MODELS]]
        .to_numpy(dtype=float)
    ).all()

    assert (
        df["target_date"] - df["date"]
    ).eq(
        pd.Timedelta(days=HORIZON)
    ).all()

    expected = dataset[
        dataset["split"].eq(split)
    ][[
        "date",
        "target_date",
        "target"
    ]]

    verified = df.merge(
        expected,
        on=["date", "target_date"],
        how="inner",
        validate="one_to_one"
    )

    assert len(verified) == len(df)

    np.testing.assert_allclose(
        verified["Actual"],
        verified["target"],
        atol=1e-6,
        rtol=1e-8
    )

    aligned_data[split] = df

    print(
        f"{split.upper()}: "
        f"{len(df)} samples verified"
    )

assert (
    training["target_date"].max()
    < aligned_data["validation"]["date"].min()
)

assert (
    aligned_data["validation"]["target_date"].max()
    < aligned_data["test"]["date"].min()
)


# ============================================================
# 5. TRAINING-DERIVED EVENT THRESHOLDS
# ============================================================

event_thresholds = {}

event_rows = []

for percentile in EVENT_PERCENTILES:

    threshold = float(
        np.percentile(
            training["target"],
            percentile
        )
    )

    event_thresholds[percentile] = threshold

    for split in ["train", *SPLITS]:

        if split == "train":

            actual = training["target"].to_numpy()

        else:

            actual = aligned_data[split][
                "Actual"
            ].to_numpy()

        events = actual >= threshold

        event_rows.append({
            "Event_Percentile": percentile,

            "Event_Threshold": threshold,

            "Threshold_Source": "Training only",

            "Split": split,

            "Samples": len(actual),

            "High_Pollution_Events":
                int(events.sum()),

            "Non_Events":
                int((~events).sum()),

            "Event_Prevalence_Percent":
                100 * events.mean()
        })

event_summary = pd.DataFrame(event_rows)

save_table(
    event_summary,
    "01_event_thresholds_and_prevalence.csv"
)

print("\n--- EVENT DEFINITIONS ---")

print(
    event_summary.round(4)
    .to_string(index=False)
)

PRIMARY_EVENT_THRESHOLD = event_thresholds[
    PRIMARY_PERCENTILE
]

print(
    "\nPrimary event threshold:",
    PRIMARY_EVENT_THRESHOLD
)


# ============================================================
# 6. CLASSIFICATION AND COST METRICS
# ============================================================

def safe_divide(numerator, denominator):

    if denominator == 0:

        return np.nan

    return numerator / denominator


def evaluate_decisions(
    actual_events,
    warnings,
    fn_cost,
    fp_cost=1
):

    actual_events = np.asarray(
        actual_events,
        dtype=int
    )

    warnings = np.asarray(
        warnings,
        dtype=int
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_events,
        warnings,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn_cost * fn
        + fp_cost * fp
    )

    n = len(actual_events)

    never_warn_cost = (
        fn_cost * (tp + fn)
    )

    always_warn_cost = (
        fp_cost * (tn + fp)
    )

    best_trivial_cost = min(
        never_warn_cost,
        always_warn_cost
    )

    cost_skill = (
        1 - total_cost / best_trivial_cost
        if best_trivial_cost > 0
        else np.nan
    )

    both_classes = (
        len(np.unique(actual_events)) == 2
    )

    return {
        "Samples": n,

        "Actual_Events": int(tp + fn),

        "Warnings_Issued": int(tp + fp),

        "TP": int(tp),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "Accuracy": accuracy_score(
            actual_events,
            warnings
        ),

        "Precision": precision_score(
            actual_events,
            warnings,
            zero_division=0
        ),

        "Recall": recall_score(
            actual_events,
            warnings,
            zero_division=0
        ),

        "F1": f1_score(
            actual_events,
            warnings,
            zero_division=0
        ),

        "Specificity":
            safe_divide(tn, tn + fp),

        "False_Positive_Rate":
            safe_divide(fp, fp + tn),

        "False_Negative_Rate":
            safe_divide(fn, fn + tp),

        "Balanced_Accuracy":
            balanced_accuracy_score(
                actual_events,
                warnings
            ) if both_classes else np.nan,

        "MCC":
            matthews_corrcoef(
                actual_events,
                warnings
            ),

        "Warning_Rate_Percent":
            100 * warnings.mean(),

        "Missed_Event_Percent":
            100 * safe_divide(fn, fn + tp),

        "Total_Cost": float(total_cost),

        "Cost_Per_Day":
            total_cost / n,

        "Cost_Per_100_Days":
            100 * total_cost / n,

        "Never_Warn_Cost":
            float(never_warn_cost),

        "Always_Warn_Cost":
            float(always_warn_cost),

        "Best_Trivial_Cost":
            float(best_trivial_cost),

        "Cost_Skill":
            cost_skill
    }


# ============================================================
# 7. VALIDATION-ONLY THRESHOLD OPTIMIZATION
# ============================================================
#
# Evaluate every distinct validation prediction threshold.
#
# Also include:
# - Always warn
# - Never warn
# - Original event threshold
#
# Tie-breaking:
# 1. Minimum total cost
# 2. Fewer missed events
# 3. Fewer false alarms
# 4. Threshold closest to event threshold
#
# Test predictions are never used by this function.
# ============================================================

def optimize_warning_threshold(
    actual,
    predicted,
    event_threshold,
    fn_cost,
    fp_cost=1
):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    actual_events = (
        actual >= event_threshold
    ).astype(int)

    candidates = np.unique(
        np.concatenate([
            predicted,

            [event_threshold],

            [np.nextafter(
                predicted.min(),
                -np.inf
            )],

            [np.nextafter(
                predicted.max(),
                np.inf
            )]
        ])
    )

    rows = []

    for threshold in candidates:

        warnings = (
            predicted >= threshold
        ).astype(int)

        tp = np.sum(
            (actual_events == 1)
            & (warnings == 1)
        )

        tn = np.sum(
            (actual_events == 0)
            & (warnings == 0)
        )

        fp = np.sum(
            (actual_events == 0)
            & (warnings == 1)
        )

        fn = np.sum(
            (actual_events == 1)
            & (warnings == 0)
        )

        cost = (
            fn_cost * fn
            + fp_cost * fp
        )

        rows.append({
            "Warning_Threshold": threshold,

            "TP": int(tp),

            "TN": int(tn),

            "FP": int(fp),

            "FN": int(fn),

            "Total_Cost": float(cost),

            "Threshold_Distance":
                abs(threshold - event_threshold)
        })

    search = pd.DataFrame(rows)

    ranked = search.sort_values(
        [
            "Total_Cost",
            "FN",
            "FP",
            "Threshold_Distance",
            "Warning_Threshold"
        ]
    )

    best = ranked.iloc[0]

    return (
        float(best["Warning_Threshold"]),
        search
    )


# ============================================================
# 8. OPTIMIZE ALL 75 MODEL-SCENARIO COMBINATIONS
# ============================================================

validation = aligned_data["validation"]

threshold_rows = []

search_frames = []

threshold_lookup = {}

experiment = 0

total_experiments = (
    len(MODELS)
    * len(EVENT_PERCENTILES)
    * len(COST_RATIOS)
)

print("\n--- WARNING THRESHOLD OPTIMIZATION ---")

for percentile in EVENT_PERCENTILES:

    event_threshold = event_thresholds[
        percentile
    ]

    for ratio in COST_RATIOS:

        for model in MODELS:

            experiment += 1

            threshold, search = (
                optimize_warning_threshold(
                    actual=validation["Actual"],

                    predicted=validation[model],

                    event_threshold=event_threshold,

                    fn_cost=ratio,

                    fp_cost=FALSE_POSITIVE_COST
                )
            )

            threshold_lookup[
                (percentile, ratio, model)
            ] = threshold

            metrics = evaluate_decisions(
                actual_events=(
                    validation["Actual"]
                    >= event_threshold
                ),

                warnings=(
                    validation[model]
                    >= threshold
                ),

                fn_cost=ratio,

                fp_cost=FALSE_POSITIVE_COST
            )

            threshold_rows.append({
                "Model": model,

                "Event_Percentile": percentile,

                "Event_Threshold": event_threshold,

                "FN_Cost": ratio,

                "FP_Cost": FALSE_POSITIVE_COST,

                "Warning_Threshold": threshold,

                "Threshold_Shift":
                    threshold - event_threshold,

                "Optimization_Split":
                    "validation",

                "Candidates_Tested":
                    len(search),

                "Minimum_Validation_Cost":
                    metrics["Total_Cost"],

                "Validation_Recall":
                    metrics["Recall"],

                "Validation_FP":
                    metrics["FP"],

                "Validation_FN":
                    metrics["FN"]
            })

            search["Model"] = model

            search["Event_Percentile"] = (
                percentile
            )

            search["FN_Cost"] = ratio

            search_frames.append(search)

            print(
                f"[{experiment:02d}/"
                f"{total_experiments}] "
                f"P{percentile} | "
                f"Ratio={ratio:2d} | "
                f"{model:20s} | "
                f"Threshold={threshold:.4f} | "
                f"Cost={metrics['Total_Cost']:.0f}"
            )

threshold_results = pd.DataFrame(
    threshold_rows
)

threshold_search = pd.concat(
    search_frames,
    ignore_index=True
)

assert len(threshold_results) == 75

save_table(
    threshold_results,
    "02_optimized_warning_thresholds.csv"
)

save_table(
    threshold_search,
    "03_complete_threshold_search.csv"
)


# ============================================================
# 9. EVALUATE DEFAULT AND OPTIMIZED THRESHOLDS
# ============================================================

evaluation_rows = []

print("\n--- COST-SENSITIVE EVALUATION ---")

for split, df in aligned_data.items():

    for percentile in EVENT_PERCENTILES:

        event_threshold = event_thresholds[
            percentile
        ]

        actual_events = (
            df["Actual"] >= event_threshold
        )

        for ratio in COST_RATIOS:

            for model in MODELS:

                optimized_threshold = (
                    threshold_lookup[
                        (percentile, ratio, model)
                    ]
                )

                strategies = {
                    "Default": event_threshold,

                    "Cost_Optimized":
                        optimized_threshold
                }

                for strategy, threshold in (
                    strategies.items()
                ):

                    warnings = (
                        df[model] >= threshold
                    )

                    metrics = evaluate_decisions(
                        actual_events=actual_events,

                        warnings=warnings,

                        fn_cost=ratio,

                        fp_cost=FALSE_POSITIVE_COST
                    )

                    evaluation_rows.append({
                        "Split": split,

                        "Model": model,

                        "Event_Percentile":
                            percentile,

                        "Event_Threshold":
                            event_threshold,

                        "FN_Cost": ratio,

                        "FP_Cost":
                            FALSE_POSITIVE_COST,

                        "Strategy": strategy,

                        "Warning_Threshold":
                            threshold,

                        **metrics
                    })

results = pd.DataFrame(evaluation_rows)

assert len(results) == 300

save_table(
    results,
    "04_complete_cost_risk_results.csv"
)


# ============================================================
# 10. PRIMARY EXPERIMENT
# ============================================================

primary = results[
    results["Event_Percentile"].eq(
        PRIMARY_PERCENTILE
    )

    & results["FN_Cost"].eq(
        PRIMARY_COST_RATIO
    )
].copy()

primary = primary.sort_values([
    "Split",
    "Strategy",
    "Total_Cost"
])

save_table(
    primary,
    "05_primary_experiment.csv"
)

primary_optimized = primary[
    primary["Strategy"].eq(
        "Cost_Optimized"
    )
].copy()

primary_default = primary[
    primary["Strategy"].eq(
        "Default"
    )
].copy()

display_columns = [
    "Split",
    "Model",
    "Warning_Threshold",
    "TP",
    "TN",
    "FP",
    "FN",
    "Precision",
    "Recall",
    "F1",
    "Total_Cost",
    "Cost_Per_100_Days"
]

print("\n--- PRIMARY DEFAULT-THRESHOLD RESULTS ---")

print(
    primary_default[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n--- PRIMARY OPTIMIZED-THRESHOLD RESULTS ---")

print(
    primary_optimized[display_columns]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 11. DEFAULT VS OPTIMIZED COST REDUCTION
# ============================================================

keys = [
    "Split",
    "Model",
    "Event_Percentile",
    "FN_Cost"
]

default = results[
    results["Strategy"].eq("Default")
][keys + [
    "Total_Cost",
    "FP",
    "FN",
    "Recall",
    "Precision"
]].copy()

optimized = results[
    results["Strategy"].eq(
        "Cost_Optimized"
    )
][keys + [
    "Total_Cost",
    "FP",
    "FN",
    "Recall",
    "Precision"
]].copy()

optimization_effect = default.merge(
    optimized,
    on=keys,
    suffixes=("_Default", "_Optimized"),
    validate="one_to_one"
)

optimization_effect["Cost_Reduction"] = (
    optimization_effect["Total_Cost_Default"]
    - optimization_effect["Total_Cost_Optimized"]
)

optimization_effect[
    "Cost_Reduction_Percent"
] = np.where(

    optimization_effect["Total_Cost_Default"] > 0,

    100 * optimization_effect["Cost_Reduction"]
    / optimization_effect["Total_Cost_Default"],

    np.nan
)

optimization_effect[
    "Missed_Events_Prevented"
] = (
    optimization_effect["FN_Default"]
    - optimization_effect["FN_Optimized"]
)

optimization_effect[
    "Additional_False_Alarms"
] = (
    optimization_effect["FP_Optimized"]
    - optimization_effect["FP_Default"]
)

save_table(
    optimization_effect,
    "06_threshold_optimization_effect.csv"
)


# ============================================================
# 12. OPERATIONAL BASELINES
# ============================================================
#
# Always warn
# Never warn
#
# Select the cheaper trivial policy on validation,
# then retain that policy on test.
# ============================================================

baseline_rows = []

for percentile in EVENT_PERCENTILES:

    event_threshold = event_thresholds[
        percentile
    ]

    validation_events = (
        validation["Actual"]
        >= event_threshold
    ).to_numpy(dtype=int)

    for ratio in COST_RATIOS:

        validation_costs = {}

        for policy in [
            "Always Warn",
            "Never Warn"
        ]:

            warnings = (
                np.ones_like(validation_events)
                if policy == "Always Warn"
                else np.zeros_like(validation_events)
            )

            metrics = evaluate_decisions(
                validation_events,
                warnings,
                fn_cost=ratio
            )

            validation_costs[policy] = (
                metrics["Total_Cost"]
            )

        selected_policy = min(
            validation_costs,
            key=validation_costs.get
        )

        for split, df in aligned_data.items():

            events = (
                df["Actual"] >= event_threshold
            ).to_numpy(dtype=int)

            for policy in [
                "Always Warn",
                "Never Warn"
            ]:

                warnings = (
                    np.ones_like(events)
                    if policy == "Always Warn"
                    else np.zeros_like(events)
                )

                metrics = evaluate_decisions(
                    events,
                    warnings,
                    fn_cost=ratio
                )

                baseline_rows.append({
                    "Split": split,

                    "Event_Percentile":
                        percentile,

                    "FN_Cost": ratio,

                    "Policy": policy,

                    "Selected_On_Validation":
                        policy == selected_policy,

                    **metrics
                })

baselines = pd.DataFrame(baseline_rows)

save_table(
    baselines,
    "07_operational_baselines.csv"
)

selected_baselines = baselines[
    baselines["Selected_On_Validation"]
][[
    "Split",
    "Event_Percentile",
    "FN_Cost",
    "Policy",
    "Total_Cost"
]].rename(columns={
    "Policy": "Selected_Trivial_Policy",

    "Total_Cost":
        "Selected_Trivial_Policy_Cost"
})

operational_comparison = results[
    results["Strategy"].eq("Cost_Optimized")
].merge(
    selected_baselines,
    on=[
        "Split",
        "Event_Percentile",
        "FN_Cost"
    ],
    validate="many_to_one"
)

operational_comparison[
    "Operational_Cost_Skill"
] = np.where(

    operational_comparison[
        "Selected_Trivial_Policy_Cost"
    ] > 0,

    1 - operational_comparison["Total_Cost"]
    / operational_comparison[
        "Selected_Trivial_Policy_Cost"
    ],

    np.nan
)

save_table(
    operational_comparison,
    "08_operational_cost_skill.csv"
)


# ============================================================
# 13. GARA-NET V2 VS REFERENCE MODELS
# ============================================================

comparison_rows = []

for split in SPLITS:

    for percentile in EVENT_PERCENTILES:

        for ratio in COST_RATIOS:

            subset = results[
                results["Split"].eq(split)

                & results["Event_Percentile"].eq(
                    percentile
                )

                & results["FN_Cost"].eq(ratio)

                & results["Strategy"].eq(
                    "Cost_Optimized"
                )
            ]

            gara = subset[
                subset["Model"].eq(PROPOSED)
            ].iloc[0]

            for model in MODELS:

                if model == PROPOSED:

                    continue

                reference = subset[
                    subset["Model"].eq(model)
                ].iloc[0]

                reference_cost = (
                    reference["Total_Cost"]
                )

                gara_cost = gara["Total_Cost"]

                difference = (
                    reference_cost - gara_cost
                )

                comparison_rows.append({
                    "Split": split,

                    "Event_Percentile":
                        percentile,

                    "FN_Cost": ratio,

                    "Reference_Model": model,

                    "Reference_Cost":
                        reference_cost,

                    "GARA_Cost": gara_cost,

                    "Cost_Reduction": difference,

                    "Cost_Reduction_Percent":
                        100 * difference
                        / reference_cost
                        if reference_cost > 0
                        else np.nan,

                    "Reference_FN":
                        reference["FN"],

                    "GARA_FN": gara["FN"],

                    "Reference_FP":
                        reference["FP"],

                    "GARA_FP": gara["FP"],

                    "Reference_Recall":
                        reference["Recall"],

                    "GARA_Recall":
                        gara["Recall"],

                    "Lower_Cost_Model":
                        PROPOSED
                        if difference > 0
                        else model
                        if difference < 0
                        else "Tie"
                })

comparisons = pd.DataFrame(
    comparison_rows
)

save_table(
    comparisons,
    "09_GARA_reference_cost_comparison.csv"
)


# ============================================================
# 14. ROC-AUC AND AVERAGE PRECISION
# ============================================================
#
# Continuous regression predictions are used as event
# ranking scores, not calibrated event probabilities.
# ============================================================

ranking_rows = []

roc_frames = []

pr_frames = []

for split, df in aligned_data.items():

    for percentile in EVENT_PERCENTILES:

        event_threshold = event_thresholds[
            percentile
        ]

        actual_events = (
            df["Actual"] >= event_threshold
        ).astype(int)

        both_classes = (
            actual_events.nunique() == 2
        )

        for model in MODELS:

            scores = df[model].to_numpy()

            if both_classes:

                auc = roc_auc_score(
                    actual_events,
                    scores
                )

                ap = average_precision_score(
                    actual_events,
                    scores
                )

                fpr, tpr, roc_thresholds = (
                    roc_curve(
                        actual_events,
                        scores
                    )
                )

                precision, recall, pr_thresholds = (
                    precision_recall_curve(
                        actual_events,
                        scores
                    )
                )

                roc_frames.append(
                    pd.DataFrame({
                        "Split": split,

                        "Event_Percentile":
                            percentile,

                        "Model": model,

                        "FPR": fpr,

                        "TPR": tpr,

                        "Threshold":
                            roc_thresholds
                    })
                )

                pr_frames.append(
                    pd.DataFrame({
                        "Split": split,

                        "Event_Percentile":
                            percentile,

                        "Model": model,

                        "Precision": precision,

                        "Recall": recall,

                        "Threshold": np.append(
                            pr_thresholds,
                            np.nan
                        )
                    })
                )

            else:

                auc = np.nan

                ap = np.nan

            ranking_rows.append({
                "Split": split,

                "Event_Percentile": percentile,

                "Model": model,

                "ROC_AUC": auc,

                "Average_Precision": ap,

                "Event_Prevalence":
                    actual_events.mean()
            })

ranking = pd.DataFrame(ranking_rows)

roc_data = (
    pd.concat(roc_frames, ignore_index=True)
    if roc_frames
    else pd.DataFrame()
)

pr_data = (
    pd.concat(pr_frames, ignore_index=True)
    if pr_frames
    else pd.DataFrame()
)

save_table(
    ranking,
    "10_event_ranking_metrics.csv"
)

save_table(
    roc_data,
    "11_ROC_curve_data.csv"
)

save_table(
    pr_data,
    "12_precision_recall_curve_data.csv"
)


# ============================================================
# 15. DAILY OPERATIONAL DECISIONS
# ============================================================

daily_frames = []

for split, df in aligned_data.items():

    for model in MODELS:

        threshold = threshold_lookup[
            (
                PRIMARY_PERCENTILE,
                PRIMARY_COST_RATIO,
                model
            )
        ]

        actual_event = (
            df["Actual"]
            >= PRIMARY_EVENT_THRESHOLD
        )

        warning = (
            df[model] >= threshold
        )

        outcome = np.select(
            [
                actual_event & warning,

                ~actual_event & ~warning,

                ~actual_event & warning,

                actual_event & ~warning
            ],

            ["TP", "TN", "FP", "FN"],

            default="Unknown"
        )

        daily_cost = np.select(
            [
                outcome == "FP",
                outcome == "FN"
            ],

            [
                FALSE_POSITIVE_COST,
                PRIMARY_COST_RATIO
            ],

            default=0
        )

        frame = pd.DataFrame({
            "Split": split,

            "Model": model,

            "Forecast_Date": df["date"],

            "Target_Date": df["target_date"],

            "Actual": df["Actual"],

            "Predicted": df[model],

            "Event_Threshold":
                PRIMARY_EVENT_THRESHOLD,

            "Warning_Threshold": threshold,

            "Actual_Event":
                actual_event.astype(int),

            "Warning": warning.astype(int),

            "Outcome": outcome,

            "Daily_Cost": daily_cost,

            "Cumulative_Cost":
                np.cumsum(daily_cost)
        })

        daily_frames.append(frame)

daily_decisions = pd.concat(
    daily_frames,
    ignore_index=True
)

save_table(
    daily_decisions,
    "13_primary_daily_decisions.csv"
)


# ============================================================
# 16. COST-SCENARIO WIN SUMMARY
# ============================================================

optimized_results = results[
    results["Strategy"].eq(
        "Cost_Optimized"
    )
].copy()

scenario_keys = [
    "Split",
    "Event_Percentile",
    "FN_Cost"
]

optimized_results["Minimum_Scenario_Cost"] = (
    optimized_results.groupby(
        scenario_keys
    )["Total_Cost"].transform("min")
)

optimized_results["Is_Cost_Winner"] = (
    optimized_results["Total_Cost"].eq(
        optimized_results[
            "Minimum_Scenario_Cost"
        ]
    )
)

winner_summary = (
    optimized_results.groupby(
        ["Split", "Model"],
        as_index=False
    )
    .agg(
        Scenarios=("Is_Cost_Winner", "size"),

        Lowest_Cost_Scenarios=(
            "Is_Cost_Winner",
            "sum"
        ),

        Mean_Cost_Per_100_Days=(
            "Cost_Per_100_Days",
            "mean"
        ),

        Mean_Recall=("Recall", "mean"),

        Mean_F1=("F1", "mean")
    )
)

winner_summary["Win_Percent"] = (
    100
    * winner_summary["Lowest_Cost_Scenarios"]
    / winner_summary["Scenarios"]
)

save_table(
    winner_summary,
    "14_cost_scenario_win_summary.csv"
)


# ============================================================
# 17. FIGURE 1 - EVENT PREVALENCE
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

x = np.arange(len(EVENT_PERCENTILES))

width = 0.24

for i, split in enumerate(
    ["train", "validation", "test"]
):

    subset = event_summary[
        event_summary["Split"].eq(split)
    ].set_index(
        "Event_Percentile"
    ).loc[EVENT_PERCENTILES]

    bars = ax.bar(
        x + (i - 1) * width,

        subset["Event_Prevalence_Percent"],

        width=width,

        label=split.title()
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        fontsize=9
    )

ax.set_xticks(
    x,
    [f"P{p}" for p in EVENT_PERCENTILES]
)

ax.set_ylabel("Event Prevalence (%)")

ax.set_title(
    "Training-Derived Pollution Event Prevalence"
)

ax.legend()

ax.set_ylim(
    0,
    event_summary[
        "Event_Prevalence_Percent"
    ].max() * 1.2
)

save_figure("01_event_prevalence.png")


# ============================================================
# 18. FIGURES 2-3 - PRIMARY OPERATIONAL COST
# ============================================================

for split in SPLITS:

    subset = primary[
        primary["Split"].eq(split)
    ]

    x = np.arange(len(MODELS))

    width = 0.36

    plt.figure(figsize=(12, 6))

    for i, strategy in enumerate([
        "Default",
        "Cost_Optimized"
    ]):

        values = subset[
            subset["Strategy"].eq(strategy)
        ].set_index("Model").loc[
            MODELS,
            "Total_Cost"
        ]

        bars = plt.bar(
            x + (i - 0.5) * width,

            values,

            width=width,

            label=strategy.replace("_", " "),

            color=[
                "#94A3B8",
                "#2563EB"
            ][i]
        )

        plt.bar_label(
            bars,
            fmt="%.0f",
            padding=3
        )

    plt.xticks(
        x,
        MODELS,
        rotation=15
    )

    plt.ylabel("Total Operational Cost")

    plt.title(
        f"{split.title()}: Default vs Optimized Cost"
    )

    plt.legend()

    plt.ylim(
        0,
        max(1, subset["Total_Cost"].max()) * 1.2
    )

    save_figure(
        f"02_operational_cost_{split}.png"
    )


# ============================================================
# 19. FIGURES 4-5 - CONFUSION MATRICES
# ============================================================

for split in SPLITS:

    subset = primary_optimized[
        primary_optimized["Split"].eq(split)
    ].set_index("Model")

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 9)
    )

    axes = axes.ravel()

    vmax = subset[
        ["TN", "FP", "FN", "TP"]
    ].to_numpy().max()

    for i, model in enumerate(MODELS):

        row = subset.loc[model]

        matrix = np.array([
            [row["TN"], row["FP"]],
            [row["FN"], row["TP"]]
        ], dtype=int)

        ax = axes[i]

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=vmax
        )

        for r in range(2):

            for c in range(2):

                ax.text(
                    c,
                    r,
                    str(matrix[r, c]),

                    ha="center",
                    va="center",

                    fontsize=16,

                    color=(
                        "white"
                        if matrix[r, c] > vmax / 2
                        else "black"
                    )
                )

        ax.set_xticks(
            [0, 1],
            ["No Warning", "Warning"]
        )

        ax.set_yticks(
            [0, 1],
            ["No Event", "Event"]
        )

        ax.set_title(
            f"{model}\n"
            f"Cost={row['Total_Cost']:.0f}"
        )

        ax.set_xlabel("Predicted Decision")

        ax.set_ylabel("Actual Outcome")

    axes[-1].axis("off")

    fig.suptitle(
        f"{split.title()}: Cost-Optimized "
        "Confusion Matrices",
        fontsize=16
    )

    save_figure(
        f"03_confusion_matrices_{split}.png"
    )


# ============================================================
# 20. FIGURES 6-7 - CLASSIFICATION METRICS
# ============================================================

for split in SPLITS:

    subset = primary_optimized[
        primary_optimized["Split"].eq(split)
    ].set_index("Model").loc[MODELS]

    x = np.arange(len(MODELS))

    width = 0.24

    plt.figure(figsize=(12, 6))

    for i, metric in enumerate([
        "Precision",
        "Recall",
        "F1"
    ]):

        bars = plt.bar(
            x + (i - 1) * width,

            subset[metric],

            width=width,

            label=metric
        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8,
            padding=2
        )

    plt.xticks(
        x,
        MODELS,
        rotation=15
    )

    plt.ylabel("Classification Score")

    plt.ylim(0, 1.15)

    plt.title(
        f"{split.title()}: High-Pollution "
        "Warning Performance"
    )

    plt.legend()

    save_figure(
        f"04_classification_metrics_{split}.png"
    )


# ============================================================
# 21. FIGURES 8-9 - ROC CURVES
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(8, 7))

    for model in MODELS:

        if roc_data.empty:

            continue

        curve = roc_data[
            roc_data["Split"].eq(split)

            & roc_data["Event_Percentile"].eq(
                PRIMARY_PERCENTILE
            )

            & roc_data["Model"].eq(model)
        ]

        auc = ranking[
            ranking["Split"].eq(split)

            & ranking["Event_Percentile"].eq(
                PRIMARY_PERCENTILE
            )

            & ranking["Model"].eq(model)
        ]["ROC_AUC"].iloc[0]

        if curve.empty:

            continue

        plt.plot(
            curve["FPR"],
            curve["TPR"],

            color=COLORS[model],

            linewidth=2,

            label=f"{model} ({auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "k--",
        label="Random Ranking"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(
        f"{split.title()}: ROC Curves"
    )

    plt.legend(loc="lower right")

    save_figure(
        f"05_ROC_curves_{split}.png"
    )


# ============================================================
# 22. FIGURES 10-11 - PRECISION-RECALL CURVES
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(8, 7))

    for model in MODELS:

        if pr_data.empty:

            continue

        curve = pr_data[
            pr_data["Split"].eq(split)

            & pr_data["Event_Percentile"].eq(
                PRIMARY_PERCENTILE
            )

            & pr_data["Model"].eq(model)
        ]

        ap = ranking[
            ranking["Split"].eq(split)

            & ranking["Event_Percentile"].eq(
                PRIMARY_PERCENTILE
            )

            & ranking["Model"].eq(model)
        ]["Average_Precision"].iloc[0]

        if curve.empty:

            continue

        plt.plot(
            curve["Recall"],
            curve["Precision"],

            color=COLORS[model],

            linewidth=2,

            label=f"{model} (AP={ap:.3f})"
        )

    prevalence = (
        aligned_data[split]["Actual"]
        >= PRIMARY_EVENT_THRESHOLD
    ).mean()

    plt.axhline(
        prevalence,

        color="black",

        linestyle="--",

        label=f"Prevalence={prevalence:.3f}"
    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title(
        f"{split.title()}: Precision-Recall Curves"
    )

    plt.legend()

    save_figure(
        f"06_precision_recall_{split}.png"
    )


# ============================================================
# 23. FIGURES 12-13 - COST-RATIO SENSITIVITY
# ============================================================

for split in SPLITS:

    subset = optimized_results[
        optimized_results["Split"].eq(split)

        & optimized_results[
            "Event_Percentile"
        ].eq(PRIMARY_PERCENTILE)
    ]

    plt.figure(figsize=(11, 6))

    for model in MODELS:

        group = subset[
            subset["Model"].eq(model)
        ].sort_values("FN_Cost")

        plt.plot(
            group["FN_Cost"],

            group["Cost_Per_100_Days"],

            marker="o",

            linewidth=2,

            color=COLORS[model],

            label=model
        )

    plt.xticks(COST_RATIOS)

    plt.xlabel("False-Negative Cost Multiplier")

    plt.ylabel("Operational Cost per 100 Days")

    plt.title(
        f"{split.title()}: Cost-Ratio Sensitivity"
    )

    plt.legend()

    save_figure(
        f"07_cost_ratio_sensitivity_{split}.png"
    )


# ============================================================
# 24. FIGURES 14-15 - EVENT THRESHOLD SENSITIVITY
# ============================================================

for split in SPLITS:

    subset = optimized_results[
        optimized_results["Split"].eq(split)

        & optimized_results["FN_Cost"].eq(
            PRIMARY_COST_RATIO
        )
    ]

    plt.figure(figsize=(11, 6))

    for model in MODELS:

        group = subset[
            subset["Model"].eq(model)
        ].sort_values("Event_Percentile")

        plt.plot(
            group["Event_Percentile"],

            group["Cost_Per_100_Days"],

            marker="o",

            linewidth=2,

            color=COLORS[model],

            label=model
        )

    plt.xticks(
        EVENT_PERCENTILES,

        [f"P{p}" for p in EVENT_PERCENTILES]
    )

    plt.xlabel("Training-Derived Event Definition")

    plt.ylabel("Operational Cost per 100 Days")

    plt.title(
        f"{split.title()}: Event Definition Sensitivity"
    )

    plt.legend()

    save_figure(
        f"08_event_sensitivity_{split}.png"
    )


# ============================================================
# 25. FIGURE 16 - OPTIMIZED WARNING THRESHOLDS
# ============================================================

plt.figure(figsize=(11, 6))

for model in MODELS:

    group = threshold_results[
        threshold_results["Model"].eq(model)

        & threshold_results[
            "Event_Percentile"
        ].eq(PRIMARY_PERCENTILE)
    ].sort_values("FN_Cost")

    plt.plot(
        group["FN_Cost"],

        group["Warning_Threshold"],

        marker="o",

        linewidth=2,

        color=COLORS[model],

        label=model
    )

plt.axhline(
    PRIMARY_EVENT_THRESHOLD,

    color="black",

    linestyle="--",

    label="Actual Event Threshold"
)

plt.xticks(COST_RATIOS)

plt.xlabel("False-Negative Cost Multiplier")

plt.ylabel("Optimized Warning Threshold")

plt.title(
    "Validation-Optimized Warning Thresholds"
)

plt.legend()

save_figure("09_warning_thresholds.png")


# ============================================================
# 26. FIGURES 17-18 - MISSED EVENTS AND FALSE ALARMS
# ============================================================

for split in SPLITS:

    subset = primary_optimized[
        primary_optimized["Split"].eq(split)
    ].set_index("Model").loc[MODELS]

    x = np.arange(len(MODELS))

    width = 0.36

    plt.figure(figsize=(12, 6))

    fp_bars = plt.bar(
        x - width / 2,

        subset["FP"],

        width=width,

        color="#D97706",

        label="False Alarms"
    )

    fn_bars = plt.bar(
        x + width / 2,

        subset["FN"],

        width=width,

        color="#DC2626",

        label="Missed Events"
    )

    plt.bar_label(fp_bars, padding=3)

    plt.bar_label(fn_bars, padding=3)

    plt.xticks(
        x,
        MODELS,
        rotation=15
    )

    plt.ylabel("Number of Days")

    plt.title(
        f"{split.title()}: Warning Errors"
    )

    plt.legend()

    plt.ylim(
        0,

        max(
            1,
            subset[["FP", "FN"]]
            .to_numpy().max()
        ) * 1.2
    )

    save_figure(
        f"10_warning_errors_{split}.png"
    )


# ============================================================
# 27. FIGURES 19-20 - CUMULATIVE OPERATIONAL COST
# ============================================================

for split in SPLITS:

    plt.figure(figsize=(13, 6))

    for model in MODELS:

        group = daily_decisions[
            daily_decisions["Split"].eq(split)

            & daily_decisions["Model"].eq(model)
        ]

        plt.plot(
            group["Target_Date"],

            group["Cumulative_Cost"],

            color=COLORS[model],

            linewidth=2,

            label=model
        )

    plt.xlabel("Target Date")

    plt.ylabel("Cumulative Operational Cost")

    plt.title(
        f"{split.title()}: Accumulated Warning Cost"
    )

    plt.legend()

    save_figure(
        f"11_cumulative_cost_{split}.png"
    )


# ============================================================
# 28. FIGURE 21 - PRIMARY THRESHOLD SEARCH
# ============================================================

plt.figure(figsize=(12, 6))

for model in MODELS:

    group = threshold_search[
        threshold_search["Model"].eq(model)

        & threshold_search[
            "Event_Percentile"
        ].eq(PRIMARY_PERCENTILE)

        & threshold_search["FN_Cost"].eq(
            PRIMARY_COST_RATIO
        )
    ].sort_values("Warning_Threshold")

    plt.plot(
        group["Warning_Threshold"],

        group["Total_Cost"],

        color=COLORS[model],

        linewidth=1.5,

        label=model
    )

    selected = threshold_lookup[
        (
            PRIMARY_PERCENTILE,
            PRIMARY_COST_RATIO,
            model
        )
    ]

    selected_cost = group[
        group["Warning_Threshold"].eq(selected)
    ]["Total_Cost"].iloc[0]

    plt.scatter(
        selected,

        selected_cost,

        color=COLORS[model],

        s=65,

        zorder=5
    )

plt.axvline(
    PRIMARY_EVENT_THRESHOLD,

    color="black",

    linestyle="--",

    label="Actual Event Threshold"
)

plt.xlabel("Candidate Warning Threshold")

plt.ylabel("Validation Operational Cost")

plt.title(
    "Validation-Only Cost Optimization"
)

plt.legend()

save_figure("12_primary_threshold_search.png")


# ============================================================
# 29. FIGURE 22 - OPERATIONAL BASELINE COMPARISON
# ============================================================

test_primary = primary_optimized[
    primary_optimized["Split"].eq("test")
].copy()

test_baselines = baselines[
    baselines["Split"].eq("test")

    & baselines["Event_Percentile"].eq(
        PRIMARY_PERCENTILE
    )

    & baselines["FN_Cost"].eq(
        PRIMARY_COST_RATIO
    )
]

plot_labels = (
    test_primary["Model"].tolist()
    + test_baselines["Policy"].tolist()
)

plot_costs = (
    test_primary["Total_Cost"].tolist()
    + test_baselines["Total_Cost"].tolist()
)

plt.figure(figsize=(12, 6))

bars = plt.bar(
    plot_labels,

    plot_costs,

    color=[
        COLORS.get(name, "#94A3B8")
        for name in plot_labels
    ]
)

plt.bar_label(
    bars,
    fmt="%.0f",
    padding=3
)

plt.xticks(rotation=20)

plt.ylabel("Test Operational Cost")

plt.title(
    "Forecast-Based Warning Policies vs Trivial Policies"
)

plt.ylim(
    0,
    max(1, max(plot_costs)) * 1.2
)

save_figure("13_operational_baselines.png")


# ============================================================
# 30. FIGURE 23 - SCENARIO WINS
# ============================================================

plt.figure(figsize=(12, 6))

x = np.arange(len(MODELS))

width = 0.36

for i, split in enumerate(SPLITS):

    group = winner_summary[
        winner_summary["Split"].eq(split)
    ].set_index("Model").loc[MODELS]

    bars = plt.bar(
        x + (i - 0.5) * width,

        group["Lowest_Cost_Scenarios"],

        width=width,

        label=split.title()
    )

    plt.bar_label(
        bars,
        padding=3
    )

plt.xticks(
    x,
    MODELS,
    rotation=15
)

plt.ylabel("Lowest-Cost Scenarios (Including Ties)")

plt.ylim(0, 17)

plt.title(
    "Operational Cost Performance Across 15 Scenarios"
)

plt.legend()

save_figure("14_cost_scenario_wins.png")


# ============================================================
# 31. FIGURE 24 - TEST COST SENSITIVITY HEATMAP
# ============================================================

test_scenarios = optimized_results[
    optimized_results["Split"].eq("test")
]

scenario_matrix = test_scenarios.pivot(
    index="Model",

    columns=[
        "Event_Percentile",
        "FN_Cost"
    ],

    values="Cost_Per_100_Days"
).loc[MODELS]

matrix = scenario_matrix.to_numpy()

plt.figure(figsize=(17, 6))

plt.imshow(
    matrix,

    cmap="YlOrRd",

    aspect="auto"
)

plt.colorbar(
    label="Cost per 100 Days"
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        plt.text(
            j,
            i,

            f"{matrix[i, j]:.1f}",

            ha="center",

            va="center",

            fontsize=8
        )

plt.yticks(
    range(len(MODELS)),
    MODELS
)

plt.xticks(
    range(len(scenario_matrix.columns)),

    [
        f"P{p}\n{r}:1"

        for p, r in scenario_matrix.columns
    ],

    fontsize=9
)

plt.title(
    "Test Operational Cost Across Event and Risk Scenarios"
)

save_figure("15_test_cost_heatmap.png")


# ============================================================
# 32. FINAL PRIMARY LEADERBOARD
# ============================================================

primary_leaderboard = primary_optimized.merge(
    ranking[[
        "Split",
        "Model",
        "Event_Percentile",
        "ROC_AUC",
        "Average_Precision"
    ]],

    on=[
        "Split",
        "Model",
        "Event_Percentile"
    ],

    validate="one_to_one"
)

primary_leaderboard["Cost_Rank"] = (
    primary_leaderboard.groupby(
        "Split"
    )["Total_Cost"].rank(
        method="min",
        ascending=True
    ).astype(int)
)

primary_leaderboard = (
    primary_leaderboard.sort_values([
        "Split",
        "Cost_Rank",
        "FN",
        "FP"
    ])
)

save_table(
    primary_leaderboard,
    "15_final_primary_leaderboard.csv"
)


# ============================================================
# 33. INTEGRITY CHECKS
# ============================================================

checks = []


def check(name, condition):

    checks.append({
        "Check": name,

        "Status":
            "PASS" if condition else "FAIL"
    })


check(
    "Training sample count",
    len(training) == 1271
)

check(
    "Validation sample count",
    len(aligned_data["validation"]) == 304
)

check(
    "Test sample count",
    len(aligned_data["test"]) == 230
)

check(
    "Training-derived event thresholds",

    all(
        np.isclose(
            threshold,

            np.percentile(
                training["target"],
                percentile
            )
        )

        for percentile, threshold
        in event_thresholds.items()
    )
)

check(
    "75 optimized threshold configurations",
    len(threshold_results) == 75
)

check(
    "300 evaluation configurations",
    len(results) == 300
)

check(
    "Thresholds optimized on validation only",

    threshold_results[
        "Optimization_Split"
    ].eq("validation").all()
)

threshold_consistency = (
    optimized_results.groupby([
        "Model",
        "Event_Percentile",
        "FN_Cost"
    ])["Warning_Threshold"].nunique()
)

check(
    "Identical optimized thresholds on validation and test",

    threshold_consistency.eq(1).all()
)

check(
    "Confusion matrix counts consistent",

    (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
    ).eq(results["Samples"]).all()
)

check(
    "Operational cost calculation correct",

    np.allclose(
        results["Total_Cost"],

        results["FN"] * results["FN_Cost"]

        + results["FP"] * results["FP_Cost"]
    )
)

validation_effect = optimization_effect[
    optimization_effect["Split"].eq(
        "validation"
    )
]

check(
    "Optimized validation cost never exceeds default cost",

    validation_effect[
        "Cost_Reduction"
    ].ge(-1e-8).all()
)

check(
    "Primary daily decision count",

    len(daily_decisions)
    == (304 + 230) * len(MODELS)
)

daily_cost_check = (
    daily_decisions.groupby([
        "Split",
        "Model"
    ], as_index=False)["Daily_Cost"].sum()
    .merge(
        primary_optimized[[
            "Split",
            "Model",
            "Total_Cost"
        ]],

        on=["Split", "Model"],

        validate="one_to_one"
    )
)

check(
    "Daily costs match primary total costs",

    np.allclose(
        daily_cost_check["Daily_Cost"],

        daily_cost_check["Total_Cost"]
    )
)

check(
    "Chronological separation maintained",

    training["target_date"].max()
    < aligned_data["validation"]["date"].min()

    and

    aligned_data["validation"]["target_date"].max()
    < aligned_data["test"]["date"].min()
)

integrity = pd.DataFrame(checks)

save_table(
    integrity,
    "16_integrity_checks.csv"
)

print("\n--- FINAL INTEGRITY CHECKS ---")

print(
    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all()


# ============================================================
# 34. FINAL RESULTS
# ============================================================

print("\n" + "=" * 85)

print("FINAL PRIMARY COST-SENSITIVE LEADERBOARD")

print("=" * 85)

final_columns = [
    "Split",
    "Cost_Rank",
    "Model",
    "Warning_Threshold",
    "FP",
    "FN",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Total_Cost",
    "Cost_Per_100_Days"
]

print(
    primary_leaderboard[final_columns]
    .round(4)
    .to_string(index=False)
)

print("\n--- PRIMARY GARA-NET V2 COMPARISON ---")

primary_comparisons = comparisons[
    comparisons["Event_Percentile"].eq(
        PRIMARY_PERCENTILE
    )

    & comparisons["FN_Cost"].eq(
        PRIMARY_COST_RATIO
    )
]

print(
    primary_comparisons[[
        "Split",
        "Reference_Model",
        "Reference_Cost",
        "GARA_Cost",
        "Cost_Reduction_Percent",
        "Reference_FN",
        "GARA_FN",
        "Lower_Cost_Model"
    ]].round(4).to_string(index=False)
)

print("\n--- EFFECT OF WARNING OPTIMIZATION ---")

primary_effect = optimization_effect[
    optimization_effect["Event_Percentile"].eq(
        PRIMARY_PERCENTILE
    )

    & optimization_effect["FN_Cost"].eq(
        PRIMARY_COST_RATIO
    )
]

print(
    primary_effect[[
        "Split",
        "Model",
        "Total_Cost_Default",
        "Total_Cost_Optimized",
        "Cost_Reduction_Percent",
        "Missed_Events_Prevented",
        "Additional_False_Alarms"
    ]].round(4).to_string(index=False)
)

print("\n--- OPERATIONAL BASELINE COMPARISON ---")

primary_operational = operational_comparison[
    operational_comparison[
        "Event_Percentile"
    ].eq(PRIMARY_PERCENTILE)

    & operational_comparison["FN_Cost"].eq(
        PRIMARY_COST_RATIO
    )
]

print(
    primary_operational[[
        "Split",
        "Model",
        "Total_Cost",
        "Selected_Trivial_Policy",
        "Selected_Trivial_Policy_Cost",
        "Operational_Cost_Skill"
    ]].round(4).to_string(index=False)
)

print("\n--- COST SCENARIO WIN SUMMARY ---")

print(
    winner_summary.round(4)
    .to_string(index=False)
)


# ============================================================
# 35. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

test_leaderboard = primary_leaderboard[
    primary_leaderboard["Split"].eq("test")
]

validation_leaderboard = primary_leaderboard[
    primary_leaderboard["Split"].eq("validation")
]

best_test_models = test_leaderboard[
    test_leaderboard["Cost_Rank"].eq(1)
]["Model"].tolist()

best_validation_models = validation_leaderboard[
    validation_leaderboard["Cost_Rank"].eq(1)
]["Model"].tolist()

gara_test = test_leaderboard[
    test_leaderboard["Model"].eq(PROPOSED)
].iloc[0]

overview = pd.DataFrame([{
    "Forecast_Horizon_Days": HORIZON,

    "Training_Samples": len(training),

    "Validation_Samples": 304,

    "Test_Samples": 230,

    "Total_Models": len(MODELS),

    "Primary_Event_Percentile":
        PRIMARY_PERCENTILE,

    "Primary_Event_Threshold":
        PRIMARY_EVENT_THRESHOLD,

    "Primary_FN_Cost":
        PRIMARY_COST_RATIO,

    "Primary_FP_Cost":
        FALSE_POSITIVE_COST,

    "Threshold_Optimization_Experiments":
        len(threshold_results),

    "Evaluation_Configurations":
        len(results),

    "Cost_Scenarios_Per_Model":
        len(EVENT_PERCENTILES)
        * len(COST_RATIOS),

    "Best_Validation_Cost_Models":
        ", ".join(best_validation_models),

    "Best_Test_Cost_Models":
        ", ".join(best_test_models),

    "GARA_Test_Cost":
        gara_test["Total_Cost"],

    "GARA_Test_Cost_Rank":
        gara_test["Cost_Rank"],

    "GARA_Test_Recall":
        gara_test["Recall"],

    "GARA_Test_False_Negatives":
        gara_test["FN"],

    "GARA_Test_False_Positives":
        gara_test["FP"],

    "Integrity_Checks_Passed":
        int(integrity["Status"].eq("PASS").sum()),

    "Test_Threshold_Optimization": False,

    "Models_Retrained": False,

    "Runtime_Seconds": runtime
}])

save_table(
    overview,
    "17_final_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 10C COMPLETED SUCCESSFULLY")

print("=" * 85)

print(
    overview.T.to_string(header=False)
)

print("\nRuntime:", round(runtime, 2), "seconds")

print("Tables saved to:", TABLES)

print("Figures saved to:", FIGURES)

print("\nIMPORTANT SCIENTIFIC NOTES:")

print(
    "1. Event thresholds are statistical training "
    "percentiles, not official health thresholds."
)

print(
    "2. Cost units are hypothetical relative "
    "operational costs."
)

print(
    "3. Warning thresholds are optimized exclusively "
    "on validation data."
)

print(
    "4. Test evaluation uses unchanged warning thresholds."
)

print(
    "5. ROC-AUC and average precision use regression "
    "predictions as ranking scores, not probabilities."
)

print(
    "6. A lower RMSE does not necessarily imply "
    "a lower operational cost."
)

print(
    "7. Scenario wins include ties and are descriptive, "
    "not independent statistical trials."
)

print(
    "8. Cost skill relative to the validation-selected "
    "trivial policy is the operational comparison."
)

print(
    "9. Test cost improvement is not guaranteed "
    "by validation threshold optimization."
)

print(
    "10. Previously inspected evaluation periods "
    "provide retrospective evidence."
)

print(
    "11. No original models, datasets or predictions "
    "have been modified."
)
