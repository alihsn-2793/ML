
# ============================================================
# KARACHI PM2.5 FORECASTING - MACHINE LEARNING CEP
# STAGE 11B - MATCHED ABLATION STUDY
# ============================================================

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

START = time.perf_counter()

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\TEXON WARE\OneDrive\Desktop"
) / "Karachi_CEP_Results"

SOURCE = ROOT / "tables" / "GARA_Net_V2"

PRED = ROOT / "predictions"

STAT = ROOT / "tables" / "Statistical_Significance"

TABLES = ROOT / "tables" / "Ablation_Study"

FIGURES = ROOT / "figures" / "Ablation_Study"

for folder in [TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

FULL = "GARA-Net V2"

RF = "Random Forest Only"

VARIANTS = [

    "GARA-Net V2",

    "V2 Without Augmentation",

    "V2 Without Reliability",

    "V2 Without Residual",

    "V2 Equal Gate",

    "V2 Static Gate",

    RF
]

SHORT = {

    FULL: "Full GARA V2",

    "V2 Without Augmentation": "No Augmentation",

    "V2 Without Reliability": "No Reliability",

    "V2 Without Residual": "No Residual",

    "V2 Equal Gate": "Equal Gate",

    "V2 Static Gate": "Static Gate",

    RF: "RF Only"
}

IDS = {
    name: f"A{i}"
    for i, name in enumerate(VARIANTS)
}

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

print("STAGE 11B - MATCHED ABLATION STUDY")

print("=" * 85)

# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def load_csv(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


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

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(
        predicted, dtype=float
    )

    return np.sqrt(
        np.mean((actual - predicted) ** 2)
    )


def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(
        predicted, dtype=float
    )

    error = predicted - actual

    nonzero = np.abs(actual) > 1e-12

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    return {

        "Samples": len(actual),

        "MAE": np.mean(np.abs(error)),

        "RMSE": np.sqrt(
            np.mean(error ** 2)
        ),

        "R2": (
            1 - np.sum(error ** 2)
            / denominator
            if denominator > 0
            else np.nan
        ),

        "MAPE": (
            100 * np.mean(
                np.abs(
                    error[nonzero]
                    / actual[nonzero]
                )
            )
            if nonzero.any()
            else np.nan
        )
    }


# ============================================================
# 3. LOAD ORIGINAL MATCHED ABLATION RESULTS
# ============================================================

cv = load_csv(

    SOURCE / "04_matched_ablation.csv"
)

final = load_csv(

    SOURCE / "06_final_ablation.csv"
)

required_cv = [

    "Variant",

    "Natural_CV_RMSE",

    "Gap_CV_RMSE",

    "Selection_Score",

    "Expert_Set",

    "Augmentation_Weight",

    "Reliability",

    "Error_Learner",

    "Residual_Learner",

    "Gate",

    "Temperature",

    "Alpha",

    "Beta"
]

required_final = [

    "Variant",

    "Split",

    "Samples",

    "MAE",

    "RMSE",

    "R2",

    "MAPE"
]

for col in required_cv:

    assert col in cv.columns, (
        f"Missing CV column: {col}"
    )

for col in required_final:

    assert col in final.columns, (
        f"Missing final column: {col}"
    )

assert len(cv) == 6

assert len(final) == 12

assert set(cv["Variant"]) == set(
    VARIANTS[:-1]
)

assert set(final["Variant"]) == set(
    VARIANTS[:-1]
)

final["Split"] = (

    final["Split"]
    .astype(str)
    .str.lower()
)

assert set(final["Split"]) == {
    "validation", "test"
}

assert not final.duplicated(

    ["Variant", "Split"]

).any()

assert cv["Variant"].is_unique

print("\nOriginal matched variants loaded:", len(cv))

print("Original final evaluations:", len(final))

# ============================================================
# 4. VERIFY MATCHED CONFIGURATIONS
# ============================================================

base = cv.loc[

    cv["Variant"].eq(FULL)

].iloc[0]

config_columns = [

    "Expert_Set",

    "Augmentation_Weight",

    "Reliability",

    "Error_Learner",

    "Residual_Learner",

    "Gate",

    "Temperature",

    "Alpha",

    "Beta"
]

expected_changes = {

    FULL: set(),

    "V2 Without Augmentation": {
        "Augmentation_Weight"
    },

    "V2 Without Reliability": {
        "Reliability"
    },

    "V2 Without Residual": {
        "Beta"
    },

    "V2 Equal Gate": {
        "Gate", "Temperature"
    },

    "V2 Static Gate": {
        "Gate", "Temperature"
    }
}

config_rows = []

for _, row in cv.iterrows():

    changed = {

        col for col in config_columns

        if row[col] != base[col]
    }

    expected = expected_changes[
        row["Variant"]
    ]

    config_rows.append({

        "Variant": row["Variant"],

        "Changed_Parameters":
            ", ".join(sorted(changed)),

        "Expected_Parameters":
            ", ".join(sorted(expected)),

        "Status": (
            "PASS"
            if changed == expected
            else "FAIL"
        )
    })

configuration_audit = pd.DataFrame(
    config_rows
)

save_table(

    configuration_audit,

    "01_configuration_audit.csv"
)

assert configuration_audit[
    "Status"
].eq("PASS").all()

assert base["Expert_Set"] == "RF_Ridge"

assert base["Gate"] == "Error_Aware"

assert np.isclose(base["Alpha"], 0.75)

assert np.isclose(base["Beta"], 0.25)

assert np.isclose(base["Temperature"], 2.0)

assert np.isclose(
    base["Augmentation_Weight"], 1.0
)

assert str(base["Reliability"]).lower() == "true"

# Verify that each intervention has the intended value.

indexed = cv.set_index("Variant")

assert np.isclose(

    indexed.loc[
        "V2 Without Augmentation",
        "Augmentation_Weight"
    ],

    0.0
)

assert str(

    indexed.loc[
        "V2 Without Reliability",
        "Reliability"
    ]

).lower() == "false"

assert np.isclose(

    indexed.loc[
        "V2 Without Residual",
        "Beta"
    ],

    0.0
)

assert indexed.loc[
    "V2 Equal Gate", "Gate"
] == "Equal"

assert indexed.loc[
    "V2 Static Gate", "Gate"
] == "Static"

save_table(

    cv[["Variant"] + config_columns],

    "02_matched_configurations.csv"
)

print("\nMatched configuration audit: PASSED")

# ============================================================
# 5. VERIFY FULL MODEL REPRODUCTION
# ============================================================

expected = {

    "validation": 17.757624,

    "test": 19.294916
}

for split, value in expected.items():

    row = final.loc[

        final["Variant"].eq(FULL)

        & final["Split"].eq(split)

    ].iloc[0]

    assert np.isclose(

        row["RMSE"],

        value,

        atol=0.005,

        rtol=0
    ), f"Full model mismatch: {split}"

    expected_n = (
        304 if split == "validation"
        else 230
    )

    assert final.loc[

        final["Split"].eq(split),

        "Samples"

    ].eq(expected_n).all()

print("Original full-model reproduction: PASSED")

# ============================================================
# 6. LOAD ORIGINAL OUT-OF-FOLD EXPERT PREDICTIONS
# ============================================================

oof = load_csv(

    PRED / "GARA_Net_V2_H1_Expert_OOF.csv"
)

aug = load_csv(

    PRED / "GARA_Net_V2_H1_Augmented_OOF.csv"
)

for frame in [oof, aug]:

    for col in ["Fold", "target", "RF"]:

        assert col in frame.columns, (
            f"OOF column missing: {col}"
        )

assert len(oof) == 1038

assert len(aug) == 240

oof["Fold"] = oof["Fold"].astype(int)

aug["Fold"] = aug["Fold"].astype(int)

META_FOLDS = [2, 3, 4, 5]

natural_oof = oof.loc[

    oof["Fold"].isin(META_FOLDS)

].copy()

gap_oof = aug.loc[

    aug["Fold"].isin(META_FOLDS)

].copy()

assert "Artificial_Gap" in gap_oof.columns

assert set(natural_oof["Fold"]) == set(
    META_FOLDS
)

assert set(gap_oof["Fold"]) == set(
    META_FOLDS
)

assert np.isfinite(

    natural_oof[["target", "RF"]]
    .to_numpy(dtype=float)

).all()

assert np.isfinite(

    gap_oof[["target", "RF"]]
    .to_numpy(dtype=float)

).all()

# ============================================================
# 7. MATCHED RF-ONLY META-CV CONTROL
# ============================================================
#
# Match the original four meta-validation folds.
#
# Natural score:
# Mean RMSE across folds.
#
# Gap score:
# Mean gap-length RMSE within each fold,
# then mean across folds.
#
# This reproduces the Stage 9B aggregation protocol.
# ============================================================

rf_fold_rows = []

rf_gap_rows = []

for fold in META_FOLDS:

    natural = natural_oof.loc[

        natural_oof["Fold"].eq(fold)

    ]

    disturbed = gap_oof.loc[

        gap_oof["Fold"].eq(fold)

    ]

    gap_scores = []

    for length, group in disturbed.groupby(

        "Artificial_Gap"
    ):

        score = rmse(

            group["target"],

            group["RF"]
        )

        gap_scores.append(score)

        rf_gap_rows.append({

            "Fold": fold,

            "Gap_Days": length,

            "Samples": len(group),

            "RF_RMSE": score
        })

    assert len(gap_scores) > 0

    rf_fold_rows.append({

        "Fold": fold,

        "Natural_Samples": len(natural),

        "Artificial_Gap_Samples":
            len(disturbed),

        "Natural_CV_RMSE": rmse(

            natural["target"],

            natural["RF"]
        ),

        "Gap_CV_RMSE":
            np.mean(gap_scores)
    })

rf_folds = pd.DataFrame(rf_fold_rows)

rf_gap_details = pd.DataFrame(rf_gap_rows)

rf_natural = rf_folds[
    "Natural_CV_RMSE"
].mean()

rf_gap = rf_folds[
    "Gap_CV_RMSE"
].mean()

rf_cv = pd.DataFrame([{

    "Variant": RF,

    "Natural_CV_RMSE": rf_natural,

    "Gap_CV_RMSE": rf_gap,

    "Natural_CV_SD": rf_folds[
        "Natural_CV_RMSE"
    ].std(ddof=1),

    "Selection_Score":
        0.8 * rf_natural + 0.2 * rf_gap
}])

save_table(

    rf_folds,

    "03_matched_RF_fold_results.csv"
)

save_table(

    rf_gap_details,

    "04_matched_RF_gap_results.csv"
)

# ============================================================
# 8. COMPLETE META-CV ABLATION TABLE
# ============================================================

cv_all = pd.concat(

    [cv, rf_cv],

    ignore_index=True
)

cv_all["Experiment_ID"] = (

    cv_all["Variant"].map(IDS)
)

cv_all["Meta_Folds"] = 4

cv_all["Natural_RMSE_Rank"] = (

    cv_all["Natural_CV_RMSE"]
    .rank(method="min")
    .astype(int)
)

cv_all["Gap_RMSE_Rank"] = (

    cv_all["Gap_CV_RMSE"]
    .rank(method="min")
    .astype(int)
)

cv_all["Selection_Score_Rank"] = (

    cv_all["Selection_Score"]
    .rank(method="min")
    .astype(int)
)

cv_all = cv_all.sort_values(

    "Experiment_ID"
).reset_index(drop=True)

save_table(

    cv_all,

    "05_complete_meta_cv_ablation.csv"
)

# ============================================================
# 9. RF-ONLY VALIDATION AND TEST CONTROL
# ============================================================

rf_final_rows = []

for split, expected_n in [

    ("validation", 304),

    ("test", 230)
]:

    frame = load_csv(

        STAT /

        f"01_aligned_{split}_predictions.csv"
    )

    assert len(frame) == expected_n

    assert frame["date"].is_unique

    assert frame["target_date"].is_unique

    assert np.isfinite(

        frame[["Actual", "Random Forest"]]
        .to_numpy(dtype=float)

    ).all()

    rf_final_rows.append({

        "Variant": RF,

        "Split": split,

        **metrics(

            frame["Actual"],

            frame["Random Forest"]
        )
    })

rf_final = pd.DataFrame(rf_final_rows)

final_all = pd.concat(

    [final, rf_final],

    ignore_index=True
)

final_all["Experiment_ID"] = (

    final_all["Variant"].map(IDS)
)

final_all["RMSE_Rank"] = (

    final_all.groupby("Split")["RMSE"]

    .rank(method="min")

    .astype(int)
)

final_all = final_all.sort_values([

    "Split", "Experiment_ID"

]).reset_index(drop=True)

save_table(

    final_all,

    "06_complete_final_ablation.csv"
)

# ============================================================
# 10. COMPONENT CONTRIBUTION ANALYSIS
# ============================================================
#
# Delta = Ablated RMSE - Full model RMSE
#
# Positive delta:
# Removing the component worsens performance.
#
# Negative delta:
# Removing the component improves performance.
#
# These are descriptive effects, not significance tests.
# ============================================================

contribution_rows = []

cv_reference = cv_all.loc[

    cv_all["Variant"].eq(FULL)

].iloc[0]

for _, row in cv_all.iterrows():

    if row["Variant"] == FULL:

        continue

    for metric in [

        "Natural_CV_RMSE",

        "Gap_CV_RMSE",

        "Selection_Score"
    ]:

        full_value = cv_reference[metric]

        ablated_value = row[metric]

        delta = ablated_value - full_value

        contribution_rows.append({

            "Variant": row["Variant"],

            "Evaluation": metric,

            "Full_Model_Value": full_value,

            "Ablated_Value": ablated_value,

            "Absolute_Change": delta,

            "Change_Percent":
                100 * delta / full_value
        })

for split in ["validation", "test"]:

    group = final_all.loc[

        final_all["Split"].eq(split)

    ]

    full_value = group.loc[

        group["Variant"].eq(FULL),

        "RMSE"

    ].iloc[0]

    for _, row in group.iterrows():

        if row["Variant"] == FULL:

            continue

        delta = row["RMSE"] - full_value

        contribution_rows.append({

            "Variant": row["Variant"],

            "Evaluation": split,

            "Full_Model_Value": full_value,

            "Ablated_Value": row["RMSE"],

            "Absolute_Change": delta,

            "Change_Percent":
                100 * delta / full_value
        })

contributions = pd.DataFrame(
    contribution_rows
)

contributions["Interpretation"] = np.select(

    [

        contributions["Absolute_Change"] > 1e-8,

        contributions["Absolute_Change"] < -1e-8
    ],

    [

        "Full model numerically better",

        "Ablated variant numerically better"
    ],

    default="Numerical tie"
)

contributions["Experiment_ID"] = (

    contributions["Variant"].map(IDS)
)

save_table(

    contributions,

    "07_component_contributions.csv"
)

# ============================================================
# 11. CONSOLIDATED ABLATION MATRIX
# ============================================================

matrix = contributions.pivot(

    index="Variant",

    columns="Evaluation",

    values="Change_Percent"
)

evaluation_order = [

    "Natural_CV_RMSE",

    "Gap_CV_RMSE",

    "Selection_Score",

    "validation",

    "test"
]

matrix = matrix.reindex(

    index=VARIANTS[1:],

    columns=evaluation_order
)

save_table(

    matrix.reset_index(),

    "08_component_contribution_matrix.csv"
)

# ============================================================
# 12. COMPONENT CONSISTENCY SUMMARY
# ============================================================

summary_rows = []

for variant in VARIANTS[1:]:

    row = matrix.loc[variant]

    positive = int((row > 1e-8).sum())

    negative = int((row < -1e-8).sum())

    ties = len(row) - positive - negative

    if positive == len(row):

        conclusion = (
            "Consistent numerical benefit"
        )

    elif negative == len(row):

        conclusion = (
            "Consistent numerical disadvantage"
        )

    else:

        conclusion = (
            "Mixed or negligible contribution"
        )

    summary_rows.append({

        "Experiment_ID": IDS[variant],

        "Variant": variant,

        "Natural_CV_Change_Percent":
            row["Natural_CV_RMSE"],

        "Gap_CV_Change_Percent":
            row["Gap_CV_RMSE"],

        "Validation_Change_Percent":
            row["validation"],

        "Test_Change_Percent":
            row["test"],

        "Positive_Comparisons": positive,

        "Negative_Comparisons": negative,

        "Ties": ties,

        "Conclusion": conclusion
    })

component_summary = pd.DataFrame(
    summary_rows
)

save_table(

    component_summary,

    "09_component_consistency_summary.csv"
)

# ============================================================
# 13. AUGMENTATION AND RESIDUAL CONTRIBUTIONS
# ============================================================

focused = contributions.loc[

    contributions["Variant"].isin([

        "V2 Without Augmentation",

        "V2 Without Residual"
    ])

].copy()

save_table(

    focused,

    "10_augmentation_residual_analysis.csv"
)

# ============================================================
# 14. GATE COMPARISON
# ============================================================

gate_names = [

    FULL,

    "V2 Equal Gate",

    "V2 Static Gate"
]

gate_cv = cv_all.loc[

    cv_all["Variant"].isin(gate_names),

    [

        "Variant",

        "Natural_CV_RMSE",

        "Gap_CV_RMSE",

        "Selection_Score"
    ]
]

gate_final = final_all.loc[

    final_all["Variant"].isin(gate_names)

].pivot(

    index="Variant",

    columns="Split",

    values="RMSE"

).reset_index()

gate_final = gate_final.rename(

    columns={

        "validation": "Validation_RMSE",

        "test": "Test_RMSE"
    }
)

gate_comparison = gate_cv.merge(

    gate_final,

    on="Variant",

    validate="one_to_one"
)

save_table(

    gate_comparison,

    "11_adaptive_gate_comparison.csv"
)

# ============================================================
# 15. REPORT-READY MASTER TABLE
# ============================================================

final_wide = final_all.pivot(

    index="Variant",

    columns="Split",

    values=["RMSE", "MAE", "R2", "MAPE"]
)

final_wide.columns = [

    f"{split.title()}_{metric}"

    for metric, split in final_wide.columns
]

master = cv_all[[

    "Variant",

    "Experiment_ID",

    "Natural_CV_RMSE",

    "Gap_CV_RMSE",

    "Selection_Score"

]].merge(

    final_wide.reset_index(),

    on="Variant",

    validate="one_to_one"
)

master = master.sort_values(

    "Experiment_ID"
)

save_table(

    master,

    "12_master_ablation_table.csv"
)

# ============================================================
# 16. FIGURE - NATURAL AND GAP CV
# ============================================================

group = cv_all.set_index(

    "Variant"

).loc[VARIANTS]

x = np.arange(len(VARIANTS))

width = 0.36

plt.figure(figsize=(13, 7))

b1 = plt.bar(

    x - width / 2,

    group["Natural_CV_RMSE"],

    width,

    label="Natural CV",

    color="#2563EB"
)

b2 = plt.bar(

    x + width / 2,

    group["Gap_CV_RMSE"],

    width,

    label="Artificial-gap CV",

    color="#D97706"
)

plt.bar_label(b1, fmt="%.2f", padding=3)

plt.bar_label(b2, fmt="%.2f", padding=3)

plt.xticks(

    x,

    [SHORT[m] for m in VARIANTS],

    rotation=25,

    ha="right"
)

plt.ylabel("RMSE")

plt.title(

    "Matched Ablation: Natural and Gap Meta-CV"
)

plt.ylim(

    0,

    group[[
        "Natural_CV_RMSE",
        "Gap_CV_RMSE"
    ]].max().max() * 1.20
)

plt.legend()

save_figure("01_meta_cv_ablation.png")

# ============================================================
# 17. FIGURE - VALIDATION AND TEST PERFORMANCE
# ============================================================

for metric in ["RMSE", "MAE", "R2", "MAPE"]:

    values = final_all.pivot(

        index="Variant",

        columns="Split",

        values=metric

    ).loc[VARIANTS]

    plt.figure(figsize=(13, 7))

    b1 = plt.bar(

        x - width / 2,

        values["validation"],

        width,

        color="#2563EB",

        label="Validation"
    )

    b2 = plt.bar(

        x + width / 2,

        values["test"],

        width,

        color="#DC2626",

        label="Test"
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

        [SHORT[m] for m in VARIANTS],

        rotation=25,

        ha="right"
    )

    plt.ylabel(metric)

    plt.title(

        f"Matched Ablation: {metric} Comparison"
    )

    if metric == "R2":

        plt.ylim(

            min(0, values.min().min() * 1.1),

            1.05
        )

    else:

        plt.ylim(

            0,

            values.max().max() * 1.20
        )

    plt.legend()

    save_figure(

        f"02_final_ablation_{metric}.png"
    )

# ============================================================
# 18. FIGURE - COMPONENT CONTRIBUTION
# ============================================================

for evaluation in evaluation_order:

    values = matrix[evaluation]

    plt.figure(figsize=(11, 6))

    bars = plt.barh(

        [SHORT[m] for m in values.index],

        values,

        color=np.where(

            values >= 0,

            "#059669",

            "#DC2626"
        )
    )

    plt.bar_label(

        bars,

        fmt="%+.2f%%",

        padding=4
    )

    plt.axvline(

        0,

        color="black",

        linewidth=1
    )

    plt.xlabel(

        "Change after ablation (%)"
    )

    plt.title(

        f"Component Contribution: "
        f"{evaluation.replace('_', ' ').title()}"
    )

    plt.margins(x=0.25)

    save_figure(

        f"03_contribution_{evaluation}.png"
    )

# ============================================================
# 19. FIGURE - COMPONENT HEATMAP
# ============================================================

values = matrix.to_numpy(dtype=float)

limit = max(

    np.abs(values).max(),

    0.01
)

plt.figure(figsize=(12, 7))

plt.imshow(

    values,

    cmap="RdYlGn",

    vmin=-limit,

    vmax=limit,

    aspect="auto"
)

plt.colorbar(

    label="Change after ablation (%)"
)

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        plt.text(

            j,

            i,

            f"{values[i, j]:+.2f}%",

            ha="center",

            va="center",

            fontweight="bold",

            fontsize=10
        )

plt.yticks(

    range(len(matrix.index)),

    [SHORT[m] for m in matrix.index]
)

plt.xticks(

    range(len(evaluation_order)),

    [

        "Natural CV",

        "Gap CV",

        "Combined Score",

        "Validation",

        "Test"
    ],

    rotation=20
)

plt.title(

    "Component Contribution Across Evaluation Conditions"
)

save_figure("04_component_contribution_heatmap.png")

# ============================================================
# 20. FIGURE - ADAPTIVE GATE COMPARISON
# ============================================================

gate_plot = gate_comparison.set_index(

    "Variant"

).loc[gate_names]

gate_metrics = [

    "Natural_CV_RMSE",

    "Gap_CV_RMSE",

    "Validation_RMSE",

    "Test_RMSE"
]

gx = np.arange(len(gate_metrics))

plt.figure(figsize=(11, 6))

for i, name in enumerate(gate_names):

    bars = plt.bar(

        gx + (i - 1) * 0.24,

        gate_plot.loc[name, gate_metrics],

        0.24,

        label=SHORT[name],

        color=[

            "#059669",

            "#2563EB",

            "#D97706"

        ][i]
    )

    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3,

        fontsize=8
    )

plt.xticks(

    gx,

    [

        "Natural CV",

        "Gap CV",

        "Validation",

        "Test"
    ]
)

plt.ylabel("RMSE")

plt.title(

    "Adaptive, Equal and Static Gate Comparison"
)

plt.ylim(

    0,

    gate_plot[gate_metrics].max().max() * 1.20
)

plt.legend()

save_figure("05_gate_comparison.png")

# ============================================================
# 21. FIGURE - ORIGINAL SELECTION OBJECTIVE
# ============================================================

group = cv_all.sort_values(

    "Selection_Score"
)

plt.figure(figsize=(11, 6))

bars = plt.barh(

    [SHORT[m] for m in group["Variant"]],

    group["Selection_Score"],

    color=[

        "#059669" if m == FULL

        else "#64748B"

        for m in group["Variant"]
    ]
)

plt.bar_label(

    bars,

    fmt="%.4f",

    padding=4
)

plt.gca().invert_yaxis()

plt.xlabel(

    "0.8 × Natural RMSE + 0.2 × Gap RMSE"
)

plt.title(

    "Original Multi-Objective Selection Score"
)

plt.margins(x=0.18)

save_figure("06_selection_objective.png")

# ============================================================
# 22. FIGURE - ACCURACY AND GAP ROBUSTNESS
# ============================================================

plt.figure(figsize=(11, 7))

for i, row in cv_all.iterrows():

    color = (

        "#059669"

        if row["Variant"] == FULL

        else "#64748B"
    )

    plt.scatter(

        row["Natural_CV_RMSE"],

        row["Gap_CV_RMSE"],

        color=color,

        s=120
    )

    plt.annotate(

        IDS[row["Variant"]],

        (

            row["Natural_CV_RMSE"],

            row["Gap_CV_RMSE"]
        ),

        xytext=(7, 7),

        textcoords="offset points"
    )

plt.xlabel("Natural CV RMSE")

plt.ylabel("Artificial-gap CV RMSE")

plt.title(

    "Ablation Accuracy–Robustness Trade-Off"
)

plt.margins(x=0.20, y=0.20)

save_figure("07_accuracy_robustness_tradeoff.png")

# ============================================================
# 23. FIGURE - COMPONENT CONSISTENCY
# ============================================================

group = component_summary.copy()

labels = [

    SHORT[m]

    for m in group["Variant"]
]

positive = group["Positive_Comparisons"]

negative = group["Negative_Comparisons"]

ties = group["Ties"]

plt.figure(figsize=(11, 6))

plt.barh(

    labels,

    positive,

    label="Full model better",

    color="#059669"
)

plt.barh(

    labels,

    negative,

    left=positive,

    label="Ablated model better",

    color="#DC2626"
)

plt.barh(

    labels,

    ties,

    left=positive + negative,

    label="Numerical tie",

    color="#94A3B8"
)

plt.xlim(0, 5)

plt.xticks(range(6))

plt.xlabel("Number of descriptive comparisons")

plt.title(

    "Consistency of Component Contributions"
)

plt.legend(

    loc="upper center",

    bbox_to_anchor=(0.5, -0.12),

    ncol=3
)

save_figure("08_component_consistency.png")

# ============================================================
# 24. INTEGRITY CHECKS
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

    "Six original matched variants",

    len(cv) == 6
)

check(

    "Seven configurations including RF",

    len(cv_all) == 7
)

check(

    "All configuration changes matched",

    configuration_audit[
        "Status"
    ].eq("PASS").all()
)

check(

    "Four matched RF meta-validation folds",

    len(rf_folds) == 4
)

check(

    "Fourteen final evaluations",

    len(final_all) == 14
)

check(

    "Identical validation sample counts",

    final_all.loc[

        final_all["Split"].eq("validation"),

        "Samples"

    ].eq(304).all()
)

check(

    "Identical test sample counts",

    final_all.loc[

        final_all["Split"].eq("test"),

        "Samples"

    ].eq(230).all()
)

check(

    "No duplicate variant evaluations",

    not final_all.duplicated([

        "Variant", "Split"

    ]).any()
)

check(

    "Thirty contribution comparisons",

    len(contributions) == 30
)

check(

    "Original selection score reproduced",

    np.allclose(

        cv_all["Selection_Score"],

        0.8 * cv_all["Natural_CV_RMSE"]

        + 0.2 * cv_all["Gap_CV_RMSE"],

        atol=1e-5
    )
)

check(

    "All contribution values finite",

    np.isfinite(

        matrix.to_numpy(dtype=float)

    ).all()
)

check(

    "Full model validation RMSE reproduced",

    np.isclose(

        master.loc[

            master["Variant"].eq(FULL),

            "Validation_RMSE"

        ].iloc[0],

        17.757624,

        atol=0.005,

        rtol=0
    )
)

check(

    "Full model test RMSE reproduced",

    np.isclose(

        master.loc[

            master["Variant"].eq(FULL),

            "Test_RMSE"

        ].iloc[0],

        19.294916,

        atol=0.005,

        rtol=0
    )
)

check(

    "RF validation RMSE reproduced",

    np.isclose(

        master.loc[

            master["Variant"].eq(RF),

            "Validation_RMSE"

        ].iloc[0],

        18.5755,

        atol=0.005,

        rtol=0
    )
)

check(

    "RF test RMSE reproduced",

    np.isclose(

        master.loc[

            master["Variant"].eq(RF),

            "Test_RMSE"

        ].iloc[0],

        19.3280,

        atol=0.005,

        rtol=0
    )
)

integrity = pd.DataFrame(checks)

save_table(

    integrity,

    "13_integrity_checks.csv"
)

print("\n--- INTEGRITY CHECKS ---")

print(

    integrity.to_string(index=False)
)

assert integrity["Status"].eq("PASS").all()

# ============================================================
# 25. FINAL RESULTS
# ============================================================

print("\n--- MATCHED META-CV ABLATION ---")

print(

    cv_all[[

        "Experiment_ID",

        "Variant",

        "Natural_CV_RMSE",

        "Gap_CV_RMSE",

        "Selection_Score"

    ]].round(4).to_string(index=False)
)

print("\n--- FINAL VALIDATION AND TEST ABLATION ---")

print(

    final_all[[

        "Experiment_ID",

        "Variant",

        "Split",

        "Samples",

        "MAE",

        "RMSE",

        "R2",

        "MAPE",

        "RMSE_Rank"

    ]].round(4).to_string(index=False)
)

print("\n--- MASTER ABLATION COMPARISON ---")

print(

    master[[

        "Experiment_ID",

        "Variant",

        "Natural_CV_RMSE",

        "Gap_CV_RMSE",

        "Validation_RMSE",

        "Test_RMSE",

        "Validation_R2",

        "Test_R2"

    ]].round(4).to_string(index=False)
)

print("\n--- COMPONENT CONTRIBUTION MATRIX (%) ---")

print(

    matrix.round(4).to_string()
)

print("\n--- COMPONENT CONSISTENCY ---")

print(

    component_summary.round(4)
    .to_string(index=False)
)

print("\n--- ADAPTIVE GATE COMPARISON ---")

print(

    gate_comparison.round(4)
    .to_string(index=False)
)

# ============================================================
# 26. FINAL OVERVIEW
# ============================================================

runtime = time.perf_counter() - START

overview = pd.DataFrame([{

    "Forecast_Horizon_Days": 1,

    "Original_Matched_Variants": 6,

    "Total_Configurations": 7,

    "Meta_Validation_Folds": 4,

    "Validation_Samples": 304,

    "Test_Samples": 230,

    "Best_Natural_CV_Variant":

        master.loc[

            master["Natural_CV_RMSE"].idxmin(),

            "Variant"
        ],

    "Best_Gap_CV_Variant":

        master.loc[

            master["Gap_CV_RMSE"].idxmin(),

            "Variant"
        ],

    "Best_Selection_Score_Variant":

        master.loc[

            master["Selection_Score"].idxmin(),

            "Variant"
        ],

    "Best_Validation_Variant":

        master.loc[

            master["Validation_RMSE"].idxmin(),

            "Variant"
        ],

    "Best_Test_Variant":

        master.loc[

            master["Test_RMSE"].idxmin(),

            "Variant"
        ],

    "Full_Model_Natural_CV_RMSE":

        cv_reference["Natural_CV_RMSE"],

    "Full_Model_Gap_CV_RMSE":

        cv_reference["Gap_CV_RMSE"],

    "RF_Matched_Natural_CV_RMSE":

        rf_natural,

    "RF_Matched_Gap_CV_RMSE":

        rf_gap,

    "Contribution_Comparisons":

        len(contributions),

    "Integrity_Checks_Passed":

        int(

            integrity["Status"].eq("PASS").sum()
        ),

    "Tables_Generated": 14,

    "Figures_Generated": 15,

    "Models_Retrained": False,

    "Architecture_Changed": False,

    "Runtime_Seconds": runtime
}])

save_table(

    overview,

    "14_final_ablation_overview.csv"
)

print("\n" + "=" * 85)

print("STAGE 11B COMPLETED SUCCESSFULLY")

print("=" * 85)

print(

    overview.T.to_string(header=False)
)

print("\nTables:", TABLES)

print("Figures:", FIGURES)

print("\nSCIENTIFIC NOTES:")

print(

    "1. Original matched ablation results "
    "were reused from Stage 9B."
)

print(

    "2. RF-only CV was recomputed on the "
    "same four meta-validation folds."
)

print(

    "3. Positive contribution means removing "
    "the component increased error."
)

print(

    "4. Negative contribution means removing "
    "the component decreased error."
)

print(

    "5. Numerical differences do not establish "
    "statistical significance."
)

print(

    "6. The selection score is a weighted "
    "combination of natural and gap CV."
)

print(

    "7. Equal and static gates retain the "
    "original RF anchor and residual correction."
)

print(

    "8. Removing reliability affects meta-model "
    "inputs, not the complete preprocessing pipeline."
)

print(

    "9. No variant will replace the finalized "
    "model based on test results."
)

print(

    "10. Previously inspected evaluation periods "
    "provide retrospective evidence."
)

print(

    "11. Original models, datasets and predictions "
    "remain unchanged."
)
