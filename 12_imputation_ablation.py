# Stage 12: matched PM2.5 imputation sensitivity experiment
import argparse
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
SEED=42
GAP_LENGTHS=[1,3,7,14,30,63]
GAP_REPETITIONS=8
parser=argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(r'C:\Users\TEXON WARE\OneDrive\Desktop')/'Karachi_CEP_Results')
ROOT=parser.parse_args().root
DATA=ROOT/'processed_data'
OUT=ROOT/'Stage_12_Imputation_Ablation'
OUT.mkdir(exist_ok=True, parents=True)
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



METHOD='Original_GASI'
FIT_END=None

def alternative_imputation(series):
    # Update seasonal history only up to the current fold's training cutoff.
    # Before cutoff, use past observations only, including for training rows.
    history=[]
    months={m:[] for m in range(1,13)}
    last=np.nan
    age=0
    out=[]
    for date, value in series.items():
        if np.isfinite(value):
            last=float(value)
            age=0
            if date <= FIT_END:
                history.append(last)
                months[date.month].append(last)
            out.append(last)
            continue
        age+=1
        if not history:
            out.append(np.nan)
            continue
        seasonal=np.median(months[date.month]) if len(months[date.month])>=5 else np.median(history)
        if METHOD=='Forward_Fill':
            out.append(last)
        elif METHOD=='Frozen_Seasonal_Median':
            out.append(seasonal)
        else:
            w=np.exp(-(age-1)/7.0)
            out.append(w*last+(1-w)*seasonal)
    return pd.Series(out,index=series.index)
def adaptive_imputation(series):
    if METHOD != "Original_GASI":
        return alternative_imputation(series)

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



artifact=joblib.load(ROOT/'models'/'GARA_Net_V2_H1_Model.joblib')
selected=artifact['Configuration']
expert_templates={name:(a['Model'],a['Features']) for name,a in artifact['Experts'].items()}
expert_names=artifact['Meta_Model']['Experts']
original=data.copy()

def rebuild_rows(rows):
    end=rows['date'].max()
    rebuilt=rebuild_pm_features(processed.loc[:end,'pm25_observed'],master.loc[:end,features])
    result=rows.copy()
    result.loc[:,features]=rebuilt.loc[rows['date'],features].to_numpy()
    assert np.isfinite(result[features].to_numpy(dtype=float)).all()
    return result

def fit_gate(clean,aug):
    return fit_meta(clean,aug,expert_names,float(selected['Augmentation_Weight']),bool(selected['Reliability']),selected['Error_Learner'],selected['Residual_Learner'])

def forecast(model,frame):
    return combine(meta_components(model,frame),selected['Gate'],float(selected['Temperature']),float(selected['Alpha']),float(selected['Beta']))[0]

scores=[]
predictions=[]
audit=[]
for METHOD in ['Original_GASI','Frozen_GASI','Forward_Fill','Frozen_Seasonal_Median']:
    print('\nMETHOD:',METHOD,flush=True)
    start=time.perf_counter()
    clean_parts=[]
    aug_parts=[]
    for fold,tr,va in folds:
        FIT_END=tr['date'].max()
        assert FIT_END < va['date'].min()
        tr_new=rebuild_rows(tr)
        va_new=rebuild_rows(va)
        fitted=fit_experts(tr_new)
        clean_parts.append(predict_experts(va_new,fitted))
        aug=generate_augmented_origins(va_new,GAP_REPETITIONS,SEED+fold)
        if len(aug):
            aug_parts.append(predict_experts(aug,fitted))
        audit.append(dict(Method=METHOD,Fold=fold,Fit_End=FIT_END,Evaluation_Start=va['date'].min(),Train_Samples=len(tr),Evaluation_Samples=len(va)))
        print('Fold',fold,'complete',flush=True)
    clean=pd.concat(clean_parts,ignore_index=True)
    augmented=pd.concat(aug_parts,ignore_index=True)
    FIT_END=train['date'].max()
    assert FIT_END < validation['date'].min()
    fitted=fit_experts(rebuild_rows(train))
    gate=fit_gate(clean,augmented)
    for split,rows in [('validation',validation),('test',test)]:
        frame=predict_experts(rebuild_rows(rows),fitted)
        p=forecast(gate,frame)
        assert np.isfinite(p).all()
        scores.append(dict(Method=METHOD,Split=split,**metrics(frame['target'],p)))
        predictions.append(pd.DataFrame(dict(Method=METHOD,Split=split,date=frame['date'],target_date=frame['target_date'],Actual=frame['target'],Predicted=p)))
        audit.append(dict(Method=METHOD,Fold='Final',Fit_End=FIT_END,Evaluation_Start=rows['date'].min(),Train_Samples=len(train),Evaluation_Samples=len(rows)))
    print('Elapsed seconds:',round(time.perf_counter()-start,2),flush=True)
    pd.DataFrame(scores).to_csv(OUT/'01_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/'02_matched_predictions.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'03_cutoff_audit.csv',index=False)

summary=pd.DataFrame(scores)
base=summary.loc[summary.Method.eq('Original_GASI')].set_index('Split')['RMSE']
summary['RMSE_Reduction_vs_Original_Percent']=100*(1-summary.RMSE/summary.Split.map(base))
summary.to_csv(OUT/'01_metrics.csv',index=False)
# Compare the reproduced original against the archived Stage 09B predictions.
old=pd.read_csv(ROOT/'predictions'/'GARA_Net_V2_H1_All_Predictions.csv',parse_dates=['date','target_date'])
new=pd.concat(predictions,ignore_index=True).query("Method == 'Original_GASI'")
check=new.merge(old[['date','target_date','Predicted']],on=['date','target_date'],suffixes=('_new','_old'),validate='one_to_one')
assert len(check)==len(new)
check['Absolute_Difference']=(check.Predicted_new-check.Predicted_old).abs()
check.to_csv(OUT/'04_original_reproduction.csv',index=False)
print('Original maximum prediction difference:',check.Absolute_Difference.max())
for metric in ['RMSE','MAE','R2','MAPE']:
    ax=summary.pivot(index='Method',columns='Split',values=metric).plot.bar(figsize=(10,5),rot=20)
    ax.set_ylabel(metric)
    ax.set_title('Matched PM2.5 imputation ablation')
    plt.tight_layout()
    plt.savefig(OUT/f'05_{metric}.png',dpi=300)
    plt.close()
print(summary.round(4).to_string(index=False))
print('STAGE 12 COMPLETE:',OUT)
