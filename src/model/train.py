# @File    : train.py
# @Author  : BoostMetrics
# @Date    : 2026-12-02

"""Train the dyno power and torque ratio models on run_summary."""

from pathlib import Path
import os
import pandas as pd
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
import joblib
from dotenv import load_dotenv
from huggingface_hub import HfApi

MARTS_DIR = Path("data") / "marts"
HP_MODEL_PATH = Path("models") / "hp_ratio_model.joblib"
TQ_MODEL_PATH = Path("models") / "tq_ratio_model.joblib"
HF_REPO_ID = "BoostMetrics/dyno-predictor-cobb"
POWER_BINS = [0, 250, 450, 650]


def load_data() -> pd.DataFrame:
    """Load run_summary, keep runs with a factory reference, drop test runs."""

    summary = pd.read_parquet(MARTS_DIR / "run_summary.parquet")
    summary = summary[summary["factory_hp"].notnull()]
    summary = summary[~summary["is_test_run"]]
    return summary


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build model features: E85 octane, missing flags, one-hot fuel and car names."""

    feature = df[
        [
            "factory_hp",
            "boost_target",
            "fuel_octane",
            "turbo_up",
            "has_exhaust_up",
            "has_intake_up",
            "tuning_stage",
            "vehicle_year",
        ]
    ].copy()

    feature.loc[(df["fuel_type"] == "e85").fillna(False), "fuel_octane"] = 105
    for col in ["boost_target", "tuning_stage", "fuel_octane"]:
        feature[f"{col}_missing"] = feature[col].isna()
        feature[col] = feature[col].fillna(0)

    make_dummies = pd.get_dummies(df["vehicle_make"], prefix="make")
    model_dummies = pd.get_dummies(df["vehicle_model"], prefix="model")
    fuel_dummies = pd.get_dummies(df["fuel_type"], prefix="fuel")

    feature = pd.concat([feature, make_dummies, model_dummies, fuel_dummies], axis=1)

    return feature


def evaluate(
    model: LGBMRegressor,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    factory: pd.Series,
) -> tuple[float, float, pd.Series]:
    """Return mean MAPE, mean MAE (target's unit) and out-of-fold predictions."""
    gkf = GroupKFold(n_splits=5)
    scores: list[float] = []
    maes: list[float] = []
    oof_pred = pd.Series(index=target.index, dtype=float)
    for train_idx, test_idx in gkf.split(features, groups=groups):
        model.fit(features.iloc[train_idx], target.iloc[train_idx])
        pred = model.predict(features.iloc[test_idx])
        oof_pred.iloc[test_idx] = pred
        y_test = target.iloc[test_idx]
        scores.append(((y_test - pred).abs() / y_test).mean())
        factory_test = factory.iloc[test_idx]
        error = (y_test - pred).abs() * factory_test
        maes.append(error.mean())
    return sum(scores) / len(scores), sum(maes) / len(maes), oof_pred


def train_and_save(
    features: pd.DataFrame,
    groups: pd.Series,
    target: pd.Series,
    factory: pd.Series,
    path: Path,
) -> None:
    """Evaluate a ratio model (MAPE, MAE), train it on all runs and save it."""
    lgbm = LGBMRegressor(min_child_samples=10, verbose=-1, random_state=42)
    mape, mae, oof_pred = evaluate(lgbm, features, target, groups, factory)
    intervals = compute_intervals(target, oof_pred, features["factory_hp"])
    print(intervals)
    print(f"{path.stem} -> MAPE: {mape}, MAE: {mae}")
    lgbm.fit(features, target)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": lgbm, "columns": list(features.columns), "intervals": intervals}, path
    )


def compute_intervals(
    target: pd.Series, oof_pred: pd.Series, factory_hp: pd.Series
) -> pd.DataFrame:
    """Return the 10% and 90% true/predicted ratio per factory power band."""
    tranche = pd.cut(factory_hp, bins=POWER_BINS)
    ratio = (target / oof_pred).groupby(tranche, observed=True)
    return pd.DataFrame({"low": ratio.quantile(0.1), "high": ratio.quantile(0.9)})


def upload_model(path: Path) -> None:
    """Upload one saved model file to the Hugging Face Hub."""
    HfApi().upload_file(
        path_or_fileobj=path,
        path_in_repo=path.name,
        repo_id=HF_REPO_ID,
        token=os.environ["HF_TOKEN"],
    )


def main() -> None:
    """Train, save and upload the power and torque ratio models."""
    load_dotenv()
    df = load_data()
    print(f"{len(df)} runs used for training")
    features = build_features(df)
    groups = df["vehicle_key"]

    # Power: measured hp / factory hp
    y_ratio = df["hp_peak"] / df["factory_hp"]
    train_and_save(features, groups, y_ratio, df["factory_hp"], HP_MODEL_PATH)

    # Torque: measured lb-ft converted to Nm / factory Nm
    y_tq_ratio = df["tq_peak"] * 1.356 / df["factory_tq_nm"]
    train_and_save(
        features,
        groups,
        y_tq_ratio,
        df["factory_tq_nm"],
        TQ_MODEL_PATH,
    )
    upload_model(HP_MODEL_PATH)
    upload_model(TQ_MODEL_PATH)


if __name__ == "__main__":

    main()
