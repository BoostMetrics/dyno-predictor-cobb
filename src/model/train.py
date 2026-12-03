# @File    : train.py
# @Author  : BoostMetrics
# @Date    : 2026-12-02

"""Train the dyno power ratio model on run_summary."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
import joblib

MARTS_DIR = Path("data") / "marts"
MODEL_PATH = Path("models") / "ratio_model.joblib"


def load_data() -> pd.DataFrame:
    """Load run_summary and keep runs with a factory_hp reference"""

    summary = pd.read_parquet(MARTS_DIR / "run_summary.parquet")
    summary = summary[summary["factory_hp"].notnull()]

    return summary


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build model features: E85 octane, missing flags and one-hot car names."""

    feature = df[
        [
            "factory_hp",
            "boost_target",
            "fuel_octane",
            "is_e85",
            "turbo_up",
            "has_exhaust_up",
            "has_intake_up",
            "tuning_stage",
            "vehicle_year",
        ]
    ].copy()

    feature.loc[feature["is_e85"], "fuel_octane"] = 105
    for col in ["factory_hp", "boost_target", "tuning_stage", "fuel_octane"]:
        feature[f"{col}_missing"] = feature[col].isna()
        feature[col] = feature[col].fillna(0)

    make_dummies = pd.get_dummies(df["vehicle_make"], prefix="make")
    model_dummies = pd.get_dummies(df["vehicle_model"], prefix="model")
    feature = pd.concat([feature, make_dummies, model_dummies], axis=1)

    return feature


def evaluate(
    model: LGBMRegressor,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    factory_hp: pd.Series,
) -> tuple[float, float]:
    """Return the mean MAPE and MAE in HP over 5 GroupKFold splits by vehicle."""
    gkf = GroupKFold(n_splits=5)
    scores: list[float] = []
    maes: list[float] = []
    for train_idx, test_idx in gkf.split(features, groups=groups):
        model.fit(features.iloc[train_idx], target.iloc[train_idx])
        pred = model.predict(features.iloc[test_idx])
        y_test = target.iloc[test_idx]
        scores.append(((y_test - pred).abs() / y_test).mean())
        factory_test = factory_hp.iloc[test_idx]
        hp_error = (y_test - pred).abs() * factory_test
        maes.append(hp_error.mean())
    return sum(scores) / len(scores), sum(maes) / len(maes)


def main() -> None:
    """Evaluate the ratio model (MAPE, MAE), train it on all runs and save it."""
    df = load_data()
    features = build_features(df)
    y_ratio = df["hp_peak"] / df["factory_hp"]
    groups = df["vehicle_key"]
    factory_hp = df["factory_hp"]
    lgbm = LGBMRegressor(min_child_samples=10, verbose=-1)
    mape, mae = evaluate(lgbm, features, y_ratio, groups, factory_hp)
    print(f"MAPE: {mape}, MAE: {mae}")
    lgbm.fit(features, y_ratio)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": lgbm, "columns": list(features.columns)}, MODEL_PATH)


if __name__ == "__main__":

    main()
