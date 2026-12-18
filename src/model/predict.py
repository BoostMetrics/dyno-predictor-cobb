# @File    : predict.py
# @Author  : BoostMetrics
# @Date    : 2026-12-15

"""Predict dyno power and torque for one car from the saved ratio models."""

from typing import Any
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
from src.model.train import POWER_BINS, build_features

HF_REPO_ID = "BoostMetrics/dyno-predictor-cobb"


def load_model(filename: str) -> dict[str, Any]:
    """Download a saved model from the Hugging Face Hub and load it."""
    path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    model: dict[str, Any] = joblib.load(path)
    return model


def predict(
    car: pd.DataFrame, saved: dict[str, Any], factory_value: float
) -> tuple[float, float, float]:
    """Return the prediction and its 80% range for one car."""
    features = (
        build_features(car)
        .reindex(columns=saved["columns"], fill_value=0)
        .astype(float)
    )
    pred = float(saved["model"].predict(features)[0]) * factory_value
    low, high = saved["intervals"].loc[
        min(car["factory_hp"].iloc[0], POWER_BINS[-1]), ["low", "high"]
    ]
    return pred, pred * float(low), pred * float(high)
