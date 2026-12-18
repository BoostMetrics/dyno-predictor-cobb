# @File    : app.py
# @Author  : BoostMetrics
# @Date    : 2026-12-15

"""Streamlit app: predict dyno power and torque for a client's car."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.model.predict import load_model, predict


@st.cache_resource
def get_models() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the power and torque models from Hugging Face."""
    return load_model("hp_ratio_model.joblib"), load_model("tq_ratio_model.joblib")


@st.cache_data
def get_reference() -> pd.DataFrame:
    """Load the factory reference table (one row per model and period)."""
    return pd.read_csv(Path("reference") / "factory_hp.csv")


def select_car(reference: pd.DataFrame) -> dict[str, Any]:
    """Ask for the model and year, return the car with its factory values."""
    vehicle_model = st.selectbox("Model", reference["vehicle_model"].unique())
    row = reference[reference["vehicle_model"] == vehicle_model]

    vehicle_year = st.number_input(
        "Year",
        min_value=int(row["year_from"].min()),
        max_value=int(row["year_to"].max()),
        step=1,
    )
    period = row[(row["year_from"] <= vehicle_year) & (row["year_to"] >= vehicle_year)]

    return {
        "vehicle_year": vehicle_year,
        "vehicle_make": period["vehicle_make"].iloc[0],
        "vehicle_model": vehicle_model,
        "factory_hp": period["factory_hp"].iloc[0],
        "factory_tq_nm": period["factory_tq_nm"].iloc[0],
    }


def select_mods() -> dict[str, Any]:
    """Ask for the mods. An empty field or "I don't know" becomes None."""

    fuel_choice = st.selectbox("Fuel type", ["pump", "e85", "race", "I don't know"])
    fuel_type = None if fuel_choice == "I don't know" else fuel_choice

    if fuel_type == "pump":
        fuel_octane = st.number_input(
            "Fuel octane (US AKI)", value=None, min_value=87.0, max_value=94.0
        )
    elif fuel_type == "race":
        fuel_octane = st.number_input(
            "Fuel octane (US AKI)", value=None, min_value=98.0, max_value=120.0
        )
    else:
        fuel_octane = None

    turbo_up = st.checkbox("Upgraded turbo")
    has_exhaust_up = st.checkbox("Upgraded exhaust")
    has_intake_up = st.checkbox("Upgraded intake")

    stage_choice = st.selectbox("Stage", [0, 1, 2, 3, 4, 5, "I don't know"])

    if stage_choice == 0:
        boost_target = None
    else:
        boost_target = st.number_input(
            "Boost target (psi)", value=None, min_value=0.0, max_value=60.0
        )

    tuning_stage = stage_choice if isinstance(stage_choice, int) else None

    if tuning_stage == 0 and (turbo_up or has_intake_up or has_exhaust_up):
        tuning_stage = None

    if stage_choice == 0 and turbo_up:
        st.warning("An upgraded turbo needs a tune, this estimate assumes a tuned car")

    if tuning_stage is not None and tuning_stage >= 2:
        has_exhaust_up = True

    return {
        "boost_target": boost_target,
        "fuel_type": fuel_type,
        "fuel_octane": fuel_octane,
        "turbo_up": turbo_up,
        "has_exhaust_up": has_exhaust_up,
        "has_intake_up": has_intake_up,
        "tuning_stage": tuning_stage,
    }


def main() -> None:
    """Show the form and the prediction."""
    st.title("Dyno predictor")

    car = pd.DataFrame([{**select_car(get_reference()), **select_mods()}])
    hp_model, tq_model = get_models()
    hp_pred, hp_low, hp_high = predict(car, hp_model, car["factory_hp"].iloc[0])
    tq_pred, tq_low, tq_high = predict(car, tq_model, car["factory_tq_nm"].iloc[0])

    st.write(
        f"Power: about {hp_pred:.0f} hp ({hp_low:.0f} to {hp_high:.0f} in 8/10 cases)"
    )
    st.write(
        f"Torque: about {tq_pred:.0f} Nm ({tq_low:.0f} to {tq_high:.0f} in 8/10 cases)"
    )


if __name__ == "__main__":
    main()
