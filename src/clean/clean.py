# @File    : clean.py
# @Author  : BoostMetrics
# @Date    : 2026-11-02
"""Clean the raw COBB Tuning Dyno tables and save them into data/clean."""

import hashlib
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

RAW_DIR = Path("data") / "raw"
CLEAN_DIR = Path("data") / "clean"

# Run 5933: 4936 points vs 140-330 for a normal run (atypical recording).
EXCLUDED_RUNS = [5933]
CAR_RENAME = {
    "R35": "GT-R",
    "Impreza WRX": "WRX",
    "Impreza WRX STI": "WRX STI",
    "Impreza WRX STI Hatch": "WRX STI",
    "Impreza WRX STI Sedan": "WRX STI",
    "Forester XT": "Forester",
    "EVO X SE": "EVO X",
    "EVO X GSR": "EVO X",
    "EVO X MR": "EVO X",
}

TURBO_REGEX = (
    r"gtx?\d{2}|evo ?3|\d{2}g\b"
    r"|turbo kit|turbo upgrade|upgraded turbo|big turbo"
    r"|ams (?:upgraded )?turbo|fp (?:green|red|black|blue|hta)"
    r"|avo \d{3}|blouch|turbonetics|greddy twin|vs400|sz55"
    r"|ef2\.5|corksport turbo|efr|precision|borg"
)


def anonymize(name: str, salt: str) -> str:
    """Return the salted SHA-256 hash of an owner name."""
    return hashlib.sha256((salt + name).encode()).hexdigest()


def last_load(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the rows of the latest load: each load is a full snapshot."""
    latest = df["tec_load_ts"].max()
    kept: pd.DataFrame = df[df["tec_load_ts"] == latest]
    return kept


def clean_car_info(raw: pd.DataFrame, salt: str) -> pd.DataFrame:
    """Parse Car and Specs, anonymize Name and drop the raw text columns."""
    df = raw.copy()
    specs = df["Specs"]

    # Vehicle
    df["vehicle_year"] = df["Car"].str.extract(r"^(\d{4})")[0].astype("Int64")
    df["vehicle_make"] = df["Car"].str.extract(r"^\d{4} (\S+)")[0]
    df["vehicle_model"] = df["Car"].str.extract(r"^\d{4} \S+ (.+)$")[0]
    df["vehicle_model"] = df["vehicle_model"].replace(CAR_RENAME)
    # 19 GT-R runs typed as "Tesla": a GT-R is always a Nissan
    df.loc[df["vehicle_model"] == "GT-R", "vehicle_make"] = "Nissan"
    df["vehicle_key"] = df["vehicle_year"].astype(str) + "|" + df["vehicle_model"]
    df["date_test"] = pd.to_datetime(
        df["Date"], format="%m-%d-%Y %I:%M %p", errors="coerce"
    )

    # Modifications
    df["boost_target"] = (
        specs.str.extract(r"(\d+(?:\.\d+)?)\s*psi", flags=re.IGNORECASE)[0]
    ).astype(float)

    # Typos like "185psi" for 18.5: no real build runs above 60 psi
    df.loc[df["boost_target"] > 60, "boost_target"] = pd.NA
    df["fuel_octane"] = (
        specs.str.extract(r"(\d{2,3})\s*oct", flags=re.IGNORECASE)[0]
    ).astype(float)

    # Octane often written alone, like "Stage1 93 v100"
    bare_octane = specs.str.extract(r"\b(9[1-4])\b")[0].astype(float)
    df["fuel_octane"] = df["fuel_octane"].fillna(bare_octane)

    # One fuel per run: pump by default, overwritten by E85 then race fuel
    df["fuel_type"] = pd.NA

    df.loc[df["fuel_octane"].notna(), "fuel_type"] = "pump"
    # US pump fuel tops out around 94: 98+ is race fuel written without its name
    df.loc[df["fuel_octane"] >= 98, "fuel_type"] = "race"

    df.loc[specs.str.contains(r"e-?85|flex", case=False), "fuel_type"] = "e85"
    is_race = specs.str.contains(r"c16|ms109|race fuel|race gas", case=False)
    df.loc[is_race & ~specs.str.contains("50/50"), "fuel_type"] = "race"
    df["turbo_up"] = specs.str.contains(TURBO_REGEX, case=False)

    # VF4x is stock on WRX STI only
    df.loc[
        ((specs.str.contains("vf4", case=False)) & (df["vehicle_model"] != "WRX STI")),
        "turbo_up",
    ] = True

    df["has_exhaust_up"] = specs.str.contains(
        r"catback|downpipe|turboback|header|catless|pipe", case=False
    )
    df["has_intake_up"] = specs.str.contains(r"intake|airbox|cai|sri", case=False)
    # Dev/test pulls and economy maps: not a max-power run for a client
    df["is_test_run"] = specs.str.contains(
        r"testing|\bdev\b|run pair|map slot|wgdc|economy", case=False
    )

    # Tuning stage: "stage N" in the text, else 0 if stock with no parts and no psi
    df["tuning_stage"] = (
        specs.str.extract(r"stage\s*(\d)", flags=re.IGNORECASE)[0]
    ).astype("Int64")
    is_stock = specs.str.strip().str.lower().str.contains(r"stock")
    no_parts = ~(df["turbo_up"] | df["has_exhaust_up"] | df["has_intake_up"])
    stock_mask = (
        df["tuning_stage"].isna() & is_stock & no_parts & df["boost_target"].isna()
    )
    df.loc[stock_mask, "tuning_stage"] = 0
    df.loc[df["tuning_stage"] > 5, "tuning_stage"] = pd.NA
    # Stage 2 + include downpipe, even when the sheet does not mention it
    df.loc[(df["tuning_stage"] >= 2).fillna(False), "has_exhaust_up"] = True

    # Owner
    df["owner_key"] = df["Name"].apply(lambda name: anonymize(name, salt))

    return df.drop(columns=["Date", "Car", "Name"]).rename(columns={"Run": "run"})


def clean_dyno_runs(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop invalid points and excluded runs, keep first measure per run/rpm."""
    df = raw.drop(columns="Unnamed: 0")
    df = df[(df["RPM"] > 0) & (df["HP"] > 0) & (df["Torque"] > 0)]
    df = df.rename(
        columns={
            "Run": "run",
            "RPM": "rpm",
            "HP": "hp",
            "Torque": "tq",
            "AFR": "afr",
            "Boost": "boost",
        }
    )
    df = df[~df["run"].isin(EXCLUDED_RUNS)]

    # Same (run, rpm) measured several times: keep the first measure
    return df.drop_duplicates(subset=["run", "rpm"], keep="first")


def main() -> None:
    """Read data/raw, clean tables, keep common runs and write data/clean."""
    load_dotenv()
    salt = os.environ["SEL"]

    car_info = clean_car_info(
        last_load(pd.read_parquet(RAW_DIR / "car_info.parquet")), salt
    )
    dyno_runs = clean_dyno_runs(
        last_load(pd.read_parquet(RAW_DIR / "dyno_runs.parquet"))
    )

    # Keep only runs present in both tables
    common = set(car_info["run"]) & set(dyno_runs["run"])
    car_info = car_info[car_info["run"].isin(common)]
    dyno_runs = dyno_runs[dyno_runs["run"].isin(common)]

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    car_info.to_parquet(CLEAN_DIR / "car_info.parquet", index=False)
    dyno_runs.to_parquet(CLEAN_DIR / "dyno_runs.parquet", index=False)
    print(f"car_info: {len(car_info)} rows | dyno_runs: {len(dyno_runs)} rows")
    print(f"{dyno_runs['run'].nunique()} runs kept")


if __name__ == "__main__":
    main()
