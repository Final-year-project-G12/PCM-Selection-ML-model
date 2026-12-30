"""Shared loaders for the v3 analyses (PREREGISTRATION_v3.md). Reads state folders, writes outputs_v3 only."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_common_validation import FILES, ROOT, medoid  # noqa: F401
import run_v2 as v2

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_v3"
OUT.mkdir(exist_ok=True)
STATES = ["rajasthan", "tamilnadu", "uttarakhand", "assam"]
SHORT = {"rajasthan": "RJ", "tamilnadu": "TN", "uttarakhand": "UK", "assam": "AS"}
check_hashes = v2.check_hashes


def data_dir(state):
    return ROOT / f"era5-{state}" / "data" / "processed"


def assignments(state):
    return pd.read_csv(data_dir(state) / FILES[state]["assign"])


def signature(state):
    s = pd.read_csv(data_dir(state) / FILES[state]["sig"])
    return s.rename(columns={s.columns[0]: "point_id"})


def population_points(state):
    return pd.read_csv(data_dir(state) / "population_grid_points.csv")


def daily(state):
    """Daily weather with common column names: ghi [kWh/m2/day], ta [C], rh [%], kt [-]."""
    d = pd.read_csv(data_dir(state) / f"daily_aggregates_{state}.csv")
    if "GHI_Wh_m2" in d.columns:
        d["GHI_daily_kWh"] = d["GHI_Wh_m2"] / 1000.0
    d = d.rename(columns={"GHI_daily_kWh": "ghi", "T2M_mean": "ta", "Ta_mean_true": "ta",
                          "RH2M_mean": "rh", "RH_mean_true": "rh", "kt_daily": "kt"})
    d["date"] = pd.to_datetime(d["date"])
    return d[["point_id", "date", "ghi", "ta", "rh", "kt"]]


def regime_id(state, cid):
    return f"{SHORT[state]}{int(cid)}"
