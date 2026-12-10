"""Model inputs, including smoothed lane / city price levels learned from training data only."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from .config import LEVEL_SMOOTHING

LEVEL_KEYS = ["lane", "pickup", "delivery"]
LEVEL_COLS = [f"{k}_level" for k in LEVEL_KEYS]


def base_features(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "distance": d["distance"], "log_distance": np.log(d["distance"]),
        "equipment": d["equipment"].astype("category"),
        "weight": d["weight"].where(d["weight_missing"] == 0),
        "market_index": d["market_index"], "mi_day": d["mi_day"], "quote_signal": d["quote_signal"],
        "plat": d["pickup_lat"], "plon": d["pickup_lon"], "dlat": d["delivery_lat"], "dlon": d["delivery_lon"],
        "doy": d["date"].dt.dayofyear, "dow": d["date"].dt.dayofweek,
        "weight_missing": d["weight_missing"], "weight_was_negative": d["weight_was_negative"],
        "mi_missing": d["mi_missing"]}, index=d.index)


def level_maps(t: pd.DataFrame) -> dict:
    """Average log price vs comparable loads, per lane / city, shrunk towards 0 when data is thin."""
    ref = t.groupby(["dband", "equipment"], observed=True)["rate_per_mile"].transform("median")
    rel = np.log(t["rate_per_mile"] / ref)
    maps = {}
    for key in LEVEL_KEYS:
        g = rel.groupby(t[key]).agg(["mean", "size"])
        maps[key] = g["mean"] * g["size"] / (g["size"] + LEVEL_SMOOTHING)
    return maps


def apply_levels(X: pd.DataFrame, d: pd.DataFrame, maps: dict, lane_counts: pd.Series) -> pd.DataFrame:
    X = X.copy()
    for key in LEVEL_KEYS:
        X[f"{key}_level"] = d[key].map(maps[key]).fillna(0).values      # unseen lane / city -> average
    X["lane_n"] = d["lane"].map(lane_counts).fillna(0).values
    return X


def train_matrix(t: pd.DataFrame) -> pd.DataFrame:
    """Training features with out-of-fold levels, so no row sees its own price."""
    X = base_features(t)
    for col in LEVEL_COLS:
        X[col] = np.nan
    for a, b in KFold(5, shuffle=True, random_state=0).split(t):
        maps = level_maps(t.iloc[a])
        for key in LEVEL_KEYS:
            X.iloc[b, X.columns.get_loc(f"{key}_level")] = t.iloc[b][key].map(maps[key]).fillna(0).values
    X["lane_n"] = t["lane"].map(t["lane"].value_counts()).values
    return X


def test_matrix(t: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    return apply_levels(base_features(d), d, level_maps(t), t["lane"].value_counts())
