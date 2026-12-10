"""Data-quality decisions (report section 3). Every rule was chosen by a test, see notebooks/02."""
import numpy as np
import pandas as pd
from .config import MIN_LANE_LOADS, OUTLIER_LOW, OUTLIER_HIGH


def flag_implausible_prices(train: pd.DataFrame) -> pd.Series:
    """1 if the price is < 0.5x or > 2x the normal price of comparable loads.

    Comparable = same lane + equipment (if >= 8 loads), else same distance band + equipment + month.
    In the data nothing lies between 1.25x and 2x, so the cut-off is not sensitive.
    """
    log_rpm = np.log(train["rate_per_mile"])
    lane_grp = log_rpm.groupby([train["lane"], train["equipment"]])
    band_med = log_rpm.groupby([train["dband"], train["equipment"], train["month"]], observed=True).transform("median")
    group_med = np.where(lane_grp.transform("size") >= MIN_LANE_LOADS, lane_grp.transform("median"), band_med)
    ratio = np.exp(log_rpm - group_med)
    return ((ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)).astype(int)


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Fix inputs the same way for training and prediction data. Targets are never changed here."""
    d = d.copy()
    d["weight_was_negative"] = (d["weight"] < 0).astype(int)   # sign error: same distribution after abs()
    d["weight"] = d["weight"].abs()
    d["weight_missing"] = d["weight"].isna().astype(int)        # left empty: LightGBM handles it natively
    d["mi_missing"] = d["market_index"].isna().astype(int)      # market_index is a national daily level
    d["mi_day"] = d.groupby("date")["market_index"].transform("median")
    d["market_index"] = d["market_index"].fillna(d["mi_day"]).fillna(d.groupby("month")["market_index"].transform("median"))
    d["mi_day"] = d["mi_day"].fillna(d["market_index"])
    return d
