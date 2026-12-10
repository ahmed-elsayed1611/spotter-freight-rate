"""Loading and basic derived columns."""
import numpy as np
import pandas as pd
from .config import DISTANCE_BANDS


def add_basic_columns(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.month
    d["lane"] = d["pickup"] + " -> " + d["delivery"]
    d["dband"] = pd.cut(d["distance"], DISTANCE_BANDS)
    if "posted_rate" in d:
        d["rate_per_mile"] = d["posted_rate"] / d["distance"]
    return d


def load(data_dir: str):
    train = add_basic_columns(pd.read_csv(f"{data_dir}/train_test.csv"))
    valid = add_basic_columns(pd.read_csv(f"{data_dir}/validation.csv"))
    return train, valid
