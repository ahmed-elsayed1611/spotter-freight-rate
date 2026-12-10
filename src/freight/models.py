"""Baseline, Ridge, LightGBM and the final blend. All models predict log(price)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import BLEND_WEIGHT_LGB, LGB_PARAMS, SEEDS
from .features import LEVEL_COLS, test_matrix, train_matrix

RIDGE_NUM = ["log_distance", "logd2", "market_index", "mi_day", "quote_signal", "plat", "plon", "dlat", "dlon",
             "doy", "doy2", "weight", "weight_missing", "weight_was_negative", "mi_missing"] + LEVEL_COLS


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median $/mile of (distance band, equipment) x distance."""
    rpm = train.groupby(["dband", "equipment"], observed=True)["rate_per_mile"].median()
    return test["distance"].values * test.set_index(["dband", "equipment"]).index.map(rpm).values


def _ridge_frame(X: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    R = X.copy()
    R["weight"] = R["weight"].fillna(weight_fill)
    R["doy2"] = R["doy"] ** 2
    R["logd2"] = R["log_distance"] ** 2
    R["equipment"] = R["equipment"].astype(str)
    R["dow"] = R["dow"].astype(str)
    return R


def _ridge():
    ct = ColumnTransformer([("num", StandardScaler(), RIDGE_NUM),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment", "dow"])])
    return make_pipeline(ct, Ridge(alpha=1.0))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seeds=SEEDS) -> dict:
    """Train on `train` (already cleaned, implausible prices removed) and predict `test`."""
    Xtr, Xte = train_matrix(train), test_matrix(train, test)
    y = np.log(train["posted_rate"].values)
    lgb_log = np.mean([lgb.LGBMRegressor(**LGB_PARAMS, random_state=s, verbose=-1).fit(Xtr, y).predict(Xte)
                       for s in seeds], axis=0)
    w = Xtr["weight"].median()
    ridge_log = _ridge().fit(_ridge_frame(Xtr, w), y).predict(_ridge_frame(Xte, w))
    blend_log = BLEND_WEIGHT_LGB * lgb_log + (1 - BLEND_WEIGHT_LGB) * ridge_log
    return {"lightgbm": np.exp(lgb_log), "ridge": np.exp(ridge_log), "blend": np.exp(blend_log)}
