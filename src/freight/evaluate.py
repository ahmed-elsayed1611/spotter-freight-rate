"""Metrics. 'clean' excludes test rows whose own price is implausible (unpredictable entry errors)."""
import numpy as np


def metrics(y_true, y_pred, clean_mask=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = np.ones(len(y_true), bool) if clean_mask is None else np.asarray(clean_mask, bool)
    ape = np.abs(y_pred - y_true) / y_true
    return {"MAPE_all_%": 100 * ape.mean(), "MAPE_clean_%": 100 * ape[m].mean(),
            "MAE_clean_$": np.abs(y_pred - y_true)[m].mean(), "bias_clean_%": 100 * np.median(y_pred[m] / y_true[m] - 1)}
