"""Training levels must be out-of-fold: a row's own price must not shape its own feature."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from freight.cleaning import clean
from freight.data import load
from freight.features import train_matrix

def test_changing_one_price_does_not_change_its_own_level():
    train, _ = load("data")
    t = clean(train).head(3000).copy()
    before = train_matrix(t).iloc[0]["lane_level"]
    t.iloc[0, t.columns.get_loc("posted_rate")] *= 10
    t["rate_per_mile"] = t["posted_rate"] / t["distance"]
    after = train_matrix(t).iloc[0]["lane_level"]
    assert np.isclose(before, after)
