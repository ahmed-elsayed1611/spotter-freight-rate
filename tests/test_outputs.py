"""Run after scripts/predict.py:  pytest -q"""
import pandas as pd

def test_predictions_file():
    p = pd.read_csv("outputs/validation_predictions.csv")
    t = pd.read_csv("data/validation_predictions_template.csv")
    assert list(p.columns) == ["load_id", "predicted_rate"]
    assert len(p) == 12000 and p["load_id"].tolist() == t["load_id"].tolist()
    assert p["predicted_rate"].notna().all() and (p["predicted_rate"] > 0).all()

def test_december_file():
    d = pd.read_csv("outputs/december_chart_inputs_completed.csv")
    assert len(d) == 31 and d["predicted_rate"].notna().all()
    assert d["predicted_rate"].between(500, 1500).all()     # sanity: 360-mile Dry Van load
