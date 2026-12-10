"""Out-of-time validation: train Jan-Sep, test October. Writes outputs/validation_report.csv.

Usage: python scripts/validate.py --data-dir data --out-dir outputs
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from freight.cleaning import clean, flag_implausible_prices
from freight.data import load
from freight.evaluate import metrics
from freight.models import baseline, fit_predict

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data"); ap.add_argument("--out-dir", default="outputs")
a = ap.parse_args(); pathlib.Path(a.out_dir).mkdir(exist_ok=True)

train, _ = load(a.data_dir)
train = clean(train)
train["implausible"] = flag_implausible_prices(train)
tr = train[(train["month"] <= 9) & (train["implausible"] == 0)]
te = train[train["month"] == 10]
ok = te["implausible"].values == 0
preds = fit_predict(tr, te)
preds = {"baseline": baseline(tr, te), **preds}
report = pd.DataFrame({k: metrics(te["posted_rate"], p, ok) for k, p in preds.items()}).T.round(3)
print(report)
report.to_csv(f"{a.out_dir}/validation_report.csv")
