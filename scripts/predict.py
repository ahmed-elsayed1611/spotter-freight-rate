"""Final model on all clean Jan-Oct loads -> Nov-Dec predictions + fixed December chart inputs.

Usage: python scripts/predict.py --data-dir data --out-dir outputs
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from freight.cleaning import clean, flag_implausible_prices
from freight.data import add_basic_columns, load
from freight.models import fit_predict

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data"); ap.add_argument("--out-dir", default="outputs")
a = ap.parse_args(); pathlib.Path(a.out_dir).mkdir(exist_ok=True)

train, valid = load(a.data_dir)
train = clean(train); valid = clean(valid)
train = train[flag_implausible_prices(train) == 0]

# 1) 12,000 Nov-Dec loads
pred = fit_predict(train, valid)["blend"]
pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": np.round(pred, 2)}) \
  .to_csv(f"{a.out_dir}/validation_predictions.csv", index=False)

# 2) fixed December load: no market signals given -> use that day's median from the Nov-Dec loads
dec_raw = pd.read_csv(f"{a.data_dir}/december_chart_inputs.csv")
dec = add_basic_columns(dec_raw.drop(columns="predicted_rate"))
for side in ["pickup", "delivery"]:
    xy = train.drop_duplicates(side).set_index(side)[[f"{side}_lat", f"{side}_lon"]]
    dec[f"{side}_lat"] = dec[side].map(xy[f"{side}_lat"]); dec[f"{side}_lon"] = dec[side].map(xy[f"{side}_lon"])
dec["market_index"] = dec["date"].map(valid.groupby("date")["market_index"].median())
dec["quote_signal"] = dec["date"].map(valid.groupby("date")["quote_signal"].median())
dec = clean(dec)
dec_raw["predicted_rate"] = np.round(fit_predict(train, dec)["blend"], 2)
dec_raw.to_csv(f"{a.out_dir}/december_chart_inputs_completed.csv", index=False)
print("written:", f"{a.out_dir}/validation_predictions.csv", f"{a.out_dir}/december_chart_inputs_completed.csv")
