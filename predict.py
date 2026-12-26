"""Predict delivery time (minutes) for one order.

Examples
  python predict.py --area "Dubai Marina" --food_type Pizza --time_of_day Evening \
                    --distance_km 4.2 --items_in_order 3 --traffic_level High \
                    --weather Clear --vehicle_type Motorbike
  python predict.py --json '{"area": "jvc", "food_type": "burger", "time_of_day": "Lunch",
                    "distance_km": 6, "items_in_order": 2, "vehicle_type": "Car"}'

traffic_level and weather may be omitted (the model handles them as missing).
Labels are cleaned the same way as in training ("jvc", "med", "motorcycle" all work).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # model.joblib references classes in delivery_pipeline.py

from delivery_pipeline import FEATURE_COLS  # noqa: E402

_MODEL = None


def load_model(path=ROOT / "model.joblib"):
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(path)
    return _MODEL


def predict_minutes(order: dict) -> float:
    """Return predicted delivery time in minutes for one order (a dict of raw fields)."""
    for k in ("distance_km", "items_in_order"):
        if order.get(k) not in (None, ""):
            v = float(order[k])
            if v <= 0:
                raise ValueError(f"{k} must be positive, got {v}")
    row = pd.DataFrame([{c: order.get(c) for c in FEATURE_COLS}])
    pred = float(load_model()["pipeline"].predict(row)[0])
    return round(max(pred, 1.0), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="order as a JSON object")
    for c in FEATURE_COLS:
        ap.add_argument(f"--{c}")
    a = ap.parse_args()
    order = json.loads(a.json) if a.json else {c: getattr(a, c) for c in FEATURE_COLS}
    missing = [c for c in ("area", "food_type", "time_of_day", "distance_km", "items_in_order", "vehicle_type")
               if order.get(c) in (None, "")]
    if missing:
        print(f"warning: missing {missing}; the model will impute them, so accuracy drops", file=sys.stderr)
    print(f"Predicted delivery time: {predict_minutes(order)} minutes")


if __name__ == "__main__":
    main()
