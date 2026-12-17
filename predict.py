"""Predict California house prices from the saved models.

Usage:
  python predict.py                                  # interactive prompts, default model
  python predict.py --model gbm --MedInc 8.3 --HouseAge 41 --AveRooms 6.9 --AveBedrms 1.0 \
                    --Population 322 --AveOccup 2.5 --Latitude 37.88 --Longitude -122.23
Run `python train.py` (or the notebook) first. With only the notebook's baseline file, --model baseline is used.
"""
import argparse
import sys

import pandas as pd

from hpp.modeling import dollars, predict_value
from hpp.spec import FEATURES
from hpp.store import load_artifacts

HINTS = {
    "MedInc": "median income, in $10,000s (e.g. 3.5)",
    "HouseAge": "median house age, years",
    "AveRooms": "average rooms per household",
    "AveBedrms": "average bedrooms per household",
    "Population": "block group population",
    "AveOccup": "average household members",
    "Latitude": "e.g. 37.88",
    "Longitude": "e.g. -122.23",
}


def main():
    art = load_artifacts()
    if not art.models:
        sys.exit("No model files found in model/. Run `python train.py` or the notebook first.")

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gbm" if "gbm" in art.models else "baseline", choices=list(art.models))
    for name in FEATURES:
        p.add_argument(f"--{name}", type=float)
    args = vars(p.parse_args())

    values = {}
    for name in FEATURES:
        if args[name] is None:
            while True:
                try:
                    args[name] = float(input(f"{name} ({HINTS.get(name, '')}): "))
                    break
                except ValueError:
                    print("Please enter a number.")
        values[name] = args[name]

    bundle = art.models[args["model"]]
    r = predict_value(bundle, pd.DataFrame([values], columns=FEATURES)).iloc[0]
    print(f"\nModel: {bundle['label']}")
    print(f"Predicted median house value: {r['pred']:.3f}  (about {dollars(r['pred'])})")
    if pd.notna(r["low"]):
        print(f"Likely range ({bundle['interval']['level']:.0%}): {dollars(r['low'])} to {dollars(r['high'])}")
    if r["clipped"]:
        print("Note: the raw output was outside $0 to $500,000 and was clipped; treat it as unreliable.")


if __name__ == "__main__":
    main()
