"""Predict California house prices from the saved model.

Usage:
  python predict.py                  # interactive prompts
  python predict.py --MedInc 8.3 --HouseAge 41 --AveRooms 6.9 --AveBedrms 1.0 \
                    --Population 322 --AveOccup 2.5 --Latitude 37.88 --Longitude -122.23
Run the notebook first so model/linear_regression.pkl exists.
"""
import argparse, pickle, sys
import pandas as pd

MODEL_PATH = "model/linear_regression.pkl"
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
    try:
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
    except FileNotFoundError:
        sys.exit(f"{MODEL_PATH} not found. Run the notebook first.")
    model, features = bundle["model"], bundle["features"]

    p = argparse.ArgumentParser()
    for name in features:
        p.add_argument(f"--{name}", type=float)
    args = vars(p.parse_args())

    values = {}
    for name in features:
        if args[name] is None:
            while True:
                try:
                    args[name] = float(input(f"{name} ({HINTS.get(name, '')}): "))
                    break
                except ValueError:
                    print("Please enter a number.")
        values[name] = args[name]

    pred = float(model.predict(pd.DataFrame([values], columns=features))[0])
    print(f"\nPredicted median house value: {pred:.3f}  (≈ ${pred * 100_000:,.0f})")
    if pred < 0:
        print("Note: linear regression can output negative values for unusual inputs.")

if __name__ == "__main__":
    main()
