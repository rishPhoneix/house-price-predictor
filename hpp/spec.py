"""Single source of truth for feature names, UI ranges and validation limits."""

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
PRICE_UNIT = 100_000      # target is in units of $100,000
TARGET_CAP = 5.0          # the dataset caps the target at about $500k
RANDOM_STATE = 42

# UI widgets: name -> (label, min, max, default, step, help). Ranges approximate the dataset.
SPEC = {
    "MedInc": ("Median income (x $10,000)", 0.5, 15.0, 3.5, 0.1, "3.5 means about $35,000"),
    "HouseAge": ("Median house age (years)", 1.0, 52.0, 29.0, 1.0, ""),
    "AveRooms": ("Average rooms per household", 1.0, 20.0, 5.4, 0.1, ""),
    "AveBedrms": ("Average bedrooms per household", 0.5, 5.0, 1.1, 0.05, ""),
    "Population": ("Block group population", 3.0, 35000.0, 1200.0, 50.0, ""),
    "AveOccup": ("Average household members", 0.5, 20.0, 3.0, 0.1, ""),
    "Latitude": ("Latitude", 32.5, 42.0, 34.0, 0.01, "California: about 32.5 to 42"),
    "Longitude": ("Longitude", -124.4, -114.3, -118.2, 0.01, "California: about -124.4 to -114.3"),
}

# Hard limits for the API and CSV upload. Wider than SPEC because the real dataset
# contains extreme rows (for example AveOccup above 1,000), which should still be accepted.
VALID = {
    "MedInc": (0.0, 20.0),
    "HouseAge": (0.0, 100.0),
    "AveRooms": (0.5, 200.0),
    "AveBedrms": (0.3, 60.0),
    "Population": (1.0, 40000.0),
    "AveOccup": (0.3, 1500.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-125.0, -114.0),
}


def typical_range_warnings(values: dict) -> list[str]:
    """Plain-language notes for inputs outside the range the model mostly saw."""
    notes = []
    for name, (label, lo, hi, *_rest) in SPEC.items():
        v = values.get(name)
        if v is not None and not (lo <= v <= hi):
            notes.append(f"{name} = {v:g} is outside the typical range {lo:g} to {hi:g}; treat the result as unreliable.")
    return notes
