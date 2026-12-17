"""Dataset loading, plus a stand-in generator used only for tests and offline demos."""
import numpy as np
import pandas as pd

from .spec import FEATURES, TARGET, TARGET_CAP


def load_california() -> pd.DataFrame:
    """The real dataset (downloaded once by scikit-learn and cached)."""
    from sklearn.datasets import fetch_california_housing
    return fetch_california_housing(as_frame=True).frame[FEATURES + [TARGET]].copy()


def make_standin(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with the same columns as California Housing.

    NOT real data. It exists so tests and offline demos can run where the real dataset
    cannot be downloaded. Anything trained on it is flagged as 'standin' in its metadata.
    """
    rng = np.random.default_rng(seed)
    centers = np.array([[34.05, -118.25], [37.77, -122.42], [32.72, -117.16], [37.34, -121.89],
                        [38.58, -121.49], [36.74, -119.79], [33.68, -117.83], [34.42, -119.70]])
    premium = np.array([1.0, 1.7, 1.1, 1.6, 0.5, 0.2, 1.4, 1.2])
    idx = rng.integers(0, len(centers), n)
    lat = centers[idx, 0] + rng.normal(0, 0.18, n)
    lon = centers[idx, 1] + rng.normal(0, 0.18, n)
    med_inc = np.clip(rng.lognormal(1.25, 0.45, n), 0.5, 15.0)
    age = rng.integers(1, 53, n).astype(float)
    rooms = np.clip(rng.normal(5.4, 1.2, n) + 0.08 * med_inc, 2.0, 12.0)
    bedrooms = np.clip(rooms * rng.normal(0.2, 0.03, n), 0.7, 4.0)
    population = np.clip(rng.lognormal(7.0, 0.6, n), 20, 30000).round()
    occup = np.clip(rng.normal(3.0, 0.7, n), 1.0, 10.0)
    value = (0.42 * med_inc + 0.05 * med_inc ** 1.5 + 1.1 * premium[idx]
             + 0.006 * (52 - age) - 0.05 * occup + rng.normal(0, 0.45, n))
    value = np.clip(value, 0.15, TARGET_CAP)
    df = pd.DataFrame({"MedInc": med_inc, "HouseAge": age, "AveRooms": rooms, "AveBedrms": bedrooms,
                       "Population": population, "AveOccup": occup, "Latitude": lat, "Longitude": lon,
                       TARGET: value})
    return dfhpp/data.py
