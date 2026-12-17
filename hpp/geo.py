"""Location helpers: city presets, nearest actual blocks, and a plain-text map summary."""
import numpy as np
import pandas as pd

from .spec import PRICE_UNIT

# Presets so nobody has to click a map or know coordinates. All approximate city centres.
PRESETS = {
    "Los Angeles": (34.05, -118.25),
    "San Francisco": (37.77, -122.42),
    "San Diego": (32.72, -117.16),
    "San Jose": (37.34, -121.89),
    "Sacramento": (38.58, -121.49),
    "Fresno": (36.74, -119.79),
    "Oakland": (37.80, -122.27),
    "Santa Barbara": (34.42, -119.70),
    "Irvine": (33.68, -117.83),
    "Bakersfield": (35.37, -119.02),
    "Redding": (40.59, -122.39),
    "Palm Springs": (33.83, -116.55),
}
CUSTOM = "Custom coordinates"

CA_BOX = (32.4, 42.1, -124.6, -114.0)   # lat_min, lat_max, lon_min, lon_max


def in_california_box(lat: float, lon: float) -> bool:
    return CA_BOX[0] <= lat <= CA_BOX[1] and CA_BOX[2] <= lon <= CA_BOX[3]


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def nearby(ref: pd.DataFrame, lat: float, lon: float, k: int = 15) -> pd.DataFrame:
    """The k closest real block groups, with distance in km, nearest first."""
    d = ref.copy()
    d["distance_km"] = haversine_km(lat, lon, d["Latitude"].to_numpy(), d["Longitude"].to_numpy())
    d = d.nsmallest(k, "distance_km").reset_index(drop=True)
    d["value_usd"] = d["MedHouseVal"] * PRICE_UNIT
    return d


def summarize(near: pd.DataFrame) -> str:
    """One sentence that carries the map's information for screen readers and slow connections."""
    if near.empty:
        return "No nearby data available."
    v = near["value_usd"]
    return (f"Among the {len(near)} closest block groups (within {near['distance_km'].max():.1f} km), "
            f"actual median house values range from ${v.min():,.0f} to ${v.max():,.0f}, "
            f"with a middle value of ${v.median():,.0f}.")


def fit_view(lats, lons, px_w: int = 340, px_h: int = 360, pad: float = 0.2) -> dict:
    """Centre and web-map zoom that fit all points on a map px_w x px_h pixels in size.

    Sized for a phone by default so nothing is cropped on small screens; larger screens
    simply show a little extra margin (the map can be zoomed with the scroll wheel).
    """
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    merc = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    span_x = max(np.radians(lons.max() - lons.min()) * (1 + 2 * pad), np.radians(0.02))
    span_y = max((merc(lats.max()) - merc(lats.min())) * (1 + 2 * pad), np.radians(0.02))
    z = min(np.log2(2 * np.pi * px_w / (512 * span_x)), np.log2(2 * np.pi * px_h / (512 * span_y)))
    return {"lat": float((lats.max() + lats.min()) / 2), "lon": float((lons.max() + lons.min()) / 2),
            "zoom": float(np.clip(z, 3.0, 15.0))}
