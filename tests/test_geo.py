import pandas as pd

from hpp import geo


def test_haversine_la_to_sf_is_about_559km():
    d = float(geo.haversine_km(*geo.PRESETS["Los Angeles"], *geo.PRESETS["San Francisco"]))
    assert 550 < d < 570


def test_nearby_sorted_and_sized(art):
    near = geo.nearby(art.reference, 37.77, -122.42, k=12)
    assert len(near) == 12
    assert near["distance_km"].is_monotonic_increasing
    assert {"value_usd", "distance_km"} <= set(near.columns)


def test_summary_mentions_range_and_count(art):
    s = geo.summarize(geo.nearby(art.reference, 34.05, -118.25, k=10))
    assert "10 closest" in s and "$" in s


def test_summary_handles_empty():
    assert "No nearby" in geo.summarize(pd.DataFrame())


def test_california_box_and_presets():
    assert geo.in_california_box(*geo.PRESETS["Fresno"])
    assert not geo.in_california_box(40.7, -74.0)       # New York
    assert all(geo.in_california_box(*v) for v in geo.PRESETS.values())


def test_fit_view_contains_all_points_and_tightens_for_small_areas():
    import numpy as np
    wide = geo.fit_view([32.7, 37.8], [-122.4, -117.2])
    small = geo.fit_view([34.04, 34.07], [-118.27, -118.23])
    assert small["zoom"] > wide["zoom"]
    assert 32.7 < wide["lat"] < 37.8 and -122.4 < wide["lon"] < -117.2
    assert 3.0 <= geo.fit_view([34.0], [-118.0])["zoom"] <= 15.0      # single point is clamped
