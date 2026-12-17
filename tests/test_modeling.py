import numpy as np
import pandas as pd

from conftest import SAMPLE
from hpp.explain import explain
from hpp.modeling import LABELS, predict_value
from hpp.spec import FEATURES, PRICE_UNIT, TARGET_CAP


def test_all_models_trained_with_metadata(art):
    assert set(art.models) == set(LABELS)
    for b in art.models.values():
        assert set(b["metrics"]["test"]) == {"MAE", "RMSE", "R2"}
        assert b["meta"]["data_source"] == "standin"


def test_interval_is_ordered_and_roughly_calibrated(art):
    for b in art.models.values():
        iv = b["interval"]
        assert iv["lo"] < 0 < iv["hi"]
        assert 0.70 <= iv["test_coverage"] <= 0.90      # target is 0.80


def test_gbm_beats_baseline_on_standin(art):
    assert art.models["gbm"]["metrics"]["test"]["R2"] > art.models["baseline"]["metrics"]["test"]["R2"]


def test_predictions_are_clipped_and_ordered(art):
    b = art.models["baseline"]
    rows = pd.DataFrame([SAMPLE, dict(SAMPLE, MedInc=0.5, Latitude=33.0)])
    rows.loc[1, ["HouseAge", "AveRooms"]] = [1, 1]
    p = predict_value(b, rows)
    assert (p["pred"].between(0, TARGET_CAP)).all()
    assert (p["low"] <= p["high"]).all()
    assert bool(p.loc[0, "clipped"]) == (p.loc[0, "raw"] != p.loc[0, "pred"])


def test_linear_explanation_matches_coefficients_exactly(art):
    b = art.models["baseline"]
    ex = explain(b, SAMPLE)["table"].set_index("feature")
    coef = dict(zip(FEATURES, b["model"].coef_))
    for f in FEATURES:
        expected = coef[f] * (SAMPLE[f] - b["background"][f]) * PRICE_UNIT
        assert np.isclose(ex.loc[f, "effect"], expected, rtol=1e-6, atol=1e-6)


def test_explanation_sorted_by_magnitude(art):
    t = explain(art.models["gbm"], SAMPLE)["table"]["effect"].abs().tolist()
    assert t == sorted(t, reverse=True)
