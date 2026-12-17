"""Dependency-free explanation of one prediction.

For each input we swap it for the typical (median) block's value and see how the prediction
moves. For the plain linear model this equals coefficient x (value - median) exactly. For the
other models it is an approximation: effects are one-feature-at-a-time and need not sum to
the total difference. SHAP would be the heavier alternative.
"""
import pandas as pd

from .spec import PRICE_UNIT


def explain(bundle: dict, values: dict) -> dict:
    feats, bg, model = bundle["features"], bundle["background"], bundle["model"]
    row = pd.DataFrame([values], columns=feats)
    variants = [row.iloc[0].to_dict()]
    for f in feats:
        alt = dict(values)
        alt[f] = bg[f]
        variants.append(alt)
    preds = model.predict(pd.DataFrame(variants, columns=feats))
    full = float(preds[0])
    effects = pd.DataFrame({
        "feature": feats,
        "your_value": [values[f] for f in feats],
        "typical_value": [bg[f] for f in feats],
        "effect": [(full - float(p)) * PRICE_UNIT for p in preds[1:]],
    })
    effects = effects.reindex(effects["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    typical = float(model.predict(pd.DataFrame([bg], columns=feats))[0]) * PRICE_UNIT
    return {"table": effects, "typical_prediction": typical, "prediction": full * PRICE_UNIT}
