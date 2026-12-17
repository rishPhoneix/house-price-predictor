"""Model definitions, training, evaluation and prediction intervals."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FeatureEngineer
from .spec import FEATURES, PRICE_UNIT, RANDOM_STATE, TARGET, TARGET_CAP

INTERVAL_LEVEL = 0.80   # the app shows an 80% range

LABELS = {
    "baseline": "Baseline Linear Regression",
    "engineered": "Linear Regression + feature engineering",
    "gbm": "Gradient Boosting (HistGradientBoosting)",
}


def build(key: str):
    if key == "baseline":
        return LinearRegression()
    if key == "engineered":
        return Pipeline([("fe", FeatureEngineer()), ("scale", StandardScaler()), ("lr", LinearRegression())])
    if key == "gbm":
        return Pipeline([("fe", FeatureEngineer()),
                         ("gbm", HistGradientBoostingRegressor(random_state=RANDOM_STATE))])
    raise KeyError(key)


def evaluate(y_true, y_pred) -> dict:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


def train_all(df: pd.DataFrame, data_source: str, seed: int = RANDOM_STATE) -> dict:
    """Train every model on one 80/20 split and return {key: bundle}.

    Prediction intervals come from out-of-fold residuals on the TRAINING data only, so the
    test set stays untouched and the reported test coverage is an honest check.
    """
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)     # shuffled: rows are ordered by location
    background = {f: float(X_tr[f].median()) for f in FEATURES}
    alpha = (1 - INTERVAL_LEVEL) / 2

    bundles = {}
    for key in LABELS:
        model = build(key).fit(X_tr, y_tr)
        pred_te, pred_tr = model.predict(X_te), model.predict(X_tr)
        cv = cross_val_score(build(key), X, y, cv=kf, scoring="r2")
        oof = cross_val_predict(build(key), X_tr, y_tr, cv=kf)
        lo, hi = (float(q) for q in np.quantile(y_tr - oof, [alpha, 1 - alpha]))
        coverage = float(np.mean((y_te >= pred_te + lo) & (y_te <= pred_te + hi)))
        bundles[key] = {
            "key": key, "label": LABELS[key], "model": model, "features": list(FEATURES),
            "metrics": {"train": evaluate(y_tr, pred_tr), "test": evaluate(y_te, pred_te),
                        "cv_r2_mean": float(cv.mean()), "cv_r2_std": float(cv.std())},
            "interval": {"level": INTERVAL_LEVEL, "lo": lo, "hi": hi, "test_coverage": coverage},
            "background": background,
            "meta": {"data_source": data_source, "n_rows": int(len(df)), "n_train": int(len(X_tr)),
                     "sklearn": sklearn.__version__},
        }
    return bundles


def predict_value(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Predictions in $100k units, clipped to the dataset's valid range, with an optional interval."""
    raw = np.asarray(bundle["model"].predict(rows[bundle["features"]]), dtype=float)
    pred = np.clip(raw, 0.0, TARGET_CAP)
    out = pd.DataFrame({"raw": raw, "pred": pred, "clipped": raw != pred})
    iv = bundle.get("interval")
    if iv:
        out["low"] = np.clip(raw + iv["lo"], 0.0, TARGET_CAP)
        out["high"] = np.clip(raw + iv["hi"], 0.0, TARGET_CAP)
    else:
        out["low"] = np.nan
        out["high"] = np.nan
    return out


def dollars(x: float) -> str:
    return f"${x * PRICE_UNIT:,.0f}"
