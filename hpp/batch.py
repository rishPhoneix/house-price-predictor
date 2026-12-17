"""CSV batch prediction: validate, predict, report problems in plain language."""
import io

import pandas as pd

from .modeling import predict_value
from .spec import FEATURES, PRICE_UNIT, SPEC, VALID

MAX_ROWS = 50_000


class BatchError(ValueError):
    """Raised with a message that is safe to show to the user."""


def template_csv() -> str:
    rows = [{k: SPEC[k][3] for k in FEATURES},
            dict(MedInc=8.3, HouseAge=41, AveRooms=6.9, AveBedrms=1.0, Population=322,
                 AveOccup=2.5, Latitude=37.88, Longitude=-122.23)]
    return pd.DataFrame(rows, columns=FEATURES).to_csv(index=False)


def read_csv(data: bytes | str) -> pd.DataFrame:
    try:
        buf = io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)
        df = pd.read_csv(buf)
    except Exception as exc:
        raise BatchError(f"Could not read that file as a CSV ({type(exc).__name__}).") from exc
    if df.empty:
        raise BatchError("The file has no rows.")
    if len(df) > MAX_ROWS:
        raise BatchError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    return df


def predict_csv(df: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, list[str]]:
    """Return (results, problems). Rows with bad values get blank predictions, not a crash."""
    df = df.rename(columns={c: c.strip() for c in df.columns})
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise BatchError("Missing column(s): " + ", ".join(missing) +
                         ". Download the template to see the expected columns.")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    problems = []
    bad = X.isna().any(axis=1)
    out_of_limits = pd.Series(False, index=X.index)
    for name, (lo, hi) in VALID.items():
        out_of_limits |= ~X[name].between(lo, hi) & X[name].notna()
    invalid = bad | out_of_limits
    if bad.any():
        problems.append(f"{int(bad.sum())} row(s) have missing or non-numeric values (first at row {int(bad.idxmax()) + 2}).")
    if out_of_limits.any():
        problems.append(f"{int(out_of_limits.sum())} row(s) have values outside plausible limits.")

    result = df.copy()
    for col in ("predicted_value_usd", "range_low_usd", "range_high_usd"):
        result[col] = pd.NA
    if (~invalid).any():
        p = predict_value(bundle, X[~invalid])
        result.loc[~invalid, "predicted_value_usd"] = (p["pred"].to_numpy() * PRICE_UNIT).round(0)
        result.loc[~invalid, "range_low_usd"] = (p["low"].to_numpy() * PRICE_UNIT).round(0)
        result.loc[~invalid, "range_high_usd"] = (p["high"].to_numpy() * PRICE_UNIT).round(0)
        if p["clipped"].any():
            problems.append(f"{int(p['clipped'].sum())} prediction(s) were clipped to the $0 to $500,000 range.")
    result["note"] = ""
    result.loc[invalid, "note"] = "skipped: invalid input"
    if result["range_low_usd"].isna().all():
        result = result.drop(columns=["range_low_usd", "range_high_usd"])
    return result, problems
