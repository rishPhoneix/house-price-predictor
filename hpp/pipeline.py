"""Train everything and write the artifacts the app, API and CLI read."""
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .data import load_california, make_standin
from .modeling import train_all
from .spec import FEATURES, TARGET

MODELS_FILE = "models.pkl"
METRICS_FILE = "metrics.json"
REFERENCE_FILE = "reference_sample.csv"
LEGACY_FILE = "linear_regression.pkl"     # the original notebook's format, kept for compatibility


def run(out_dir: str | Path = "model", standin: bool = False, n_reference: int = 2500, seed: int = 42) -> dict:
    """Train all models and save artifacts into out_dir. Returns the metrics summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = "standin" if standin else "california_housing"
    df = make_standin() if standin else load_california()

    bundles = train_all(df, data_source=source, seed=seed)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for b in bundles.values():
        b["meta"]["trained_at"] = trained_at

    with open(out / MODELS_FILE, "wb") as f:
        pickle.dump(bundles, f)
    with open(out / LEGACY_FILE, "wb") as f:      # same format the notebook has always written
        pickle.dump({"model": bundles["baseline"]["model"], "features": list(FEATURES)}, f)

    ref = df[FEATURES + [TARGET]].sample(n=min(n_reference, len(df)), random_state=seed)
    ref.round(5).to_csv(out / REFERENCE_FILE, index=False)

    summary = {"data_source": source, "trained_at": trained_at, "n_rows": int(len(df)),
               "models": {k: {"label": b["label"], **b["metrics"], "interval": b["interval"]}
                          for k, b in bundles.items()}}
    (out / METRICS_FILE).write_text(json.dumps(summary, indent=2))
    return summary


def read_reference(out_dir: str | Path) -> pd.DataFrame | None:
    p = Path(out_dir) / REFERENCE_FILE
    return pd.read_csv(p) if p.exists() else None
