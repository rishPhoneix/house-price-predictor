"""Load model artifacts, falling back gracefully so a deployed app never shows a blank page."""
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .pipeline import LEGACY_FILE, MODELS_FILE, read_reference
from .spec import FEATURES

DEFAULT_DIR = "model"


@dataclass
class Artifacts:
    models: dict = field(default_factory=dict)      # key -> bundle
    reference: pd.DataFrame | None = None           # real blocks used for the nearby-prices map
    notes: list = field(default_factory=list)       # plain-language status messages for the UI
    standin: bool = False                           # True if models were trained on stand-in data


def model_dir() -> str:
    return os.environ.get("HPP_MODEL_DIR", DEFAULT_DIR)


def load_artifacts(directory: str | None = None, auto_train: bool = False) -> Artifacts:
    """Order of preference: models.pkl -> train now (if allowed) -> legacy baseline pickle."""
    d = Path(directory or model_dir())
    art = Artifacts()
    models_path = d / MODELS_FILE

    loaded = None
    if models_path.exists():
        try:
            with open(models_path, "rb") as f:
                loaded = pickle.load(f)
        except Exception as exc:   # e.g. trained under a different scikit-learn version
            art.notes.append(f"Saved models could not be loaded ({type(exc).__name__}); they were likely made "
                             "with a different scikit-learn version.")
            models_path = None

    if loaded is None and auto_train:
        try:
            from . import pipeline
            pipeline.run(d)
            with open(d / MODELS_FILE, "rb") as f:
                loaded = pickle.load(f)
            art.notes.append("Models were trained automatically on first launch.")
        except Exception as exc:  # network down, read-only disk, ...
            art.notes.append(f"Automatic training was not possible ({type(exc).__name__}).")

    if loaded is not None:
        art.models = loaded
    elif (d / LEGACY_FILE).exists():
        with open(d / LEGACY_FILE, "rb") as f:
            legacy = pickle.load(f)
        art.models = {"baseline": {
            "key": "baseline", "label": "Baseline Linear Regression", "model": legacy["model"],
            "features": legacy.get("features", FEATURES), "metrics": None, "interval": None,
            "background": None, "meta": {"data_source": "california_housing"}}}
        art.notes.append("Only the baseline model file was found. Run `python train.py` to enable the "
                         "other models, prediction ranges, explanations and the nearby-prices map.")

    art.reference = read_reference(d)
    art.standin = any(b["meta"].get("data_source") == "standin" for b in art.models.values())
    return art
