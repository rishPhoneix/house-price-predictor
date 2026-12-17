"""Shared fixtures. Models are trained on synthetic stand-in data so tests need no network."""
import shutil
from pathlib import Path

import pytest

from hpp import pipeline

REPO = Path(__file__).resolve().parent.parent
SAMPLE = dict(MedInc=8.3, HouseAge=41, AveRooms=6.9, AveBedrms=1.0, Population=322,
              AveOccup=2.5, Latitude=37.88, Longitude=-122.23)


@pytest.fixture(scope="session")
def full_dir(tmp_path_factory):
    """A complete artifact folder (all models, metrics, reference sample)."""
    d = tmp_path_factory.mktemp("full_model")
    pipeline.run(d, standin=True)
    return d


@pytest.fixture(scope="session")
def legacy_dir(tmp_path_factory):
    """A folder holding only the notebook's original pickle, copied from the real repo file."""
    src = REPO / "model" / "linear_regression.pkl"
    if not src.exists():
        pytest.skip("repo has no model/linear_regression.pkl")
    d = tmp_path_factory.mktemp("legacy_model")
    shutil.copy(src, d / "linear_regression.pkl")
    return d


@pytest.fixture(scope="session")
def art(full_dir):
    from hpp.store import load_artifacts
    return load_artifacts(full_dir)
