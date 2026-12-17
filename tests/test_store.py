import pytest

from hpp import pipeline, store
from hpp.data import make_standin


def test_loads_full_set(art):
    assert len(art.models) == 3 and art.reference is not None and art.standin


def test_legacy_pickle_still_loads_and_predicts(legacy_dir):
    import pandas as pd
    from conftest import SAMPLE
    from hpp.modeling import predict_value
    a = store.load_artifacts(legacy_dir)
    assert list(a.models) == ["baseline"] and a.notes
    p = predict_value(a.models["baseline"], pd.DataFrame([SAMPLE])).iloc[0]
    assert 0 <= p["pred"] <= 5 and pd.isna(p["low"])


def test_empty_dir_gives_no_models(tmp_path):
    assert store.load_artifacts(tmp_path).models == {}


def test_auto_train_failure_falls_back_to_legacy(legacy_dir, tmp_path, monkeypatch):
    import shutil
    shutil.copy(legacy_dir / "linear_regression.pkl", tmp_path)
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    a = store.load_artifacts(tmp_path, auto_train=True)
    assert list(a.models) == ["baseline"]
    assert any("not possible" in n for n in a.notes)


def test_auto_train_success_creates_all_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "load_california", lambda: make_standin(1500))
    a = store.load_artifacts(tmp_path, auto_train=True)
    assert len(a.models) == 3 and a.reference is not None
    assert (tmp_path / "metrics.json").exists() and (tmp_path / "linear_regression.pkl").exists()


def test_corrupt_models_file_falls_back_and_can_retrain(legacy_dir, tmp_path, monkeypatch):
    import shutil
    shutil.copy(legacy_dir / "linear_regression.pkl", tmp_path)
    (tmp_path / "models.pkl").write_bytes(b"not a pickle")
    a = store.load_artifacts(tmp_path)
    assert list(a.models) == ["baseline"] and any("could not be loaded" in n for n in a.notes)
    monkeypatch.setattr(pipeline, "load_california", lambda: make_standin(1500))
    b = store.load_artifacts(tmp_path, auto_train=True)
    assert len(b.models) == 3
