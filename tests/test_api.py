import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLE


@pytest.fixture
def client(full_dir, monkeypatch):
    monkeypatch.setenv("HPP_MODEL_DIR", str(full_dir))
    import api
    with TestClient(api.app) as c:
        yield c


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "models": ["baseline", "engineered", "gbm"]}
    assert len(client.get("/models").json()) == 3


def test_predict_with_range_and_explanation(client):
    r = client.post("/predict", json={**SAMPLE, "model": "gbm", "explain": True})
    assert r.status_code == 200
    j = r.json()
    assert j["range_usd"]["low"] <= j["predicted_value_usd"] <= j["range_usd"]["high"]
    assert set(j["effects_usd"]) == set(SAMPLE)


def test_validation_and_unknown_model(client):
    assert client.post("/predict", json={**SAMPLE, "Latitude": 80}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in SAMPLE.items() if k != "MedInc"}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "model": "nope"}).status_code == 404


def test_batch(client):
    r = client.post("/predict/batch", json={"model": "baseline", "rows": [SAMPLE, {**SAMPLE, "MedInc": 2.0}]})
    p = [x["predicted_value_usd"] for x in r.json()["predictions"]]
    assert len(p) == 2 and p[0] > p[1]
    assert client.post("/predict/batch", json={"rows": []}).status_code == 422


def test_legacy_only_folder(legacy_dir, monkeypatch):
    monkeypatch.setenv("HPP_MODEL_DIR", str(legacy_dir))
    import api
    with TestClient(api.app) as c:
        r = c.post("/predict", json=SAMPLE)                 # default 'gbm' falls back to the only model
        assert r.status_code == 200 and r.json()["range_usd"] is None
        assert c.post("/predict", json={**SAMPLE, "explain": True}).status_code == 409
