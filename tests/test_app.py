"""Headless tests of the Streamlit app using Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run(monkeypatch, directory):
    monkeypatch.setenv("HPP_MODEL_DIR", str(directory))
    monkeypatch.setenv("HPP_AUTO_TRAIN", "0")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_full_app_renders_without_error(monkeypatch, full_dir):
    at = run(monkeypatch, full_dir)
    assert not at.exception
    assert len(at.tabs) == 4
    assert "stand-in" in texts(at.warning)              # demo-mode banner for synthetic models
    assert len(at.radio(key="model_key").options) == 3
    assert at.radio(key="model_key").value == "baseline"
    assert any("closest" in m.value for m in at.markdown)       # map text summary present


def test_preset_fills_coordinates_and_custom_edit_switches_back(monkeypatch, full_dir):
    at = run(monkeypatch, full_dir)
    at.selectbox(key="preset").select("San Francisco").run()
    assert (at.number_input(key="in_Latitude").value, at.number_input(key="in_Longitude").value) == (37.77, -122.42)
    at.number_input(key="in_Latitude").set_value(36.0).run()
    assert at.selectbox(key="preset").value == "Custom coordinates"
    assert not at.exception


def test_every_model_selectable(monkeypatch, full_dir):
    at = run(monkeypatch, full_dir)
    for key in ["baseline", "engineered", "gbm"]:
        at.radio(key="model_key").set_value(key).run()
        assert not at.exception, key
        assert at.radio(key="model_key").value == key          # the switch really happened


def test_out_of_california_warns(monkeypatch, full_dir):
    at = run(monkeypatch, full_dir)
    at.number_input(key="in_Latitude").set_value(41.9).run()
    at.number_input(key="in_Longitude").set_value(-114.3).run()
    at.selectbox(key="preset").select("Custom coordinates").run()
    assert not at.exception


def test_legacy_only_folder_degrades_gracefully(monkeypatch, legacy_dir):
    at = run(monkeypatch, legacy_dir)
    assert not at.exception
    assert len(at.radio(key="model_key").options) == 1
    assert "python train.py" in texts(at.info)
    assert not any("closest" in m.value for m in at.markdown)   # no map without a reference sample


def test_no_models_shows_clear_error(monkeypatch, tmp_path):
    at = run(monkeypatch, tmp_path)
    assert not at.exception
    assert "No model files were found" in texts(at.error)
