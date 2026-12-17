import pytest

from hpp import batch


def test_template_roundtrip(art):
    df = batch.read_csv(batch.template_csv())
    res, problems = batch.predict_csv(df, art.models["gbm"])
    assert res["predicted_value_usd"].notna().all() and not problems
    assert (res["range_low_usd"] <= res["predicted_value_usd"]).all()


def test_missing_column_is_a_clear_error(art):
    df = batch.read_csv("MedInc,HouseAge\n3,20\n")
    with pytest.raises(batch.BatchError, match="Missing column"):
        batch.predict_csv(df, art.models["gbm"])


def test_bad_rows_are_skipped_not_fatal(art):
    csv = batch.template_csv() + "abc,20,5,1,1000,3,34,-118\n3,20,5,1,1000,3,10,-118\n"
    res, problems = batch.predict_csv(batch.read_csv(csv), art.models["gbm"])
    assert res["predicted_value_usd"].notna().sum() == 2
    assert (res["note"] == "skipped: invalid input").sum() == 2
    assert len(problems) == 2


def test_empty_and_unreadable_files():
    with pytest.raises(batch.BatchError):
        batch.read_csv("MedInc\n")
    with pytest.raises(batch.BatchError):
        batch.read_csv(b"\x00\x01\x02not,a\"csv")  # unreadable or empty either way


def test_too_many_rows(monkeypatch):
    monkeypatch.setattr(batch, "MAX_ROWS", 2)
    with pytest.raises(batch.BatchError, match="limit"):
        batch.read_csv(batch.template_csv() + "1,1,1,1,1,1,34,-118\n")


def test_legacy_bundle_has_no_range_columns(legacy_dir):
    from hpp import store
    a = store.load_artifacts(legacy_dir)
    res, _ = batch.predict_csv(batch.read_csv(batch.template_csv()), a.models["baseline"])
    assert "range_low_usd" not in res.columns and res["predicted_value_usd"].notna().all()
