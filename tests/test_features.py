import numpy as np
import pandas as pd

from hpp.data import make_standin
from hpp.features import FeatureEngineer
from hpp.spec import FEATURES


def test_columns_added_and_population_dropped():
    df = make_standin(500)[FEATURES]
    out = FeatureEngineer().fit_transform(df)
    assert "Population" not in out.columns
    assert {"BedroomRatio", "LogPopulation", "LogAveOccup"} <= set(out.columns)


def test_caps_are_learned_in_fit_not_recomputed_on_transform():
    train = make_standin(2000, seed=1)[FEATURES]
    fe = FeatureEngineer().fit(train)
    extreme = train.iloc[[0]].copy()
    extreme["AveRooms"] = 500.0
    out = fe.transform(extreme)
    assert out["AveRooms"].iloc[0] == fe.rooms_cap_ < 500.0     # single row is still capped


def test_single_row_equals_same_row_in_batch():
    df = make_standin(800)[FEATURES]
    fe = FeatureEngineer().fit(df)
    one = fe.transform(df.iloc[[5]])
    many = fe.transform(df.iloc[:50])
    assert np.allclose(one.to_numpy(), many.iloc[[5]].to_numpy())


def test_does_not_mutate_input():
    df = make_standin(100)[FEATURES]
    before = df.copy()
    FeatureEngineer().fit_transform(df)
    pd.testing.assert_frame_equal(df, before)
