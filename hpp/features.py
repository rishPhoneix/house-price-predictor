"""Feature engineering as a proper, stateful scikit-learn transformer.

The notebook's original `add_features` function computed the 99th percentile of whatever
data it was handed. That differs between training and prediction and does nothing for a
single row. Here the caps are learned once in `fit` and reused in `transform`.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .spec import FEATURES


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds BedroomRatio, LogPopulation, LogAveOccup; caps AveRooms/AveOccup; drops Population."""

    def __init__(self, cap_quantile: float = 0.99):
        self.cap_quantile = cap_quantile

    def _frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[FEATURES].copy()
        return pd.DataFrame(np.asarray(X), columns=FEATURES)

    def fit(self, X, y=None):
        d = self._frame(X)
        self.rooms_cap_ = float(d["AveRooms"].quantile(self.cap_quantile))
        self.occup_cap_ = float(d["AveOccup"].quantile(self.cap_quantile))
        self.feature_names_out_ = self._transform(d).columns.tolist()
        return self

    def _transform(self, d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
        out["LogPopulation"] = np.log1p(out["Population"])
        out["LogAveOccup"] = np.log(out["AveOccup"].clip(lower=0.5))
        out["AveRooms"] = out["AveRooms"].clip(upper=getattr(self, "rooms_cap_", np.inf))
        out["AveOccup"] = out["AveOccup"].clip(upper=getattr(self, "occup_cap_", np.inf))
        return out.drop(columns=["Population"])

    def transform(self, X):
        return self._transform(self._frame(X))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
