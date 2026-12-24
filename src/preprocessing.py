"""Preprocessing shared by training and serving.

Everything that changes a feature value lives inside the pipeline, so the API
applies exactly what the model was trained with.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

# Heavy-tailed features, e.g. MonthlyIncome reaches 3 million
CLIP_COLUMNS = [
    'RevolvingUtilizationOfUnsecuredLines',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfTimes90DaysLate'
]

# Our own class has to be listed as trusted for skops to load the saved model
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "preprocessing.QuantileClipper"]


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Caps columns of a DataFrame at an upper quantile learned in fit().

    The limits come only from the data passed to fit(), so test rows and
    cross-validation folds never influence them. Missing values stay missing.
    """

    def __init__(self, columns, quantile=0.99):
        self.columns = columns
        self.quantile = quantile

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.upper_ = [float(X[col].quantile(self.quantile)) for col in self.columns]
        return self

    def transform(self, X):
        check_is_fitted(self, "upper_")
        X = X.copy()
        for col, upper in zip(self.columns, self.upper_):
            X[col] = X[col].clip(upper=upper)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def make_pipeline(model):
    """Clip → Impute → Scale → Model."""
    return Pipeline([
        ('clipper', QuantileClipper(CLIP_COLUMNS)),
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', model)
    ])
