import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config
from preprocessing import CLIP_COLUMNS, QuantileClipper, make_pipeline


def test_limits_come_only_from_the_data_it_was_fitted_on():
    train = pd.DataFrame({"income": range(101), "age": range(101)})
    clipper = QuantileClipper(["income"], quantile=0.9).fit(train)
    out = clipper.transform(pd.DataFrame({"income": [50, 5000], "age": [50, 5000]}))
    assert clipper.upper_ == [90.0]
    assert out["income"].tolist() == [50, 90]
    assert out["age"].tolist() == [50, 5000]  # not in the list, so left alone


def test_missing_values_are_ignored_and_kept():
    clipper = QuantileClipper(["income"], quantile=1.0).fit(pd.DataFrame({"income": [1.0, np.nan, 3.0]}))
    out = clipper.transform(pd.DataFrame({"income": [np.nan, 10.0]}))
    assert np.isnan(out["income"][0]) and out["income"][1] == 3.0


def test_input_is_not_modified():
    X = pd.DataFrame({"income": [1.0, 2.0, 1000.0]})
    QuantileClipper(["income"], quantile=0.5).fit(X).transform(X)
    assert X["income"].tolist() == [1.0, 2.0, 1000.0]


def test_pipeline_caps_raw_values_when_serving(applicants):
    """The original bug: a linear model saw capped values in training, raw ones live."""
    X, y = applicants
    pipeline = make_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    limits = dict(zip(CLIP_COLUMNS, pipeline.named_steps["clipper"].upper_))
    at_limit = X.iloc[[0]].astype(float).assign(**limits)
    far_above = at_limit.assign(**{col: limit * 1000 for col, limit in limits.items()})
    assert np.array_equal(pipeline.predict_proba(at_limit), pipeline.predict_proba(far_above))


def test_saved_model_predicts_the_same(registered_model, applicants):
    X, _ = applicants
    loaded = mlflow.sklearn.load_model(config.CHAMPION_URI)
    assert np.array_equal(loaded.predict_proba(X), registered_model.predict_proba(X))
