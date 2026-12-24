"""Trains a small model on made-up applicants and registers it in a temporary
MLflow folder, so the tests need neither the Kaggle data nor a trained model."""
import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

import config
from preprocessing import SKOPS_TRUSTED_TYPES, make_pipeline

COLUMNS = [
    'RevolvingUtilizationOfUnsecuredLines', 'age', 'NumberOfTime30-59DaysPastDueNotWorse',
    'DebtRatio', 'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents'
]


@pytest.fixture(scope="session")
def applicants():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({
        COLUMNS[0]: rng.uniform(0, 1, n),
        COLUMNS[1]: rng.integers(21, 80, n),
        COLUMNS[2]: rng.poisson(0.4, n),
        COLUMNS[3]: rng.uniform(0, 1, n),
        COLUMNS[4]: rng.normal(6000, 1500, n),
        COLUMNS[5]: rng.integers(0, 15, n),
        COLUMNS[6]: rng.poisson(0.3, n),
        COLUMNS[7]: rng.integers(0, 3, n),
        COLUMNS[8]: rng.poisson(0.2, n),
        COLUMNS[9]: rng.integers(0, 4, n).astype(float),
    })
    y = ((X[COLUMNS[0]] + X[COLUMNS[6]] + rng.normal(0, 0.3, n)) > 1.3).astype(int)
    X.loc[::10, 'MonthlyIncome'] = np.nan
    X.loc[1, 'MonthlyIncome'] = 3_000_000
    return X, y


@pytest.fixture(scope="session")
def registered_model(applicants, tmp_path_factory):
    """The fitted pipeline, also saved as the champion in a temporary registry."""
    uri = (tmp_path_factory.mktemp("mlflow") / "mlruns").as_uri()
    config.MLRUNS_URI = uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    pipeline = make_pipeline(GradientBoostingClassifier(n_estimators=20, random_state=0))
    pipeline.fit(*applicants)
    with mlflow.start_run(run_name="test_model"):
        mlflow.log_metrics({"test_auc": 0.8, "pr_auc": 0.4, "cv_auc_mean": 0.8, "f1_weighted": 0.9})
        info = mlflow.sklearn.log_model(
            pipeline, name="model", registered_model_name=config.REGISTERED_MODEL,
            serialization_format="skops", skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    mlflow.MlflowClient().set_registered_model_alias(
        config.REGISTERED_MODEL, config.CHAMPION_ALIAS, info.registered_model_version
    )
    return pipeline


@pytest.fixture(scope="session")
def client(registered_model):
    from fastapi.testclient import TestClient
    import api  # loads the champion from the temporary registry
    return TestClient(api.app)
