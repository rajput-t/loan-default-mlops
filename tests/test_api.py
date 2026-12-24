import pandas as pd
import pytest

APPLICANT = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95,
    "age": 28,
    "NumberOfTime30_59DaysPastDueNotWorse": 4,
    "DebtRatio": 0.85,
    "MonthlyIncome": 2500,
    "NumberOfOpenCreditLinesAndLoans": 12,
    "NumberOfTimes90DaysLate": 3,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60_89DaysPastDueNotWorse": 2,
    "NumberOfDependents": 3,
}


def test_health(client):
    assert client.get("/health").json() == {"status": "healthy", "model_loaded": True}


def test_api_scores_match_the_pipeline(client, registered_model):
    row = {k.replace("30_59", "30-59").replace("60_89", "60-89"): v for k, v in APPLICANT.items()}
    X = pd.DataFrame([row])[list(registered_model.feature_names_in_)]
    expected = registered_model.predict_proba(X)[0][1]
    body = client.post("/predict", json=APPLICANT).json()
    assert body["default_probability"] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("proba, risk, approved", [
    (0.1499, "LOW", True), (0.15, "MEDIUM", True), (0.3999, "MEDIUM", True), (0.40, "HIGH", False),
])
def test_risk_bands(client, proba, risk, approved):
    from api import classify
    result = classify(proba)
    assert (result.risk_category, result.approve_loan) == (risk, approved)


@pytest.mark.parametrize("change", [
    {"age": 10}, {"MonthlyIncome": -1}, {"RevolvingUtilizationOfUnsecuredLines": 2}, {"DebtRatio": None},
])
def test_invalid_applicants_are_rejected(client, change):
    assert client.post("/predict", json=APPLICANT | change).status_code == 422


def test_explain_lists_every_feature_by_impact(client):
    drivers = client.post("/explain", json=APPLICANT).json()["drivers"]
    impacts = [abs(d["impact"]) for d in drivers]
    assert {d["feature"] for d in drivers} == set(APPLICANT)
    assert impacts == sorted(impacts, reverse=True)


def test_model_info_reports_the_champion(client):
    info = client.get("/model-info").json()
    assert info["model"]["run_name"] == "test_model"
    assert info["experiments"][0]["is_champion"] is True
