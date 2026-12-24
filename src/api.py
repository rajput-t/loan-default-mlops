from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from config import (
    MLRUNS_URI, EXPERIMENT_NAME, REGISTERED_MODEL, CHAMPION_ALIAS, CHAMPION_URI
)

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
MODEL_LABEL = f"{REGISTERED_MODEL}@{CHAMPION_ALIAS}"

# Risk policy: LOW below 15%, MEDIUM below 40%, HIGH (and declined) at 40%+
LOW_RISK_MAX = 0.15
APPROVE_MAX  = 0.40

# Share of applicants in data/loan_data.csv who defaulted (SeriousDlqin2yrs = 1)
PORTFOLIO_DEFAULT_RATE = 0.0668

STATIC_DIR = Path(__file__).resolve().parent / "static"

# API field name -> column name the model was trained on
FIELD_TO_COLUMN = {
    "RevolvingUtilizationOfUnsecuredLines": "RevolvingUtilizationOfUnsecuredLines",
    "age":                                  "age",
    "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio":                            "DebtRatio",
    "MonthlyIncome":                        "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans":      "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate":              "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines":         "NumberRealEstateLoansOrLines",
    "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents":                   "NumberOfDependents",
}
COLUMN_TO_FIELD = {col: field for field, col in FIELD_TO_COLUMN.items()}

# ─────────────────────────────────────────────
# 1. LOAD MODEL AT STARTUP
# ─────────────────────────────────────────────
mlflow.set_tracking_uri(MLRUNS_URI)
mlflow.set_registry_uri(MLRUNS_URI)

print("Loading model from MLflow registry...")
model = mlflow.sklearn.load_model(CHAMPION_URI)
print("Model loaded successfully")

FEATURE_COLUMNS = list(model.feature_names_in_)
# The pipeline's median imputer stores the training-set median of every feature:
# that is the "typical applicant" the explanations compare against.
TYPICAL_VALUES = dict(zip(FEATURE_COLUMNS, model.named_steps["imputer"].statistics_))
FEATURE_IMPORTANCE = dict(zip(FEATURE_COLUMNS, model.named_steps["model"].feature_importances_))


def load_model_metadata() -> dict:
    """Champion version and experiment metrics from MLflow, for the model page."""
    meta = {"version": None, "run_id": None, "run_name": None, "experiments": []}
    try:
        client = mlflow.MlflowClient()
        champion = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
        run_name = client.get_run(champion.run_id).info.run_name
        meta.update(version=champion.version, run_id=champion.run_id, run_name=run_name)

        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME], order_by=["start_time DESC"]
        )
        # train.py may have been run several times: show the champion's own run,
        # plus the latest run of every other model
        champion_run = runs[runs["run_id"] == champion.run_id]
        others = runs[runs["tags.mlflow.runName"] != run_name].drop_duplicates(
            subset="tags.mlflow.runName", keep="first"
        )
        metric = lambda run, key: None if pd.isna(run.get(key)) else float(run[key])
        for _, run in pd.concat([champion_run, others]).iterrows():
            meta["experiments"].append({
                "name":        run["tags.mlflow.runName"],
                "test_auc":    metric(run, "metrics.test_auc"),
                "pr_auc":      metric(run, "metrics.pr_auc"),
                "cv_auc":      metric(run, "metrics.cv_auc_mean"),
                "f1_weighted": metric(run, "metrics.f1_weighted"),
                "is_champion": run["run_id"] == champion.run_id,
            })
        meta["experiments"].sort(key=lambda e: e["pr_auc"] or 0, reverse=True)
    except Exception as e:  # the model page degrades; scoring still works
        print(f"Could not read MLflow metadata: {e}")
    return meta


MODEL_METADATA = load_model_metadata()

# ─────────────────────────────────────────────
# 2. FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts probability of loan default using a GradientBoosting model tracked via MLflow.",
    version="1.1.0"
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ─────────────────────────────────────────────
# 3. REQUEST & RESPONSE SCHEMAS
# ─────────────────────────────────────────────
class ApplicantData(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0, le=1,
        example=0.1,
        description="Total balance on credit cards / credit limits (0 to 1)")
    age: int = Field(..., ge=18, le=100,
        example=45,
        description="Age of the applicant in years")
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(..., ge=0,
        example=0,
        description="Number of times 30-59 days past due in last 2 years")
    DebtRatio: float = Field(..., ge=0,
        example=0.2,
        description="Monthly debt payments / monthly gross income")
    MonthlyIncome: float = Field(..., ge=0,
        example=8000,
        description="Monthly income in USD")
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0,
        example=6,
        description="Number of open loans and lines of credit")
    NumberOfTimes90DaysLate: int = Field(..., ge=0,
        example=0,
        description="Number of times 90+ days past due")
    NumberRealEstateLoansOrLines: int = Field(..., ge=0,
        example=1,
        description="Number of mortgage and real estate loans")
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(..., ge=0,
        example=0,
        description="Number of times 60-89 days past due in last 2 years")
    NumberOfDependents: int = Field(..., ge=0,
        example=2,
        description="Number of dependents in family")

class PredictionResponse(BaseModel):
    default_probability: float
    risk_category: str
    approve_loan: bool
    model_version: str = MODEL_LABEL

class Driver(BaseModel):
    feature: str = Field(description="API field name")
    value: float = Field(description="The applicant's value")
    typical_value: float = Field(description="Training-set median for this feature")
    impact: float = Field(description="Default probability minus the probability with this "
                                      "feature set to its typical value (positive = raises risk)")

class ExplanationResponse(PredictionResponse):
    typical_applicant_probability: float
    drivers: list[Driver]

# ─────────────────────────────────────────────
# 4. SCORING HELPERS
# ─────────────────────────────────────────────
def to_row(applicant: ApplicantData) -> dict:
    """Applicant -> {training column name: value}, in the model's column order."""
    data = applicant.model_dump()
    return {col: data[COLUMN_TO_FIELD[col]] for col in FEATURE_COLUMNS}

def classify(proba: float) -> PredictionResponse:
    if proba < LOW_RISK_MAX:
        risk = "LOW"
    elif proba < APPROVE_MAX:
        risk = "MEDIUM"
    else:
        risk = "HIGH"
    return PredictionResponse(
        default_probability=round(float(proba), 4),
        risk_category=risk,
        approve_loan=proba < APPROVE_MAX
    )

# ─────────────────────────────────────────────
# 5. ENDPOINTS
# ─────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantData):
    try:
        proba = model.predict_proba(pd.DataFrame([to_row(applicant)]))[0][1]
        return classify(proba)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain", response_model=ExplanationResponse)
def explain(applicant: ApplicantData):
    """
    Prediction plus the factors behind it. Each driver's impact is how much the
    default probability changes when that one feature is swapped for the typical
    (median) applicant's value, with everything else held fixed.
    """
    try:
        row = to_row(applicant)
        rows = [row]
        for col in FEATURE_COLUMNS:
            rows.append({**row, col: TYPICAL_VALUES[col]})
        rows.append(dict(TYPICAL_VALUES))

        probas = model.predict_proba(pd.DataFrame(rows, columns=FEATURE_COLUMNS))[:, 1]
        proba, swapped, typical = probas[0], probas[1:-1], probas[-1]

        drivers = [
            Driver(
                feature=COLUMN_TO_FIELD[col],
                value=float(row[col]),
                typical_value=float(TYPICAL_VALUES[col]),
                impact=round(float(proba - p), 4),
            )
            for col, p in zip(FEATURE_COLUMNS, swapped)
        ]
        drivers.sort(key=lambda d: abs(d.impact), reverse=True)

        return ExplanationResponse(
            **classify(proba).model_dump(),
            typical_applicant_probability=round(float(typical), 4),
            drivers=drivers,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model": {
            "name":     REGISTERED_MODEL,
            "alias":    CHAMPION_ALIAS,
            "label":    MODEL_LABEL,
            "version":  MODEL_METADATA["version"],
            "run_id":   MODEL_METADATA["run_id"],
            "run_name": MODEL_METADATA["run_name"],
        },
        "thresholds": {"low_risk_max": LOW_RISK_MAX, "approve_max": APPROVE_MAX},
        "portfolio_default_rate": PORTFOLIO_DEFAULT_RATE,
        "features": [
            {
                "feature":       COLUMN_TO_FIELD[col],
                "typical_value": float(TYPICAL_VALUES[col]),
                "importance":    round(float(FEATURE_IMPORTANCE[col]), 4),
            }
            for col in FEATURE_COLUMNS
        ],
        "experiments": MODEL_METADATA["experiments"],
    }

# ─────────────────────────────────────────────
# 6. RUN SERVER
# ─────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
