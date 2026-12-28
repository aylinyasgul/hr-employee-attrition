"""Streamlit UI for the Employee Attrition Prediction model.

Deployable on Streamlit Community Cloud straight from this repo. The app is
self-contained: it trains the XGBoost model at startup from the committed,
pre-processed training data (data/processed/train.csv) and reuses the
committed StandardScaler so that a new employee record is transformed with the
exact same pipeline as Stage 02 of the project.

Entry point for Streamlit Cloud: streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import yaml
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "processed"


@st.cache_resource(show_spinner=False)
def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


CONFIG = load_config()
THRESHOLD_LOW = CONFIG["risk_thresholds"]["low"]     # < 0.35  -> Low
THRESHOLD_HIGH = CONFIG["risk_thresholds"]["high"]   # >= 0.60 -> High
MODEL_VERSION = CONFIG["api"]["model_version"]


# ---------------------------------------------------------------------------
# Artifacts: scaler, feature columns, and the model (trained on startup)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training model…")
def load_artifacts():
    scaler = joblib.load(DATA_DIR / "scaler.joblib")
    cols_to_scale = joblib.load(DATA_DIR / "cols_to_scale.joblib")
    feature_columns = [
        line.strip()
        for line in (DATA_DIR / "feature_columns.txt").read_text().splitlines()
        if line.strip()
    ]

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    X_train = train_df[feature_columns]
    y_train = train_df["Attrition"]

    params = {
        "n_estimators": CONFIG["model"]["n_estimators"],
        "max_depth": CONFIG["model"]["max_depth"],
        "learning_rate": CONFIG["model"]["learning_rate"],
        "scale_pos_weight": CONFIG["model"]["scale_pos_weight"],
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": CONFIG["model"]["random_state"],
        "eval_metric": "logloss",
        "verbosity": 0,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    return model, scaler, cols_to_scale, feature_columns


MODEL, SCALER, COLS_TO_SCALE, FEATURE_COLUMNS = load_artifacts()


# ---------------------------------------------------------------------------
# One-hot maps — must mirror Stage 02 exactly
# ---------------------------------------------------------------------------
OHE_MAPS = {
    "BusinessTravel": ["Non-Travel", "Travel_Frequently", "Travel_Rarely"],
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "EducationField": [
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree",
    ],
    "JobRole": [
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ],
    "MaritalStatus": ["Divorced", "Married", "Single"],
}


def preprocess(record: dict) -> pd.DataFrame:
    """Turn a raw employee record into the scaled 53-column model input."""
    d = dict(record)

    d["OverTime"] = 1 if d["OverTime"] == "Yes" else 0
    d["Gender"] = 1 if d["Gender"] == "Male" else 0

    # Engineered features (Stage 02)
    d["PromotionStagnationRatio"] = d["YearsSinceLastPromotion"] / max(
        1, d["YearsAtCompany"]
    )
    d["WorkloadPayPressure"] = d["OverTime"] * d["MonthlyIncome"]
    d["AverageSatisfaction"] = float(
        np.mean(
            [
                d["JobSatisfaction"],
                d["EnvironmentSatisfaction"],
                d["RelationshipSatisfaction"],
                d["WorkLifeBalance"],
            ]
        )
    )
    years = d["YearsAtCompany"]
    d["TenureBucket"] = 0 if years <= 2 else (1 if years <= 7 else 2)

    # One-hot encode the categoricals
    for col, categories in OHE_MAPS.items():
        value = d.pop(col)
        for cat in categories:
            d[f"{col}_{cat}"] = 1 if value == cat else 0

    row = {col: d.get(col, 0) for col in FEATURE_COLUMNS}
    frame = pd.DataFrame([row])[FEATURE_COLUMNS]

    # Scale the numeric/engineered columns with the fitted StandardScaler
    frame[COLS_TO_SCALE] = SCALER.transform(frame[COLS_TO_SCALE])
    return frame


def risk_tier(probability: float) -> str:
    if probability >= THRESHOLD_HIGH:
        return "High"
    if probability >= THRESHOLD_LOW:
        return "Medium"
    return "Low"


RISK_COLOR = {"Low": "#2F7D5B", "Medium": "#A86A0C", "High": "#B5383B"}
RISK_ADVICE = {
    "Low": "No action needed based on this profile.",
    "Medium": "Worth watching. Check in on engagement and satisfaction.",
    "High": "Worth a retention conversation about pay, workload and career path.",
}

# Several model columns can describe one input, so their effects are added together.
FACTOR_NAMES = {
    "WorkloadPayPressure": "OverTime",
    "PromotionStagnationRatio": "YearsSinceLastPromotion",
    "TenureBucket": "YearsAtCompany",
    "AverageSatisfaction": "Average satisfaction",
}


def factor_of(column: str) -> str:
    """The form field a model column comes from."""
    for field in OHE_MAPS:
        if column.startswith(f"{field}_"):
            return field
    return FACTOR_NAMES.get(column, column)


def explain(features: pd.DataFrame) -> pd.Series:
    """How much each input raises (+) or lowers (-) the score, in log-odds."""
    contributions = MODEL.get_booster().predict(
        xgb.DMatrix(features), pred_contribs=True
    )[0][:-1]  # the last value is the model's baseline
    return pd.Series(contributions, index=features.columns).groupby(factor_of).sum()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📋", layout="wide")

# ---------------------------------------------------------------------------
# Form state: defaults plus three worked examples
#
# The example profiles are not illustrative labels: each one was run through
# this exact model and preprocessing pipeline, and the tier named in the button
# is the tier the model actually returns for it.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "Age": 35, "BusinessTravel": "Travel_Rarely", "DailyRate": 800,
    "Department": "Sales", "DistanceFromHome": 5, "Education": 3,
    "EducationField": "Life Sciences", "EnvironmentSatisfaction": 3,
    "Gender": "Male", "HourlyRate": 60, "JobInvolvement": 3, "JobLevel": 1,
    "JobRole": "Sales Executive", "JobSatisfaction": 3,
    "MaritalStatus": "Single", "MonthlyIncome": 5000, "MonthlyRate": 15000,
    "NumCompaniesWorked": 2, "OverTime": "No", "PercentSalaryHike": 13,
    "PerformanceRating": 3, "RelationshipSatisfaction": 3,
    "StockOptionLevel": 0, "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 2, "WorkLifeBalance": 3, "YearsAtCompany": 5,
    "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3,
}
FIELDS = list(DEFAULTS)

PRESETS = {
    "high": dict(
        DEFAULTS, Age=24, BusinessTravel="Travel_Frequently", Department="Sales",
        JobRole="Sales Representative", MaritalStatus="Single", OverTime="Yes",
        MonthlyIncome=2200, DailyRate=400, HourlyRate=40, MonthlyRate=8000,
        JobLevel=1, StockOptionLevel=0, TotalWorkingYears=2, YearsAtCompany=1,
        YearsInCurrentRole=1, YearsSinceLastPromotion=0, YearsWithCurrManager=1,
        JobSatisfaction=1, EnvironmentSatisfaction=1, RelationshipSatisfaction=2,
        WorkLifeBalance=1, JobInvolvement=1, DistanceFromHome=22,
        EducationField="Marketing", Education=2, NumCompaniesWorked=4,
        TrainingTimesLastYear=0, PercentSalaryHike=11,
    ),
    "medium": dict(
        DEFAULTS, Age=30, MonthlyIncome=3500, JobSatisfaction=2,
        EnvironmentSatisfaction=2, WorkLifeBalance=2, TotalWorkingYears=6,
        YearsAtCompany=4, YearsInCurrentRole=2, YearsSinceLastPromotion=2,
        YearsWithCurrManager=2,
    ),
    "low": dict(
        DEFAULTS, Age=45, BusinessTravel="Non-Travel",
        Department="Research & Development", JobRole="Research Director",
        MaritalStatus="Married", OverTime="No", MonthlyIncome=17000,
        DailyRate=1300, HourlyRate=90, MonthlyRate=24000, JobLevel=5,
        StockOptionLevel=2, TotalWorkingYears=22, YearsAtCompany=14,
        YearsInCurrentRole=9, YearsSinceLastPromotion=1, YearsWithCurrManager=9,
        JobSatisfaction=4, EnvironmentSatisfaction=4, RelationshipSatisfaction=4,
        WorkLifeBalance=3, JobInvolvement=4, DistanceFromHome=3,
        EducationField="Life Sciences", Education=4, NumCompaniesWorked=1,
        TrainingTimesLastYear=3, PercentSalaryHike=15,
    ),
}

for _field, _value in DEFAULTS.items():
    st.session_state.setdefault(f"f_{_field}", _value)


def apply_preset(name: str) -> None:
    """Load an example profile into the form."""
    for field, value in PRESETS[name].items():
        st.session_state[f"f_{field}"] = value


LABELS = {
    "Age": "Age", "BusinessTravel": "Business travel", "DailyRate": "Daily rate",
    "Department": "Department", "DistanceFromHome": "Distance from home",
    "Education": "Education level", "EducationField": "Education field",
    "EnvironmentSatisfaction": "Satisfaction with environment", "Gender": "Gender",
    "HourlyRate": "Hourly rate", "JobInvolvement": "Job involvement",
    "JobLevel": "Job level", "JobRole": "Job role",
    "JobSatisfaction": "Satisfaction with job", "MaritalStatus": "Marital status",
    "MonthlyIncome": "Monthly income", "MonthlyRate": "Monthly rate",
    "NumCompaniesWorked": "Previous employers", "OverTime": "Works overtime",
    "PercentSalaryHike": "Last raise (%)", "PerformanceRating": "Performance rating",
    "RelationshipSatisfaction": "Satisfaction with relationships",
    "StockOptionLevel": "Stock option level", "TotalWorkingYears": "Total working years",
    "TrainingTimesLastYear": "Trainings last year", "WorkLifeBalance": "Work-life balance",
    "YearsAtCompany": "Years at company", "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since promotion",
    "YearsWithCurrManager": "Years with manager",
}
TRAVEL = {"Non-Travel": "None", "Travel_Rarely": "Rarely", "Travel_Frequently": "Frequently"}


def show_value(factor: str, record: dict) -> str:
    """A factor with the value that was entered, e.g. 'Works overtime: Yes'."""
    if factor not in record:
        return factor
    value = TRAVEL.get(record[factor], record[factor])
    return f"{LABELS[factor]}: {value:,}" if isinstance(value, int) else f"{LABELS[factor]}: {value}"


st.html("""
<style>
.block-container { max-width: 1180px; padding-top: 3.5rem; }
.verdict { font-size: 2.6rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; margin: 1.2rem 0 0; }
.verdict-detail { font-size: 1.1rem; margin: .35rem 0 0; }
.scale { position: relative; margin: 2.6rem 0 1.9rem; }
.scale-track { display: flex; gap: 3px; height: 14px; }
.scale-track span:first-child { border-radius: 7px 0 0 7px; }
.scale-track span:last-child { border-radius: 0 7px 7px 0; }
.scale-pin { position: absolute; top: -9px; width: 4px; height: 32px; margin-left: -2px;
             border-radius: 2px; background: #1B2733; box-shadow: 0 0 0 3px #fff; }
.scale-label { position: absolute; top: 24px; font-size: .85rem; color: #4A5866; }
</style>
""")


def risk_scale(probability: float) -> str:
    """The probability marked on a 0-100% strip split into the three tiers."""
    low, high = THRESHOLD_LOW * 100, THRESHOLD_HIGH * 100
    return f"""
<div class="scale" role="img" aria-label="{probability:.1%} on a scale from 0 to 100%">
  <div class="scale-track">
    <span style="flex:{low};background:{RISK_COLOR['Low']}"></span>
    <span style="flex:{high - low};background:{RISK_COLOR['Medium']}"></span>
    <span style="flex:{100 - high};background:{RISK_COLOR['High']}"></span>
  </div>
  <div class="scale-pin" style="left:{min(max(probability * 100, 0.5), 99.5):.1f}%"></div>
  <span class="scale-label" style="left:0">Low</span>
  <span class="scale-label" style="left:{low}%">Medium {low:.0f}%+</span>
  <span class="scale-label" style="left:{high}%">High {high:.0f}%+</span>
</div>"""


def factor_chart(effects: pd.Series, record: dict) -> alt.Chart:
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(7)
    data = pd.DataFrame({
        "factor": [show_value(f, record) for f in top.index],
        "effect": top.to_numpy(),
        "direction": np.where(top > 0, "Raises risk", "Lowers risk"),
    })
    return (
        alt.Chart(data)
        .mark_bar(size=16, cornerRadius=2)
        .encode(
            y=alt.Y("factor:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=260, labelFontSize=14, labelColor="#1B2733", ticks=False,
                                  domain=False, labelPadding=10)),
            x=alt.X("effect:Q", title=None, axis=alt.Axis(labels=False, ticks=False,
                    domain=False, grid=False)),
            color=alt.Color("direction:N", title=None,
                            scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                            range=[RISK_COLOR["High"], "#2C5282"]),
                            legend=alt.Legend(orient="top", labelFontSize=14, labelColor="#1B2733")),
            tooltip=[alt.Tooltip("factor:N", title="Input"),
                     alt.Tooltip("direction:N", title="Effect")],
        )
        .properties(height=270)
    )


st.title("Will this employee leave?")
st.markdown(
    "An XGBoost model estimates the risk from 30 details about a person. "
    "Load an example, then change any detail to see the estimate move."
)

buttons = st.columns([1, 1, 1, 2])
buttons[0].button("High-risk example", width="stretch", on_click=apply_preset, args=("high",),
                  help="Junior sales rep, overtime, low pay, low satisfaction")
buttons[1].button("Medium-risk example", width="stretch", on_click=apply_preset, args=("medium",),
                  help="Four years in, with below-average pay and satisfaction")
buttons[2].button("Low-risk example", width="stretch", on_click=apply_preset, args=("low",),
                  help="Senior research director, long tenure, high satisfaction")

result, inputs = st.columns([6, 5], gap="large")

with inputs:
    st.subheader("Employee details")
    job, tenure, satisfaction, personal = st.tabs(
        ["Job and pay", "Tenure", "Satisfaction", "Personal"]
    )

    with job:
        left, right = st.columns(2)
        with left:
            st.radio(LABELS["OverTime"], ["No", "Yes"], horizontal=True, key="f_OverTime")
            st.number_input(LABELS["MonthlyIncome"], 1000, 25000, step=100, key="f_MonthlyIncome")
            st.selectbox(LABELS["Department"],
                         ["Sales", "Research & Development", "Human Resources"], key="f_Department")
            st.slider(LABELS["JobLevel"], 1, 5, key="f_JobLevel")
            st.slider(LABELS["PercentSalaryHike"], 0, 30, key="f_PercentSalaryHike")
        with right:
            st.selectbox(LABELS["BusinessTravel"], list(TRAVEL), format_func=TRAVEL.get,
                         key="f_BusinessTravel")
            st.selectbox(LABELS["JobRole"], OHE_MAPS["JobRole"], key="f_JobRole")
            st.number_input(LABELS["DailyRate"], 0, 1500, step=10, key="f_DailyRate")
            st.slider(LABELS["StockOptionLevel"], 0, 3, key="f_StockOptionLevel")
            st.number_input(LABELS["HourlyRate"], 0, 120, step=1, key="f_HourlyRate")
        st.number_input(LABELS["MonthlyRate"], 0, 30000, step=100, key="f_MonthlyRate")

    with tenure:
        st.slider(LABELS["YearsAtCompany"], 0, 40, key="f_YearsAtCompany")
        st.slider(LABELS["YearsInCurrentRole"], 0, 20, key="f_YearsInCurrentRole")
        st.slider(LABELS["YearsSinceLastPromotion"], 0, 15, key="f_YearsSinceLastPromotion")
        st.slider(LABELS["YearsWithCurrManager"], 0, 20, key="f_YearsWithCurrManager")
        st.slider(LABELS["TotalWorkingYears"], 0, 40, key="f_TotalWorkingYears")
        st.slider(LABELS["NumCompaniesWorked"], 0, 10, key="f_NumCompaniesWorked")
        st.slider(LABELS["TrainingTimesLastYear"], 0, 6, key="f_TrainingTimesLastYear")

    with satisfaction:
        st.caption("Each is rated from 1 (low) to 4 (high).")
        for field in ("JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                      "WorkLifeBalance", "JobInvolvement", "PerformanceRating"):
            st.slider(LABELS[field], 1, 4, key=f"f_{field}")

    with personal:
        st.slider(LABELS["Age"], 18, 65, key="f_Age")
        st.slider(LABELS["DistanceFromHome"], 0, 30, key="f_DistanceFromHome")
        st.selectbox(LABELS["MaritalStatus"], ["Single", "Married", "Divorced"],
                     key="f_MaritalStatus")
        st.selectbox(LABELS["Gender"], ["Male", "Female"], key="f_Gender")
        st.selectbox(LABELS["EducationField"], OHE_MAPS["EducationField"], key="f_EducationField")
        st.slider(LABELS["Education"], 1, 5, key="f_Education")

record = {field: st.session_state[f"f_{field}"] for field in FIELDS}
features = preprocess(record)
probability = float(MODEL.predict_proba(features)[0, 1])
tier = risk_tier(probability)

with result:
    st.html(f"""
<p class="verdict" style="color:{RISK_COLOR[tier]}">{tier} risk, {probability:.1%}</p>
<p class="verdict-detail">{RISK_ADVICE[tier]}</p>
{risk_scale(probability)}""")

    st.subheader("What drives this estimate")
    st.altair_chart(factor_chart(explain(features), record), width="stretch")

    st.markdown(
        "**Use with care.** On the test set the model finds only 36% of the people who "
        "actually left. Use it to spot patterns across groups, not to make decisions about a person."
    )

st.divider()
with st.expander("The 53 values the model receives"):
    st.dataframe(features.T.rename(columns={0: "Scaled value"}))
st.caption(
    f"Group project at IE University, trained on IBM's synthetic HR dataset. Model version {MODEL_VERSION}. "
    "[Code and method on GitHub](https://github.com/aylinyasgul/hr-employee-attrition)"
)
