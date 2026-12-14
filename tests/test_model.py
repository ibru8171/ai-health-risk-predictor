import os

os.environ["AI_OFFLINE"] = "1"

from healthrisk import clinical_flags, generate_patients, risk_band, train_model
from healthrisk.advisor import build_summary

PATIENT = {"age": 60, "bmi": 32.0, "systolic_bp": 150, "fasting_glucose": 130, "cholesterol": 250,
           "smoker": 1, "activity_hours_per_week": 1.0, "family_history": 1}
HEALTHY = {"age": 25, "bmi": 22.0, "systolic_bp": 112, "fasting_glucose": 85, "cholesterol": 160,
           "smoker": 0, "activity_hours_per_week": 6.0, "family_history": 0}


def test_model_quality():
    model = train_model()
    assert model.metrics["roc_auc"] > 0.75


def test_high_risk_patient_scores_higher():
    model = train_model()
    assert model.predict_risk(PATIENT) > model.predict_risk(HEALTHY)
    assert risk_band(model.predict_risk(PATIENT)) == "High"


def test_batch_prediction_shape():
    model = train_model()
    frame = generate_patients(n=10, seed=1)
    assert len(model.predict_risk(frame)) == 10


def test_clinical_flags():
    flags = clinical_flags(PATIENT)
    assert any("diabetes range" in f for f in flags)
    assert clinical_flags(HEALTHY) == []


def test_offline_summary():
    model = train_model()
    p = model.predict_risk(PATIENT)
    text, source = build_summary(PATIENT, p, risk_band(p), model.explain(PATIENT), clinical_flags(PATIENT))
    assert source == "Rule-based"
    assert "Suggested next steps" in text
