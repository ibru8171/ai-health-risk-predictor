"""Synthetic patient data for training and demos.

No real patient data is used anywhere in this project. The generator encodes
well-known associations (age, BMI, blood pressure, glucose, smoking and
inactivity raise cardiometabolic risk) so the model learns realistic patterns.
Replace ``generate_patients`` with your own de-identified dataset for real use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "bmi",
    "systolic_bp",
    "fasting_glucose",
    "cholesterol",
    "smoker",
    "activity_hours_per_week",
    "family_history",
]

FEATURE_LABELS = {
    "age": "Age (years)",
    "bmi": "Body mass index",
    "systolic_bp": "Systolic blood pressure (mmHg)",
    "fasting_glucose": "Fasting glucose (mg/dL)",
    "cholesterol": "Total cholesterol (mg/dL)",
    "smoker": "Current smoker",
    "activity_hours_per_week": "Physical activity (hours/week)",
    "family_history": "Family history of diabetes/heart disease",
}

TARGET = "high_risk"


def generate_patients(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Return ``n`` synthetic patients with a binary ``high_risk`` outcome."""
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 86, n)
    bmi = rng.normal(27, 5, n).clip(16, 50)
    systolic = (110 + 0.5 * (age - 20) + rng.normal(0, 14, n)).clip(85, 210)
    glucose = (85 + 0.9 * (bmi - 22) + 0.2 * (age - 20) + rng.normal(0, 18, n)).clip(60, 300)
    cholesterol = (170 + 0.6 * (age - 20) + rng.normal(0, 30, n)).clip(110, 340)
    smoker = (rng.random(n) < 0.2).astype(int)
    activity = rng.gamma(2, 1.5, n).clip(0, 20)
    family = (rng.random(n) < 0.3).astype(int)

    logit = (
        -11.5
        + 0.045 * age
        + 0.09 * bmi
        + 0.018 * systolic
        + 0.022 * glucose
        + 0.006 * cholesterol
        + 0.7 * smoker
        - 0.12 * activity
        + 0.8 * family
    )
    outcome = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "bmi": bmi.round(1),
            "systolic_bp": systolic.round(0),
            "fasting_glucose": glucose.round(0),
            "cholesterol": cholesterol.round(0),
            "smoker": smoker,
            "activity_hours_per_week": activity.round(1),
            "family_history": family,
            TARGET: outcome,
        }
    )
