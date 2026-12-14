"""Explainable risk model: scikit-learn logistic regression on vitals and lifestyle."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURE_LABELS, FEATURES, TARGET, generate_patients


@dataclass
class RiskModel:
    pipeline: Pipeline
    metrics: dict = field(default_factory=dict)

    def _frame(self, patients: pd.DataFrame | dict) -> pd.DataFrame:
        frame = pd.DataFrame([patients]) if isinstance(patients, dict) else patients
        missing = [f for f in FEATURES if f not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        return frame[FEATURES].astype(float)

    def predict_risk(self, patients: pd.DataFrame | dict) -> np.ndarray | float:
        """Probability of high cardiometabolic risk (one value per patient)."""
        proba = self.pipeline.predict_proba(self._frame(patients))[:, 1]
        return float(proba[0]) if isinstance(patients, dict) else proba

    def explain(self, patient: dict) -> list[tuple[str, float]]:
        """Per-feature contribution to the log-odds, largest first.

        Contribution = coefficient x standardized value, i.e. how far this
        patient's value pushes the risk up (+) or down (-) compared with an
        average patient.
        """
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        scaled = scaler.transform(self._frame(patient))[0]
        contributions = clf.coef_[0] * scaled
        ranked = sorted(zip(FEATURES, contributions), key=lambda x: abs(x[1]), reverse=True)
        return [(FEATURE_LABELS[name], float(value)) for name, value in ranked]


def train_model(data: Optional[pd.DataFrame] = None, seed: int = 42) -> RiskModel:
    data = generate_patients(seed=seed) if data is None else data
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=seed, stratify=data[TARGET]
    )
    pipeline = Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    )
    pipeline.fit(x_train, y_train)
    proba = pipeline.predict_proba(x_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "accuracy": round(float(accuracy_score(y_test, proba >= 0.5)), 3),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }
    return RiskModel(pipeline=pipeline, metrics=metrics)


def risk_band(probability: float) -> str:
    if probability < 0.15:
        return "Low"
    if probability < 0.35:
        return "Moderate"
    return "High"


def clinical_flags(patient: dict) -> list[str]:
    """Guideline-style threshold checks that do not depend on the ML model."""
    flags = []
    bp = patient["systolic_bp"]
    if bp >= 140:
        flags.append(f"Systolic BP {bp:.0f} mmHg is in the stage 2 hypertension range (>=140).")
    elif bp >= 130:
        flags.append(f"Systolic BP {bp:.0f} mmHg is in the stage 1 hypertension range (130-139).")
    glucose = patient["fasting_glucose"]
    if glucose >= 126:
        flags.append(f"Fasting glucose {glucose:.0f} mg/dL is in the diabetes range (>=126).")
    elif glucose >= 100:
        flags.append(f"Fasting glucose {glucose:.0f} mg/dL is in the prediabetes range (100-125).")
    bmi = patient["bmi"]
    if bmi >= 30:
        flags.append(f"BMI {bmi:.1f} is in the obesity range (>=30).")
    elif bmi >= 25:
        flags.append(f"BMI {bmi:.1f} is in the overweight range (25-29.9).")
    if patient["cholesterol"] >= 240:
        flags.append(f"Total cholesterol {patient['cholesterol']:.0f} mg/dL is high (>=240).")
    if patient["smoker"]:
        flags.append("Current smoker.")
    if patient["activity_hours_per_week"] < 2.5:
        flags.append("Physical activity is below the recommended 150 minutes per week.")
    return flags
