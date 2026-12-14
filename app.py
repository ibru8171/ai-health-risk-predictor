"""Streamlit app: cardiometabolic risk screening with explainable AI."""
import pandas as pd
import streamlit as st

from healthrisk import FEATURES, clinical_flags, generate_patients, risk_band, train_model
from healthrisk.advisor import build_summary
from healthrisk.llm import llm_available

st.set_page_config(page_title="AI Health Risk Predictor", page_icon="🩺", layout="wide")


@st.cache_resource
def get_model():
    return train_model()


model = get_model()

st.title("🩺 AI Health Risk Predictor")
st.caption(
    "Screens patients for cardiometabolic risk (diabetes / heart disease) and explains why. "
    "Decision support only - not a diagnosis."
)
with st.sidebar:
    st.subheader("Model")
    st.write(f"ROC-AUC: **{model.metrics['roc_auc']}**  ·  Accuracy: **{model.metrics['accuracy']}**")
    st.write("Claude summaries: " + ("✅ on" if llm_available() else "⚪ off (rule-based)"))
    st.caption("Trained on synthetic data. Retrain on your own de-identified data before real use.")

single, batch = st.tabs(["Single patient", "Batch screening (CSV)"])

with single:
    c1, c2, c3 = st.columns(3)
    patient = {
        "age": c1.number_input("Age", 18, 100, 52),
        "bmi": c1.number_input("BMI", 15.0, 60.0, 29.5, step=0.1),
        "systolic_bp": c1.number_input("Systolic BP (mmHg)", 80, 220, 138),
        "fasting_glucose": c2.number_input("Fasting glucose (mg/dL)", 50, 400, 112),
        "cholesterol": c2.number_input("Total cholesterol (mg/dL)", 100, 400, 215),
        "activity_hours_per_week": c2.number_input("Activity (hours/week)", 0.0, 30.0, 1.5, step=0.5),
        "smoker": int(c3.checkbox("Current smoker")),
        "family_history": int(c3.checkbox("Family history of diabetes/heart disease", value=True)),
    }
    if st.button("Assess risk", type="primary"):
        probability = model.predict_risk(patient)
        band = risk_band(probability)
        contributions = model.explain(patient)
        flags = clinical_flags(patient)

        m1, m2 = st.columns(2)
        m1.metric("Estimated risk", f"{probability:.0%}")
        m2.metric("Risk band", band)

        left, right = st.columns(2)
        with left:
            st.subheader("What drives this estimate")
            chart = pd.DataFrame(contributions, columns=["Factor", "Contribution"]).set_index("Factor")
            st.bar_chart(chart)
            st.subheader("Guideline flags")
            for flag in flags or ["No measurement crosses a guideline threshold."]:
                st.write(f"- {flag}")
        with right:
            with st.spinner("Writing summary..."):
                summary, source = build_summary(patient, probability, band, contributions, flags)
            st.subheader(f"Summary ({source})")
            st.markdown(summary)

with batch:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{f}`" for f in FEATURES))
    sample = generate_patients(n=20, seed=7).drop(columns="high_risk")
    st.download_button("Download a sample CSV", sample.to_csv(index=False), "sample_patients.csv")
    upload = st.file_uploader("Patient CSV", type="csv")
    if upload is not None:
        frame = pd.read_csv(upload)
        try:
            frame["risk"] = model.predict_risk(frame).round(3)
        except ValueError as exc:
            st.error(str(exc))
        else:
            frame["risk_band"] = frame["risk"].map(risk_band)
            frame = frame.sort_values("risk", ascending=False)
            st.write(frame["risk_band"].value_counts().rename("patients"))
            st.dataframe(frame, width="stretch")
            st.download_button("Download results", frame.to_csv(index=False), "risk_results.csv")
