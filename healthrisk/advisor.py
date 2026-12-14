"""Turns the model output into a plain-language summary for patient and clinician."""
from __future__ import annotations

from .data import FEATURE_LABELS
from .llm import generate_text

SYSTEM_PROMPT = """You are a clinical decision-support assistant in a preventive-care clinic.
You receive a patient's measurements, a machine-learning risk estimate and guideline flags.
Write a short, plain-language summary with three sections:
1. "What the numbers mean" - 2-3 sentences.
2. "Biggest drivers" - the factors pushing risk up or down.
3. "Suggested next steps" - practical lifestyle steps and which tests or follow-up to discuss with a doctor.
Be accurate and calm. Do not diagnose, do not prescribe medicines or doses, and remind the reader
that a licensed clinician must confirm any decision. Keep it under 250 words. Use Markdown."""

_ADVICE = {
    "Body mass index": "Aim for gradual weight reduction (5-10% of body weight) through diet and activity.",
    "Systolic blood pressure (mmHg)": "Recheck blood pressure, reduce salt intake and discuss hypertension management.",
    "Fasting glucose (mg/dL)": "Ask about an HbA1c test and limit refined sugar and carbohydrates.",
    "Total cholesterol (mg/dL)": "Request a full lipid panel and favor fiber-rich, low saturated-fat foods.",
    "Current smoker": "Stopping smoking is the single biggest modifiable step; ask about cessation support.",
    "Physical activity (hours/week)": "Build up to at least 150 minutes of moderate activity per week.",
}


def _rule_based(patient: dict, probability: float, band: str,
                contributions: list[tuple[str, float]], flags: list[str]) -> str:
    raisers = [name for name, value in contributions if value > 0.1][:3]
    lowerers = [name for name, value in contributions if value < -0.1][:2]
    lines = [
        "### What the numbers mean",
        f"The estimated risk is **{probability:.0%} ({band})** compared with the training population.",
        "",
        "### Biggest drivers",
    ]
    lines += [f"- Raises risk: {name}" for name in raisers] or ["- No single factor stands out."]
    lines += [f"- Lowers risk: {name}" for name in lowerers]
    lines += ["", "### Suggested next steps"]
    steps = [_ADVICE[name] for name in raisers if name in _ADVICE]
    if flags:
        steps.append("Review the flagged measurements above with a clinician.")
    steps.append("Repeat the screening in 6-12 months, or sooner if symptoms appear.")
    lines += [f"- {step}" for step in steps]
    lines += ["", "_Decision support only. A licensed clinician must confirm any diagnosis or treatment._"]
    return "\n".join(lines)


def build_summary(patient: dict, probability: float, band: str,
                  contributions: list[tuple[str, float]], flags: list[str]) -> tuple[str, str]:
    """Return (markdown_summary, source) where source is 'Claude' or 'Rule-based'."""
    measurements = "\n".join(
        f"- {FEATURE_LABELS[key]}: {value}" for key, value in patient.items() if key in FEATURE_LABELS
    )
    drivers = "\n".join(f"- {name}: {value:+.2f}" for name, value in contributions)
    prompt = (
        f"Patient measurements:\n{measurements}\n\n"
        f"Model risk estimate: {probability:.0%} ({band} band)\n\n"
        f"Contribution of each factor to the log-odds (+ raises risk, - lowers risk):\n{drivers}\n\n"
        f"Guideline flags:\n" + ("\n".join(f"- {f}" for f in flags) or "- none")
    )
    text = generate_text(SYSTEM_PROMPT, prompt, max_tokens=4000)
    if text:
        return text, "Claude"
    return _rule_based(patient, probability, band, contributions, flags), "Rule-based"
