# 🩺 AI Health Risk Predictor

> Explainable cardiometabolic risk screening (diabetes / heart disease) for clinics, health camps and corporate wellness programs.

[![tests](https://github.com/ibru8171/ai-health-risk-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/ibru8171/ai-health-risk-predictor/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Claude](https://img.shields.io/badge/LLM-Claude-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![🩺 AI Health Risk Predictor screenshot](docs/screenshot.png)

## The problem it solves

Preventive-care teams screen hundreds of people but have little time to work out who needs
follow-up first, and patients rarely understand what their numbers mean. This tool scores each
person's risk from routine measurements, shows **why** the score is high or low, and writes a
plain-language summary with next steps.

## Features

- **Risk score** from 8 routine inputs (age, BMI, blood pressure, fasting glucose, cholesterol,
  smoking, physical activity, family history).
- **Explainability**: per-factor contribution chart showing which inputs push the risk up or down.
- **Guideline flags** that do not depend on the ML model (hypertension, prediabetes/diabetes range, obesity, high cholesterol, inactivity).
- **Batch screening**: upload a CSV of patients, get a risk-ranked list to download.
- **AI summary** (Claude) for patient and clinician, or a rule-based summary when offline.

## How it works

```
inputs ──► StandardScaler ──► Logistic Regression ──► risk % + band (Low / Moderate / High)
   │                               │
   │                               └─► coefficient x standardized value = per-factor contribution
   └─► guideline threshold checks ──► flags
risk + contributions + flags ──► Claude (or rules) ──► plain-language summary
```

Logistic regression was chosen deliberately: it is fast, well calibrated and fully explainable,
which matters more than a small accuracy gain in a clinical setting. ROC-AUC on held-out synthetic data is about 0.81.

## Quick start

```bash
git clone https://github.com/ibru8171/ai-health-risk-predictor.git
cd ai-health-risk-predictor
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **It works without any API key**: the machine-learning
and rule-based parts run fully offline.

### Turn on the Claude features (optional)

With Claude enabled, the summary becomes a tailored explanation of the patient's numbers and suggested next steps.

Sign in once with the Anthropic CLI (`ant auth login`), **or** set an API key from
https://console.anthropic.com:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude model to use |
| `CLAUDE_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_OFFLINE` | unset | Set to `1` to force offline mode |

If Claude declines a request, the API retries it automatically on a fallback model (server-side
fallback). If Claude is unreachable, the app falls back to its built-in logic, so it never breaks.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
healthrisk/
  data.py       synthetic patient generator + feature definitions
  model.py      training, prediction, explanations, guideline flags
  advisor.py    Claude / rule-based summary
  llm.py        Claude helper with offline fallback
app.py          Streamlit UI
tests/          pytest suite
```

## Data, safety and limitations

- Trained on **synthetic data** generated from known risk associations; no real patient data is
  included. Retrain `train_model(your_dataframe)` on your own de-identified, validated data before any real use.
- This is a **decision-support demo, not a medical device**. It does not diagnose. A licensed clinician must confirm every decision.
- Only measurements (no names or IDs) are sent to Claude.

## License

MIT. See [LICENSE](LICENSE).
