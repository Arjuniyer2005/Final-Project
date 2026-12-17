# Final-Project
# Oregon's Self-Service Gasoline Reform: Employment Effects

## Project Overview

I used Difference-in-Differences to estimate whether Oregon's legalization of self-service gasoline in August 2023 affected gas-station employment.

## Reproducibility

The repository contains:

- `Final_project.ipynb` — Econometric analysis and robustness checks.
- `src/` — Reusable Python analysis module.
- `app.py` — Interactive Streamlit dashboard.
- `results.json` — Regression estimates and uncertainty.
- `requirements.txt` — Required dependencies.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook to reproduce the analysis and generate `results.json`.

Launch the dashboard:

```bash
streamlit run app.py
```

## Streamlit Dashboard

[Interactive Dashboard](https://final-project-xers6fset2md5kwnnpdsir.streamlit.app/)

The dashboard allows users to change assumptions about employment effects and view updated counterfactual estimates and uncertainty intervals.

## Video Presentation

[Watch the Five-Minute Recommendation Brief](https://youtu.be/IRAk7s9A6Yg?utm_source=chatgpt.com)

## Adversarial Q&A

Peer questions and my responses are documented in the [GitHub Issues tab](../../issues).
