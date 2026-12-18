# Oregon's Self-Service Gasoline Reform: Employment Effects

ECON 5200 Final Project

- **Interactive dashboard:** https://final-project-xers6fset2md5kwnnpdsir.streamlit.app/
- **Five-minute video brief:** https://youtu.be/IRAk7s9A6Yg
- **Peer Q&A (GitHub Issues):** https://github.com/Arjuniyer2005/Final-Project/issues
- **Repository:** https://github.com/Arjuniyer2005/Final-Project

## Research question

In August 2023 Oregon legalized self-service gasoline, ending its decades-long ban on drivers pumping their own fuel. **Did the reform reduce gas-station employment in Oregon, and by how much?**

## Results

| | Estimate |
|---|---|
| Baseline DiD employment effect | **−7.14%** |
| Approximate employment effect | **−799 jobs** |
| Conventional 95% confidence interval (state-clustered) | −8.10% to −6.17% |
| Pre-trend-adjusted estimate | −5.86% |
| Placebo-rank p-value (19 in-space placebos) | 0.05 |
| Sample | Oregon + 19 comparison states, January 2022 – December 2025, 960 state-month observations |

The estimate is more negative than the 3% policy threshold in every robustness specification. Oregon is the only treated state, so conventional clustered standard errors may understate uncertainty, and Oregon's employment was already trending slightly downward relative to the comparison states before the reform. The estimate should therefore be read as suggestive rather than definitively causal. See Part 4 of the notebook for the full discussion of threats to identification.

## Methodology: Difference-in-Differences

The design compares the change in Oregon's gas-station employment before and after August 2023 with the change in a group of comparison states over the same months. The comparison states' change stands in for what would have happened in Oregon without the reform (the **parallel-trends assumption**).

The baseline specification is a two-way fixed-effects regression on a state-by-month panel:

```
log(employment_st) = β · (Oregon_s × Post_t) + state_s + month_t + ε_st
```

State fixed effects absorb permanent differences between states, and month fixed effects absorb shocks common to all states. The effect is reported as 100 · (e^β − 1) percent.

- **Comparison states.** From 48 candidate states (New Jersey is excluded because it bans self-service), the 20 states whose pre-reform employment index most closely tracked Oregon's (lowest RMSE) were selected. North Dakota was then dropped because it has invalid zero-employment observations in 2025, leaving 19.
- **Diagnostics and robustness.** The notebook includes an event study, a pre-treatment differential-trend test with placebo ranks, closest-10 and closest-5 control groups, shorter post-periods, leave-one-out, a pre-trend-adjusted DiD, in-space placebo inference, and a Cinelli–Hazlett robustness value.

## Data

- **Source:** U.S. Bureau of Labor Statistics, Quarterly Census of Employment and Wages (QCEW), downloaded from the official open-data API: `https://data.bls.gov/cew/data/api/{year}/{quarter}/industry/4571.csv`
- **Series:** NAICS 4571 (gasoline stations), private ownership (own code 5), state level, monthly employment levels, 2022 Q1 – 2025 Q4.
- The data are downloaded each time the notebook runs and are not stored in the repository. **Reproducing the analysis therefore requires internet access.** If BLS revises the QCEW data, the regenerated estimates may change, and `reproduce.py` will report the difference.

## Repository structure

```
.
├── Final_project.ipynb   # Full analysis: data, EDA, DiD, robustness, threats, writes results.json
├── src/
│   ├── __init__.py
│   └── analysis.py       # Reusable functions imported by the notebook (data download,
│                         # sample construction, DiD / event study, robustness, placebo, sensitivity)
├── reproduce.py          # One-command reproduction: executes the notebook and validates results.json
├── results.json          # Estimates and uncertainty written by the notebook, read by the dashboard
├── app.py                # Streamlit dashboard (reads results.json; fits no models)
├── requirements.txt      # Pinned dependencies for the analysis, notebook execution and dashboard
└── README.md
```

## Installation

Tested with Python 3.12.

```bash
git clone https://github.com/Arjuniyer2005/Final-Project.git
cd Final-Project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the analysis

```bash
python reproduce.py
```

This script:

1. checks that the BLS QCEW API is reachable;
2. executes `Final_project.ipynb` from top to bottom in a fresh kernel, which downloads the data, runs every estimate and rewrites `results.json`;
3. checks the regenerated `results.json` against the saved estimates (numeric fields within a relative tolerance of 1e-6; text and integer fields exactly);
4. saves the executed notebook with fresh outputs.

If the download, notebook execution or validation fails, the script exits with an error and restores the original `results.json`. On a validation mismatch it writes the new values to `results.reproduced.json` for inspection. A full run takes about a minute.

You can also open the notebook in Jupyter and run all cells. Start Jupyter from the repository root so that `src/analysis.py` can be imported.

## Run the dashboard

```bash
streamlit run app.py
```

The dashboard reads `results.json` and lets users vary the assumed parallel-trends bias and the share of Oregon's gas-station employment affected. It shows the resulting counterfactual employment effect, job impact and conditional 95% interval. A hosted version is at the dashboard link above.

## Adversarial Q&A

Peer questions and my responses are in the repository's [GitHub Issues](https://github.com/Arjuniyer2005/Final-Project/issues).
