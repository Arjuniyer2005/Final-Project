"""Reusable analysis functions for the Oregon self-service gasoline DiD project.

These functions are imported by ``Final_project.ipynb``. They contain the data
download, sample construction, two-way fixed-effects Difference-in-Differences
estimation, and robustness / inference calculations used in the notebook. The
notebook keeps the narrative, printed output, and figures.

All regressions use the same specification as the original notebook:

    log_employment ~ <regressors> + C(state) + C(date)

estimated by OLS with statsmodels.
"""

from __future__ import annotations

import io
import time
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Month in which Oregon's self-service gasoline law took effect.
POLICY_DATE = pd.Timestamp("2023-08-01")

#: The single treated state.
TREATED_STATE = "Oregon"

#: BLS QCEW industry code for gasoline stations.
NAICS_CODE = "4571"

#: QCEW ownership code 5 = private sector.
OWN_CODE = "5"

#: Official BLS QCEW open-data endpoint (one CSV per year / quarter / industry).
QCEW_URL = "https://data.bls.gov/cew/data/api/{year}/{quarter}/industry/{industry}.csv"

#: Oregon + 48 potential comparison states (state FIPS area codes).
#: New Jersey is excluded because it prohibits self-service gasoline.
STATES = {
    "01000": "Alabama",
    "02000": "Alaska",
    "04000": "Arizona",
    "05000": "Arkansas",
    "06000": "California",
    "08000": "Colorado",
    "09000": "Connecticut",
    "10000": "Delaware",
    "12000": "Florida",
    "13000": "Georgia",
    "15000": "Hawaii",
    "16000": "Idaho",
    "17000": "Illinois",
    "18000": "Indiana",
    "19000": "Iowa",
    "20000": "Kansas",
    "21000": "Kentucky",
    "22000": "Louisiana",
    "23000": "Maine",
    "24000": "Maryland",
    "25000": "Massachusetts",
    "26000": "Michigan",
    "27000": "Minnesota",
    "28000": "Mississippi",
    "29000": "Missouri",
    "30000": "Montana",
    "31000": "Nebraska",
    "32000": "Nevada",
    "33000": "New Hampshire",
    "35000": "New Mexico",
    "36000": "New York",
    "37000": "North Carolina",
    "38000": "North Dakota",
    "39000": "Ohio",
    "40000": "Oklahoma",
    "41000": "Oregon",
    "42000": "Pennsylvania",
    "44000": "Rhode Island",
    "45000": "South Carolina",
    "46000": "South Dakota",
    "47000": "Tennessee",
    "48000": "Texas",
    "49000": "Utah",
    "50000": "Vermont",
    "51000": "Virginia",
    "53000": "Washington",
    "54000": "West Virginia",
    "55000": "Wisconsin",
    "56000": "Wyoming",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def download_qcew_quarter(
    year: int,
    quarter: int,
    industry: str = NAICS_CODE,
    retries: int = 3,
    timeout: int = 90,
) -> pd.DataFrame:
    """Download one quarterly QCEW industry file from the BLS open-data API.

    Parameters
    ----------
    year, quarter : int
        Reference period of the file.
    industry : str
        NAICS industry code (default ``"4571"``, gasoline stations).
    retries : int
        Number of attempts before the last ``requests`` error is re-raised.
    timeout : int
        Per-request timeout in seconds.

    Returns
    -------
    pandas.DataFrame
        The raw CSV, with ``area_fips``, ``industry_code`` and ``own_code``
        read as strings.

    Raises
    ------
    requests.RequestException
        If every attempt fails.
    """
    url = QCEW_URL.format(year=year, quarter=quarter, industry=industry)

    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return pd.read_csv(
                io.BytesIO(response.content),
                dtype={"area_fips": str, "industry_code": str, "own_code": str},
            )
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))

    raise RuntimeError("unreachable")  # pragma: no cover


def load_qcew_panel(
    years: Iterable[int] = range(2022, 2026),
    states: dict[str, str] = STATES,
    treated_state: str = TREATED_STATE,
    policy_date: pd.Timestamp = POLICY_DATE,
    industry: str = NAICS_CODE,
    own_code: str = OWN_CODE,
) -> pd.DataFrame:
    """Build the monthly state panel of private gas-station employment.

    Each quarterly file is filtered to the requested states, the industry
    code and private ownership, then expanded to one row per state-month
    using the ``month1/2/3_emplvl`` columns.

    Returns
    -------
    pandas.DataFrame
        Columns ``state, date, employment, treated, post, treated_post``,
        sorted by state and date.

    Raises
    ------
    ValueError
        If any quarter does not contain exactly one row for every state.
    """
    records = []

    for year in years:
        for quarter in range(1, 5):
            data = download_qcew_quarter(year, quarter, industry=industry)
            data["area_fips"] = data["area_fips"].str.zfill(5)

            gas = data[
                data["area_fips"].isin(states.keys())
                & (data["industry_code"].str.strip() == industry)
                & (data["own_code"].str.strip() == own_code)
            ].copy()

            if gas["area_fips"].nunique() != len(states):
                raise ValueError(
                    f"Expected {len(states)} states for {year} Q{quarter}, "
                    f"found {gas['area_fips'].nunique()}"
                )

            for _, row in gas.iterrows():
                state_name = states[row["area_fips"]]
                for month_in_quarter in range(1, 4):
                    month = (quarter - 1) * 3 + month_in_quarter
                    records.append({
                        "state": state_name,
                        "date": pd.Timestamp(year, month, 1),
                        "employment": pd.to_numeric(
                            row[f"month{month_in_quarter}_emplvl"],
                            errors="coerce",
                        ),
                        "treated": int(state_name == treated_state),
                    })

    df = pd.DataFrame(records)
    df = df.sort_values(["state", "date"]).reset_index(drop=True)
    df["post"] = (df["date"] >= policy_date).astype(int)
    df["treated_post"] = df["treated"] * df["post"]
    return df


# ---------------------------------------------------------------------------
# Descriptive helpers
# ---------------------------------------------------------------------------

def balance_table(data: pd.DataFrame, group: str, cols: Sequence[str]) -> pd.DataFrame:
    """Means by group, the difference, and the standardised difference.

    ``group`` is a 0/1 column. For DiD, pass the pre-period rows grouped by
    treated state. A standardised difference above about 0.1 in absolute
    value is worth discussing.
    """
    g1, g0 = data[data[group] == 1], data[data[group] == 0]
    rows = []
    for c in cols:
        sd = np.sqrt((g1[c].var() + g0[c].var()) / 2)
        rows.append({
            "variable": c,
            "treated": g1[c].mean(),
            "comparison": g0[c].mean(),
            "difference": g1[c].mean() - g0[c].mean(),
            "std. difference": (g1[c].mean() - g0[c].mean()) / sd if sd > 0 else np.nan,
        })
    out = pd.DataFrame(rows).set_index("variable")
    out.loc["N"] = [len(g1), len(g0), np.nan, np.nan]
    return out.round(3)


def index_to_first(data: pd.DataFrame, value: str = "employment", by: str = "state") -> pd.Series:
    """Index ``value`` to 100 at each group's first row (data must be sorted)."""
    return data.groupby(by)[value].transform(lambda x: 100 * x / x.iloc[0])


def months_since(dates: pd.Series, start: pd.Timestamp) -> pd.Series:
    """Whole months between each date and ``start``."""
    return (dates.dt.year - start.year) * 12 + dates.dt.month - start.month


def pct_effect(beta: float) -> float:
    """Convert a log-point coefficient to a percentage change: 100 * (e^beta - 1)."""
    return 100 * np.expm1(beta)


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------

def select_comparison_states(
    df: pd.DataFrame,
    n_controls: int = 20,
    treated_state: str = TREATED_STATE,
    policy_date: pd.Timestamp = POLICY_DATE,
) -> tuple[pd.DataFrame, list[str]]:
    """Rank candidate controls by pre-policy similarity to the treated state.

    Each state's pre-policy employment is indexed to 100 in its first month;
    states are ranked by the RMSE between their index and the treated
    state's index.

    Returns
    -------
    scores : pandas.DataFrame
        ``state, pretrend_rmse`` for every candidate, sorted ascending.
    control_states : list of str
        The ``n_controls`` closest states.
    """
    pre = df[df["date"] < policy_date].copy()
    pre = pre.sort_values(["state", "date"])
    pre["employment_index"] = index_to_first(pre)

    wide = pre.pivot(index="date", columns="state", values="employment_index")
    treated_trend = wide[treated_state]

    scores = []
    for state in wide.columns:
        if state == treated_state:
            continue
        difference = wide[state] - treated_trend
        scores.append({
            "state": state,
            "pretrend_rmse": np.sqrt(np.mean(difference ** 2)),
        })

    scores = pd.DataFrame(scores).sort_values("pretrend_rmse").reset_index(drop=True)
    return scores, scores.head(n_controls)["state"].tolist()


def prepare_did_sample(
    analysis_df: pd.DataFrame,
    exclude_states: Sequence[str] = (),
    treated_state: str = TREATED_STATE,
    policy_date: pd.Timestamp = POLICY_DATE,
) -> pd.DataFrame:
    """Drop excluded states and add the log outcome and DiD indicators.

    Returns a copy with ``log_employment``, ``treated``, ``post`` and
    ``treated_post`` columns.

    Raises
    ------
    AssertionError
        If any remaining employment value is not strictly positive.
    """
    did_df = analysis_df[~analysis_df["state"].isin(exclude_states)].copy()

    assert (did_df["employment"] > 0).all()

    did_df["log_employment"] = np.log(did_df["employment"])
    did_df["treated"] = (did_df["state"] == treated_state).astype(int)
    did_df["post"] = (did_df["date"] >= policy_date).astype(int)
    did_df["treated_post"] = did_df["treated"] * did_df["post"]
    return did_df


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def fit_twfe(
    data: pd.DataFrame,
    regressors: Sequence[str] = ("treated_post",),
    outcome: str = "log_employment",
    cluster: str | None = None,
):
    """OLS with state and month fixed effects.

    Fits ``outcome ~ regressors + C(state) + C(date)``.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel containing ``state``, ``date``, the outcome and regressors.
    regressors : sequence of str
        Right-hand-side variables other than the fixed effects.
    outcome : str
        Dependent variable.
    cluster : str, optional
        Column to cluster standard errors on (e.g. ``"state"``). If omitted,
        conventional OLS standard errors are used.

    Returns
    -------
    statsmodels.regression.linear_model.RegressionResultsWrapper
    """
    formula = f"{outcome} ~ " + " + ".join(regressors) + " + C(state) + C(date)"
    model = smf.ols(formula, data=data)
    if cluster is None:
        return model.fit()
    return model.fit(cov_type="cluster", cov_kwds={"groups": data[cluster]})


def did_effect(data: pd.DataFrame, **fit_kwargs) -> float:
    """Percentage DiD effect of ``treated_post`` from :func:`fit_twfe`."""
    return pct_effect(fit_twfe(data, **fit_kwargs).params["treated_post"])


def naive_before_after(did_df: pd.DataFrame, treated_state: str = TREATED_STATE) -> dict:
    """Treated state's mean log employment after minus before the policy.

    Returns
    -------
    dict
        ``log_change``, ``pct`` (percentage change) and ``pre_jobs`` (mean
        pre-policy employment level in the treated state).
    """
    treated = did_df[did_df["state"] == treated_state]
    log_change = (
        treated.loc[treated["post"] == 1, "log_employment"].mean()
        - treated.loc[treated["post"] == 0, "log_employment"].mean()
    )
    return {
        "log_change": log_change,
        "pct": 100 * (np.exp(log_change) - 1),
        "pre_jobs": treated.loc[treated["post"] == 0, "employment"].mean(),
    }


def did_with_uncertainty(did_df: pd.DataFrame, pre_jobs: float, z: float = 1.96) -> dict:
    """Baseline DiD with state-clustered SEs, a conventional CI, and job equivalents.

    Returns
    -------
    dict
        ``beta, se`` (log units), ``effect_pct, ci_low_pct, ci_high_pct``
        and ``jobs_effect`` (``pre_jobs * (e^beta - 1)``), plus ``model``.
    """
    model = fit_twfe(did_df, cluster="state")
    beta = model.params["treated_post"]
    se = model.bse["treated_post"]
    return {
        "beta": beta,
        "se": se,
        "effect_pct": pct_effect(beta),
        "ci_low_pct": pct_effect(beta - z * se),
        "ci_high_pct": pct_effect(beta + z * se),
        "jobs_effect": pre_jobs * np.expm1(beta),
        "model": model,
    }


def event_study(
    did_df: pd.DataFrame,
    treated_state: str = TREATED_STATE,
    policy_date: pd.Timestamp = POLICY_DATE,
    reference_month: int = -1,
):
    """Event-study regression with one indicator per month relative to the policy.

    Returns
    -------
    results : pandas.DataFrame
        ``month`` (relative to the policy) and ``effect_pct`` (0 for the
        reference month).
    model : statsmodels results
    """
    event_df = did_df.copy()
    event_df["event_month"] = months_since(event_df["date"], policy_date)

    event_months = sorted(event_df["event_month"].unique())
    event_columns = {}
    for month in event_months:
        if month == reference_month:
            continue
        name = f"event_m{abs(month)}" if month < 0 else f"event_p{month}"
        event_df[name] = (
            (event_df["state"] == treated_state) & (event_df["event_month"] == month)
        ).astype(int)
        event_columns[month] = name

    model = fit_twfe(event_df, regressors=list(event_columns.values()))

    rows = []
    for month in event_months:
        beta = 0.0 if month == reference_month else model.params[event_columns[month]]
        rows.append({"month": month, "effect_pct": 100 * (np.exp(beta) - 1)})

    return pd.DataFrame(rows), model


# ---------------------------------------------------------------------------
# Pre-trends, robustness and inference
# ---------------------------------------------------------------------------

def pretrend_slope(pre_df: pd.DataFrame, state: str, start: pd.Timestamp | None = None) -> float:
    """Differential linear pre-policy trend of ``state`` (log points per month).

    Regresses log employment on ``1[state] * months_since(start)`` with state
    and month fixed effects using only the rows passed in.
    """
    start = pre_df["date"].min() if start is None else start
    temp = pre_df.copy()
    temp["state_trend"] = (temp["state"] == state).astype(int) * months_since(temp["date"], start)
    return fit_twfe(temp, regressors=["state_trend"]).params["state_trend"]


def placebo_rank_p(placebo: Iterable[float], actual: float, two_sided: bool = True) -> float:
    """Placebo-rank p-value ``(1 + #extreme) / (n_placebo + 1)``.

    Two-sided counts placebos with ``|placebo| >= |actual|``; one-sided counts
    placebos ``<= actual`` (i.e. at least as negative).
    """
    placebo = np.asarray(list(placebo))
    if two_sided:
        extreme = np.sum(np.abs(placebo) >= abs(actual))
    else:
        extreme = np.sum(placebo <= actual)
    return (1 + extreme) / (len(placebo) + 1)


def rank_controls_by_log_pretrend(
    did_df: pd.DataFrame,
    control_states: Sequence[str],
    treated_state: str = TREATED_STATE,
    policy_date: pd.Timestamp = POLICY_DATE,
) -> pd.Series:
    """RMSE between each control's and the treated state's pre-policy log
    employment, each normalised to its first month. Sorted ascending."""
    pre = did_df[did_df["date"] < policy_date]
    pivot = pre.pivot(index="date", columns="state", values="log_employment").sort_index()
    normalized = pivot.subtract(pivot.iloc[0])
    return (
        normalized[list(control_states)]
        .subtract(normalized[treated_state], axis=0)
        .pow(2)
        .mean()
        .pow(0.5)
        .sort_values()
    )


def leave_one_out(did_df: pd.DataFrame, control_states: Sequence[str]) -> pd.DataFrame:
    """Re-estimate the DiD dropping each comparison state in turn.

    Returns ``Excluded state, Effect (%)``.
    """
    return pd.DataFrame([
        {"Excluded state": state, "Effect (%)": did_effect(did_df[did_df["state"] != state])}
        for state in control_states
    ])


def pretrend_adjusted_did(did_df: pd.DataFrame, policy_date: pd.Timestamp = POLICY_DATE) -> dict:
    """DiD after removing the treated state's linear pre-policy trend.

    The differential trend is estimated on pre-policy rows only, projected
    over the full sample, subtracted from the treated state's log
    employment, and the baseline DiD is re-estimated on the adjusted outcome.

    Returns
    -------
    dict
        ``pretrend_beta`` (log points per month), ``adjusted_beta`` and
        ``adjusted_pct``.
    """
    start = did_df["date"].min()
    pretrend_beta = pretrend_slope(
        did_df[did_df["date"] < policy_date],
        state=did_df.loc[did_df["treated"] == 1, "state"].iloc[0],
        start=start,
    )

    adjusted = did_df.copy()
    adjusted["adjusted_log_employment"] = (
        adjusted["log_employment"]
        - pretrend_beta * adjusted["treated"] * months_since(adjusted["date"], start)
    )
    adjusted_beta = fit_twfe(adjusted, outcome="adjusted_log_employment").params["treated_post"]
    return {
        "pretrend_beta": pretrend_beta,
        "adjusted_beta": adjusted_beta,
        "adjusted_pct": pct_effect(adjusted_beta),
    }


def placebo_did(
    did_df: pd.DataFrame,
    control_states: Sequence[str],
    treated_state: str = TREATED_STATE,
) -> pd.DataFrame:
    """In-space placebos: assign treatment to each control state in turn.

    The treated state is dropped; each placebo state is compared with all
    other untreated states using the baseline specification.

    Returns ``State, Beta, Effect (%)``.
    """
    controls_df = did_df[did_df["state"] != treated_state].copy()
    rows = []
    for state in control_states:
        temp = controls_df.copy()
        temp["placebo_treated_post"] = ((temp["state"] == state) & (temp["post"] == 1)).astype(int)
        beta = fit_twfe(temp, regressors=["placebo_treated_post"]).params["placebo_treated_post"]
        rows.append({"State": state, "Beta": beta, "Effect (%)": pct_effect(beta)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sensitivity (Cinelli and Hazlett 2020)
# ---------------------------------------------------------------------------

def robustness_value(t_stat: float, dof: float, q: float = 1.0) -> float:
    """Cinelli and Hazlett's RV_q: the partial R-squared a confounder needs with
    BOTH treatment and outcome to move the estimate by 100*q percent
    (q = 1 brings it to zero)."""
    f = q * abs(t_stat) / np.sqrt(dof)
    return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


def partial_r2(t_stat: float, dof: float) -> float:
    """A regressor's partial R-squared, recovered from its t-statistic."""
    return t_stat**2 / (t_stat**2 + dof)
