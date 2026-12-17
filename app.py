
import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Oregon Gasoline Reform", layout="wide")

with open("results.json") as f:
    r = json.load(f)

st.title("Oregon Self-Service Gasoline Reform")
st.write("Did Oregon's August 2023 reform reduce gas-station employment?")

st.caption(
    f"{r['design']} | {r['states']} states | "
    f"{r['n']:,} observations"
)

st.sidebar.header("What-if scenarios")

bias_pp = st.sidebar.slider(
    "Assumed non-policy employment effect (percentage points)",
    min_value=-10.0,
    max_value=10.0,
    value=0.0,
    step=0.25,
    help="Positive values mean the original estimate was too negative."
)

coverage = st.sidebar.slider(
    "Share of Oregon's pre-policy gas-station employment affected",
    min_value=10,
    max_value=100,
    value=100,
    step=5
) / 100

st.sidebar.caption(
    "These are hypothetical assumptions, not estimated policy effects."
)

beta = r["estimate_log"]
se = r["se_log"]

# Apply a hypothetical parallel-trends bias adjustment in log units.
adjustment = np.log1p(bias_pp / 100)
adjusted_beta = beta + adjustment

effect = 100 * np.expm1(adjusted_beta)
lower = 100 * np.expm1(adjusted_beta - 1.96 * se)
upper = 100 * np.expm1(adjusted_beta + 1.96 * se)

affected_jobs = r["pre_policy_jobs"] * coverage

jobs = affected_jobs * np.expm1(adjusted_beta)
jobs_low = affected_jobs * np.expm1(adjusted_beta - 1.96 * se)
jobs_high = affected_jobs * np.expm1(adjusted_beta + 1.96 * se)

st.subheader("Estimated Employment Impact")

c1, c2, c3 = st.columns(3)

c1.metric("Adjusted employment effect", f"{effect:+.2f}%")
c2.metric("Estimated jobs affected", f"{jobs:+,.0f}")
c3.metric("Employment covered", f"{affected_jobs:,.0f}")

st.write(
    f"Conditional 95% confidence interval: "
    f"{lower:+.2f}% to {upper:+.2f}%"
)

st.write(
    f"Estimated job impact: {jobs:+,.0f} "
    f"(interval: {jobs_low:+,.0f} to {jobs_high:+,.0f})"
)

fig = go.Figure()

fig.add_trace(go.Bar(
    x=["Adjusted policy effect"],
    y=[effect],
    name="Estimate",
    error_y=dict(
        type="data",
        symmetric=False,
        array=[upper - effect],
        arrayminus=[effect - lower]
    )
))

fig.add_hline(y=0, line_dash="dash", line_color="gray")

fig.update_layout(
    title="Employment Effect Under Selected Assumptions",
    yaxis_title="Change in employment (%)",
    template="plotly_white",
    height=420
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Sensitivity to Parallel-Trends Violations")

bias_grid = np.linspace(-10, 10, 201)
adjusted_grid = beta + np.log1p(bias_grid / 100)

mid = 100 * np.expm1(adjusted_grid)
lo = 100 * np.expm1(adjusted_grid - 1.96 * se)
hi = 100 * np.expm1(adjusted_grid + 1.96 * se)

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=bias_grid, y=hi,
    mode="lines", line=dict(width=0),
    showlegend=False
))

fig2.add_trace(go.Scatter(
    x=bias_grid, y=lo,
    mode="lines", fill="tonexty",
    name="Conditional 95% CI"
))

fig2.add_trace(go.Scatter(
    x=bias_grid, y=mid,
    mode="lines", name="Adjusted effect"
))

fig2.add_vline(x=bias_pp, line_dash="dash", line_color="red")
fig2.add_hline(y=0, line_dash="dot", line_color="gray")

fig2.update_layout(
    xaxis_title="Assumed non-policy effect (percentage points)",
    yaxis_title="Employment effect (%)",
    template="plotly_white",
    height=420
)

st.plotly_chart(fig2, use_container_width=True)

st.subheader("Identification and Limitations")

st.write(
    f"Baseline DiD estimate: {r['effect_pct']:+.2f}% "
    f"(conventional 95% CI: "
    f"{r['ci_low_pct']:+.2f}% to {r['ci_high_pct']:+.2f}%)."
)

st.write(
    f"Pre-trend-adjusted estimate: "
    f"{r['pretrend_adjusted_pct']:+.2f}%."
)

st.write(
    "The causal interpretation requires Oregon and the comparison "
    "states to have followed parallel employment trends without the reform. "
    "The scenario controls explore violations of this assumption; "
    "they do not estimate the violations from data."
)

st.warning(
    "The confidence intervals are conditional on the chosen assumptions. "
    "They do not incorporate uncertainty about hidden bias. "
    "With only one treated state, conventional state-clustered confidence "
    "intervals may also be unreliable. The coverage slider is a "
    "proportional scenario, not an independently identified effect."
)
