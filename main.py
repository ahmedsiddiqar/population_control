"""
Sample size calculator for a three-arm Phase IV clinical trial with a
fixed-window (5-day) mortality endpoint, compared pairwise between arms.

Method: normal-approximation two-proportion superiority test (pooled null
variance) with a family-wise multiplicity adjustment across arms.
Assumes 1:1:1 allocation.

Run with:  streamlit run app.py
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm
import plotly.graph_objects as go

# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def n_per_group(p1: float, p2: float, alpha: float, power: float, sided: int) -> float:
    """Sample size per group for comparing two independent proportions."""
    if p1 == p2:
        return float("inf")
    z_a = norm.ppf(1 - alpha / 2) if sided == 2 else norm.ppf(1 - alpha)
    z_b = norm.ppf(power)
    pbar = (p1 + p2) / 2.0
    t1 = z_a * math.sqrt(2 * pbar * (1 - pbar))
    t2 = z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return (t1 + t2) ** 2 / (p1 - p2) ** 2


def adjusted_alpha(alpha: float, m: int, method: str) -> float:
    if method == "Bonferroni":
        return alpha / m
    if method == "Šidák":
        return 1 - (1 - alpha) ** (1 / m)
    return alpha  # None


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

st.set_page_config(page_title="Mortality Sample Size — 3-Arm Phase IV",
                   page_icon="📊", layout="wide")

st.title("5-Day Mortality Sample Size Calculator")
st.caption("Three-arm Phase IV trial · two-proportion superiority · pairwise comparisons · 1:1:1 allocation")

# ---- Sidebar inputs ------------------------------------------------------
with st.sidebar:
    st.header("Assumptions")
    p_c = st.number_input("Control mortality (%)", 0.0, 100.0, 20.0, 0.5)
    p_t1 = st.number_input("Treatment 1 mortality (%)", 0.0, 100.0, 12.0, 0.5)
    p_t2 = st.number_input("Treatment 2 mortality (%)", 0.0, 100.0, 14.0, 0.5)

    st.divider()
    power = st.slider("Power (1 − β) %", 50, 99, 80)
    alpha = st.number_input("Alpha (α) %", 0.1, 20.0, 5.0, 0.5)
    sided = st.radio("Test", [2, 1],
                     format_func=lambda x: "Two-sided" if x == 2 else "One-sided",
                     horizontal=True)

    st.divider()
    structure = st.radio(
        "Comparisons",
        ["Each treatment vs control", "All pairwise"],
    )
    mult = st.selectbox("Multiplicity adjustment", ["Bonferroni", "Šidák", "None"])
    dropout = st.slider("Loss to follow-up %", 0, 50, 5)

# ---- Computation ---------------------------------------------------------
c, t1, t2 = p_c / 100, p_t1 / 100, p_t2 / 100
pw, al, dr = power / 100, alpha / 100, dropout / 100

comparisons = [
    ("Treatment 1 vs Control", t1, c),
    ("Treatment 2 vs Control", t2, c),
]
if structure == "All pairwise":
    comparisons.append(("Treatment 1 vs Treatment 2", t1, t2))

m = len(comparisons)
a_adj = adjusted_alpha(al, m, mult)

rows = []
for label, a, b in comparisons:
    n = n_per_group(a, b, a_adj, pw, sided)
    rows.append({
        "Comparison": label,
        "Δ (pts)": round(abs(a - b) * 100, 1),
        "n / arm (raw)": "∞" if math.isinf(n) else math.ceil(n),
        "_n": n,
    })

valid = all(math.isfinite(r["_n"]) for r in rows)
max_n = max(r["_n"] for r in rows)

if valid:
    per_arm = math.ceil(max_n / (1 - dr))
    total = per_arm * 3
    driver = max(rows, key=lambda r: r["_n"])["Comparison"]
else:
    per_arm = total = float("inf")
    driver = None

# ---- Results -------------------------------------------------------------
left, right = st.columns([1, 1])

with left:
    if valid:
        st.metric("Total enrollment required", f"{total:,}")
        st.metric("Per arm (incl. dropout)", f"{per_arm:,}")
        st.caption(f"≈ {per_arm:,} per arm × 3 arms · {dropout}% loss to follow-up inflation")
    else:
        st.error("A treatment rate equals its comparator — the difference is zero, "
                 "so the required sample size is infinite. Adjust the rates.")

with right:
    df = pd.DataFrame(rows)[["Comparison", "Δ (pts)", "n / arm (raw)"]]
    st.markdown("**Per-comparison sample size (before dropout)**")
    st.dataframe(df, hide_index=True, use_container_width=True)
    if valid:
        st.caption(
            f"Driven by **{driver}** (smallest effect). "
            f"Adjusted α per comparison = `{a_adj:.4f}` across {m} test(s) "
            f"using {mult} correction."
        )

# ---- Sensitivity curve ---------------------------------------------------
st.divider()
st.subheader(f"Total N vs treatment mortality (control fixed at {p_c:.1f}%)")

xs, ys = [], []
pct = 1.0
while pct < p_c:
    n = n_per_group(pct / 100, c, a_adj, pw, sided)
    if math.isfinite(n):
        tot = math.ceil(math.ceil(n / (1 - dr)) * 3)
        if tot < 60000:
            xs.append(pct)
            ys.append(tot)
    pct += 0.5

if xs:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=3, color="#0f5d57"),
                             name="Total N"))
    fig.add_vline(x=p_t1, line_dash="dash", line_color="#8a2b1f",
                  annotation_text="Treatment 1", annotation_position="top")
    fig.update_layout(
        xaxis_title="Treatment mortality (%)",
        yaxis_title="Total enrollment (N)",
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Smaller treatment effects (rates near the control rate) drive sample size up steeply.")

# ---- Notes & references --------------------------------------------------
with st.expander("Method notes & references"):
    st.markdown(
        """
**Method.** Per-group sample size uses the normal-approximation formula for the
difference of two independent proportions with pooled variance under the null:

$$ n = \\frac{\\left[ z_{1-\\alpha^{*}/2}\\sqrt{2\\bar p(1-\\bar p)} + z_{1-\\beta}\\sqrt{p_1(1-p_1)+p_2(1-p_2)} \\right]^2}{(p_1-p_2)^2} $$

where \\(\\bar p=(p_1+p_2)/2\\) and \\(\\alpha^{*}\\) is the multiplicity-adjusted significance
level. The reported per-arm size is the **maximum** across the requested pairwise
comparisons, inflated for loss to follow-up, then multiplied by three arms (1:1:1).

**Caveats.** For an *each-treatment-vs-control* design, **Dunnett's** procedure is
slightly less conservative than Bonferroni and yields a marginally smaller N. When
expected event counts per arm are small, prefer an exact (e.g. Fisher) or
simulation-based method. This is a planning aid, not a substitute for a
statistician's sign-off.

**References (Vancouver).**
1. Fleiss JL, Levin B, Paik MC. *Statistical Methods for Rates and Proportions.* 3rd ed. Hoboken (NJ): John Wiley & Sons; 2003.
2. Chow SC, Shao J, Wang H, Lokhnygina Y. *Sample Size Calculations in Clinical Research.* 3rd ed. Boca Raton (FL): Chapman & Hall/CRC; 2017.
3. Dunnett CW. A multiple comparison procedure for comparing several treatments with a control. *J Am Stat Assoc.* 1955;50(272):1096–1121.
4. Dunn OJ. Multiple comparisons among means. *J Am Stat Assoc.* 1961;56(293):52–64.
5. Šidák Z. Rectangular confidence regions for the means of multivariate normal distributions. *J Am Stat Assoc.* 1967;62(318):626–633.
6. International Conference on Harmonisation. *ICH E9: Statistical Principles for Clinical Trials.* 1998.
7. Schulz KF, Altman DG, Moher D; CONSORT Group. CONSORT 2010 Statement: updated guidelines for reporting parallel group randomised trials. *BMJ.* 2010;340:c332.
        """
    )