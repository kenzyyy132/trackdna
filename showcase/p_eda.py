"""EDA lab: univariate, bivariate, multivariate and F1-specific analysis (development data only)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, COLORS, SIGNALS, callout, chart, describe, evidence, hex_rgba,
                             load_dev_features, load_results, load_showcase, notebook_figure, page_title, plot_style,
                             qa, section)

R, S = load_results(), load_showcase()
dev = load_dev_features()
STAT = ["speed_mean", "speed_max", "speed_min", "speed_std", "full_throttle_pct", "braking_pct", "rpm_mean",
        "gear_mean", "gear_changes", "high_speed_pct", "low_speed_pct", "throttle_mean"]
label = lambda f: f"{f} — {describe(f)[0]} ({describe(f)[1] or 'count'})"  # noqa: E731

page_title("Chapter 7", "EDA lab",
           "Exploratory data analysis on the development seasons 2022–2024 only — the 2025 test season is never "
           "explored.")
qa("Univariate, bivariate and multivariate analysis plus Formula 1-specific telemetry views.",
   "To check data quality, find patterns that separate the circuits and detect risks before modelling.",
   f"Interactive charts on the {len(dev):,} development laps (features from data/processed/lap_features.csv.gz) "
   "and the saved notebook figures.",
   "Monza and Monaco are separable by whole-lap statistics; Bahrain, Silverstone, Suzuka and Spa overlap; the "
   "position of events along the lap is stable per circuit.",
   "This is why the position-aware Circuit DNA segment features were engineered.")
callout("<b>Univariate</b> = one variable at a time (its distribution). <b>Bivariate</b> = two variables together "
        "(a feature vs the circuit, or two features). <b>Multivariate</b> = many variables at once (correlation "
        "matrix, VIF, PCA).", "teal")

t1, t2, t3, t4 = st.tabs(["Univariate", "Bivariate", "Multivariate", "F1 telemetry views"])
with t1:
    f = st.selectbox("Feature", STAT, format_func=label, key="uni")
    fig = go.Figure()
    for c in CIRCUITS:
        fig.add_trace(go.Histogram(x=dev.loc[dev["Circuit"] == c, f], name=c, marker_color=COLORS[c], opacity=0.75,
                                   nbinsx=40))
    plot_style(fig, height=380, barmode="overlay", title=f"Distribution of {f} per circuit (development laps)",
               xaxis=dict(title=f"{describe(f)[0]} ({describe(f)[1] or 'count'})"), yaxis=dict(title="laps"))
    chart(fig)
    st.markdown(f"**Statistics:** mean {dev[f].mean():.2f}, median {dev[f].median():.2f}, SD {dev[f].std():.2f}, "
                f"skewness {dev[f].skew():.2f}, kurtosis {dev[f].kurt():.2f}.")
    st.markdown("**Finding:** most whole-lap features are **multi-modal** — each peak is a circuit. **Link to "
                "modelling:** no log-transform is needed (trees do not need it; KNN uses standardisation), and the "
                "peaks already show that the features carry circuit information.")
    a, b = st.columns(2)
    with a:
        notebook_figure("03_class_distribution.png", "Class distribution")
    with b:
        notebook_figure("05_raw_signal_distributions.png", "Raw signal distributions")
    st.markdown("**Finding (raw signals):** throttle is almost binary (0 % or 100 %) — F1 drivers are flat out or off "
                "the throttle — which is why `full_throttle_pct` is meaningful. 8th gear is the most frequent gear.")
with t2:
    a, b = st.columns(2)
    x = a.selectbox("x-axis", STAT, index=0, format_func=label)
    y = b.selectbox("y-axis", STAT, index=8, format_func=label)
    fig = go.Figure()
    for c in CIRCUITS:
        d = dev[dev["Circuit"] == c]
        fig.add_trace(go.Scattergl(x=d[x], y=d[y], mode="markers", name=c, marker=dict(color=COLORS[c], size=5,
                                                                                         opacity=0.7),
                                   text=d["LapId"], hovertemplate="%{text}<br>%{x:.1f}, %{y:.1f}"))
    plot_style(fig, height=460, title=f"{y} vs {x} — one dot per lap",
               xaxis=dict(title=f"{describe(x)[0]} ({describe(x)[1] or 'count'})"),
               yaxis=dict(title=f"{describe(y)[0]} ({describe(y)[1] or 'count'})"))
    chart(fig)
    st.markdown("**Finding:** Monza (fast, long full-throttle) and Monaco (slow, heavy braking) form isolated clusters; "
                "**Bahrain, Silverstone, Suzuka and Spa overlap** in most 2-D views. **Link to modelling:** whole-lap "
                "statistics alone risk confusing the middle four → motivates the segment features.")
    section("Feature vs target — box plot")
    f = st.selectbox("Feature", STAT, index=5, format_func=label, key="box")
    fig = go.Figure()
    for c in CIRCUITS:
        fig.add_trace(go.Box(y=dev.loc[dev["Circuit"] == c, f], name=c, marker_color=COLORS[c], boxpoints="outliers"))
    plot_style(fig, height=380, title=f"{f} by circuit", yaxis=dict(title=f"{describe(f)[1] or 'count'}"),
               showlegend=False)
    chart(fig)
    section("GroupBy summary — mean per circuit (development laps)")
    st.dataframe(dev.groupby("Circuit")[STAT].mean().reindex(CIRCUITS).round(1), width="stretch")
with t3:
    corr = dev[STAT].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=np.round(corr.values, 2), texttemplate="%{text}", colorbar=dict(title="r")))
    plot_style(fig, height=560, title="Pearson correlation of whole-lap features (development laps)",
               yaxis=dict(autorange="reversed"))
    chart(fig)
    a, b = st.columns([1, 1.3], gap="large")
    with a:
        section("Variance inflation factor (VIF)")
        st.dataframe(S["vif"].round(1), width="stretch", hide_index=True, height=420)
    with b:
        section("What it means")
        n_high = int((S["vif"]["VIF"] > 10).sum())
        st.markdown(f"""
VIF measures how well one feature is predicted by all the others: VIF = 1 / (1 − R²). A VIF above 10 is usually
called strong multicollinearity. Here **{n_high} of {len(S['vif'])}** features exceed 10 (maximum
{S['vif']['VIF'].max():.1f} for `speed_mean`).

**Finding:** a faster lap has higher RPM, more full throttle and less braking, so these features move together.
**Link to modelling:** this matters for interpreting coefficients of a *linear* model; KNN, trees and forests do not
estimate coefficients, so the features are kept. For XAI we remember that **SHAP credit may be shared between
correlated features**.
""")
        st.caption("VIF recomputed by src/build_showcase_data.py exactly as in notebook §2.3 E (same 14 features); the "
                   "values match the notebook output.")
    notebook_figure("12_pca_segments.png", "PCA of the 250 segment features (exploration only, not part of the model)")
with t4:
    c1, c2 = st.columns([2, 1])
    chosen = c1.multiselect("Circuits", CIRCUITS, default=["Monza", "Monaco", "Suzuka"])
    signal = c2.radio("Signal", list(SIGNALS), horizontal=True, format_func=lambda s: {"nGear": "Gear"}.get(s, s),
                      key="eda_sig")
    fig = go.Figure()
    for c in chosen:
        p = R["profiles"][R["profiles"]["Circuit"] == c]
        fig.add_trace(go.Scatter(x=np.r_[p["RelativeDistance"], p["RelativeDistance"][::-1]],
                                 y=np.r_[p[f"{signal}_mean"] + p[f"{signal}_std"],
                                         (p[f"{signal}_mean"] - p[f"{signal}_std"])[::-1]],
                                 fill="toself", fillcolor=hex_rgba(COLORS[c], 0.12), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=p["RelativeDistance"], y=p[f"{signal}_mean"], name=c,
                                 line=dict(color=COLORS[c], width=2)))
    plot_style(fig, height=420, title=f"{SIGNALS[signal]} vs relative lap distance (mean ± 1 SD, development laps)",
               xaxis=dict(tickformat=".0%", title="relative lap distance"), yaxis=dict(title=SIGNALS[signal]))
    chart(fig)
    st.markdown("**Finding:** each circuit's braking zones and straights appear at fixed positions, and the ±1 SD band "
                "is narrow. **Link to modelling:** a representation that keeps the *position* along the lap (50 "
                "segments) should generalise across drivers and seasons.")
    a, b = st.columns(2)
    with a:
        notebook_figure("09_circuit_fingerprints.png", "Circuit fingerprints")
    with b:
        notebook_figure("11_season_variation.png", "Season variation of the fingerprints")
    st.markdown("**Season variation (notebook §2.3 F):** the mean lap speed of a circuit changes by 3.3–9.5 km/h "
                "between 2022 and 2024 (largest for Silverstone, whose 2022 laps come from practice). This is a "
                "generalisation risk the season-aware validation is designed to measure.")

section("EDA findings (main notebook §2.3 H)")
st.markdown("""
1. **Speed level alone separates the extreme circuits.** Monza: highest mean speed (≈ 275 km/h), top speed (≈ 344 km/h)
   and full-throttle share (≈ 80 %). Monaco: lowest mean speed (≈ 190 km/h), largest braking share (≈ 23 %). Bahrain —
   not Monaco — has the most gear changes per lap (≈ 50 vs ≈ 44).
2. **The middle four circuits overlap in whole-lap statistics** → motivates the segment-based fingerprint.
3. **The position of events along the lap is circuit-specific and stable** across drivers and seasons.
4. **Strong multicollinearity** (VIF ≫ 10) between speed, RPM and throttle features — not a problem for the chosen
   models, but SHAP credit can be shared.
5. **Generalisation risks:** season-to-season speed changes, a rare driver (COL, 1 development lap), different class
   shares per partition, and correlated laps within a session → season-aware validation.
""")
evidence(nb="2.3 A–H", files=["results/figures/03–12", "results/showcase/vif.csv"])
