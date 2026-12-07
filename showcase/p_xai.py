"""Explainable AI with SHAP: global and local explanations of the locked Random Forest."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, GREY, RED, SAMPLES, callout, chart, describe, evidence,
                             explanation_figure, explanation_sentences, load_results, model, notebook_figure,
                             outline_figure, page_title, plot_style, qa, run_prediction, sample_label, section)

ARTIFACT, EXPLAINER = model()
R = load_results()
page_title("Chapter 15", "Explainable AI (XAI)",
           "What has the locked Random Forest learned — and why did it choose a circuit for one particular lap?")
qa("Explainable AI makes a model's decisions understandable: which inputs drove a prediction, and how strongly.",
   "A perfect score alone could hide a shortcut. Explanations let us check that the model uses plausible telemetry "
   "patterns, and let a user judge a single prediction.",
   "SHAP values computed exactly for the forest with shap.TreeExplainer on the imputer-transformed input; global = "
   "mean |SHAP| over the 620 test laps, local = one lap (main notebook §3.9, src/predict.py).",
   "Speed and gear features carry most of the importance; the model looks at specific positions of the lap, "
   "different for each circuit.",
   "SHAP describes how the model uses features — associations, not physical causes; correlated features share "
   "credit.")

c1, c2 = st.columns(2, gap="large")
with c1:
    section("SHAP in one paragraph")
    st.markdown("""
SHAP (SHapley Additive exPlanations) splits one prediction into contributions of the individual features, using
Shapley values from cooperative game theory. For a lap *x* and a circuit *c*:
""")
    st.latex(r"\text{score}_c(x)=\phi_{0,c}+\sum_{j=1}^{273}\phi_{j,c}(x)")
    st.markdown("""
φ₀ is the average score of circuit *c* over the training data (base value); φⱼ is how much feature *j* moved the
score of *c* up (positive) or down (negative) for this lap. **TreeExplainer** computes these values *exactly* for tree
ensembles. Additivity was verified for all 620 test laps × 6 classes (max error 7·10⁻¹⁶, docs/FINAL_AUDIT.md §10).
""")
with c2:
    section("Score ≠ calibrated probability")
    st.markdown("""
The forest's **score** for a circuit is the share of the 100 trees voting for it. The scores sum to 1, but they are
**not calibrated probabilities**: a score of 0.9 does not mean "correct 90 % of the time" — calibration was not
measured. SHAP explains this score.

- **Global explanation:** which features matter on average, over many laps.
- **Local explanation:** which features drove the score of one lap.
- **Attribution:** the SHAP value assigned to one feature for one lap and one circuit.
""")

section("Global — top 15 features (mean |SHAP| over the 620 test laps)")
shap_df = R["shap"]
g1, g2 = st.columns([1.4, 1], gap="large")
with g1:
    top = shap_df.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["mean_abs_shap"], y=[f"{f}" for f in top["feature"]], orientation="h",
                           marker_color=RED, customdata=[describe(f)[0] for f in top["feature"]],
                           hovertemplate="%{y}<br>%{customdata}<br>mean |SHAP| %{x:.4f}"))
    plot_style(fig, height=470, xaxis=dict(title="mean |SHAP value| (averaged over circuits)"))
    chart(fig)
with g2:
    by_signal = shap_df.groupby("signal")["mean_abs_shap"].sum().sort_values()
    share = by_signal / by_signal.sum() * 100
    fig = go.Figure(go.Bar(x=share, y=share.index, orientation="h", marker_color=GREY,
                           text=[f"{v:.0f}%" for v in share], textposition="outside"))
    plot_style(fig, height=470, title="Importance by telemetry signal", xaxis=dict(title="% of total mean |SHAP|",
                                                                                  range=[0, share.max() * 1.25]))
    chart(fig)
st.markdown(f"""
**Reading.** Segment speed features dominate ({share['speed']:.0f} % of total importance), followed by gear
({share['gear']:.0f} %) and throttle ({share['throttle']:.0f} %); the 23 whole-lap statistics together carry only
{share['lap statistics']:.0f} %. The model therefore relies mainly on *where* in the lap the car is fast, in which gear
and on the throttle — the Circuit DNA idea. Speed, RPM and gear in the same segment are strongly correlated, so their
credit is partly interchangeable.
""")
with st.expander("Full global ranking (all 273 features)"):
    st.dataframe(shap_df.assign(meaning=[describe(f)[0] for f in shap_df["feature"]]), width="stretch",
                 hide_index=True, height=380)

section("Where on the lap does the model look? (segment → position on the track)")
seg_df = R["shap_segments"].reindex(CIRCUITS)
seg_df.columns = seg_df.columns.astype(int)
fig = go.Figure(go.Heatmap(z=seg_df.values, x=seg_df.columns, y=seg_df.index,
                           colorscale=[[0, "#15161B"], [0.5, "#7A1410"], [1, "#FF2A1F"]],
                           colorbar=dict(title="mean |SHAP|", thickness=10)))
plot_style(fig, height=300, title="Mean |SHAP| of all 5 features of each segment, for each circuit's score",
           xaxis=dict(title="segment (1 = start of lap; segment i covers (i−1)/50 … i/50 of the lap)"),
           yaxis=dict(autorange="reversed"))
chart(fig)
x1, x2 = st.columns([1, 1.4], gap="large")
with x1:
    circuit = st.selectbox("Show segment importance on the track", CIRCUITS, index=1)
    chart(outline_figure(circuit, seg_df.loc[circuit], height=380,
                         title=f"{circuit}: importance for the '{circuit}' score"))
    st.caption("Mapping: segment i = relative distance [(i−1)/50, i/50); a track point at relative distance r belongs "
               "to segment floor(r·50)+1. The outline comes from one 2024 lap, so positions are approximate.")
with x2:
    section(f"Most important features for {circuit}")
    col = f"mean_abs_shap_{circuit}"
    top_c = shap_df.nlargest(10, col)[["feature", col]]
    st.dataframe(pd.DataFrame({"feature": top_c["feature"], "meaning": [describe(f)[0] for f in top_c["feature"]],
                               "mean |SHAP|": top_c[col].round(4)}), width="stretch", hide_index=True)

section("Local explanation of one real 2025 sample lap")
samples = R["samples"]
pick = st.selectbox("Sample lap", samples.index, format_func=lambda i: sample_label(samples.loc[i]), key="xai_pick")
local = run_prediction(pd.read_csv(SAMPLES / samples.loc[pick, "file"]))
l1, l2 = st.columns([1.4, 1], gap="large")
with l1:
    chart(explanation_figure(local["explanation"], local["prediction"], top=12))
with l2:
    tab = local["explanation"]
    base = float(np.ravel(EXPLAINER.expected_value)[list(ARTIFACT["pipeline"].classes_).index(local["prediction"])])
    st.markdown(f"**Prediction:** {local['prediction']} (model score {local['scores'].iloc[0]:.2f}) · "
                f"**recorded:** {samples.loc[pick, 'Circuit']}")
    st.markdown(f"**Additivity check:** base value {base:.3f} + Σ SHAP {tab['shap'].sum():+.3f} = "
                f"**{base + tab['shap'].sum():.3f}** = model score {local['scores'].iloc[0]:.3f}")
    st.markdown(explanation_sentences(local["explanation"], local["prediction"], n=5))
    chart(outline_figure(local["prediction"], local["segments"], height=300, title="Evidence along the lap"))
callout("SHAP explains the <b>model</b>, not the physics: 'segment 10 speed supports Monza' means the forest uses that "
        "value as evidence for Monza, not that the speed causes the circuit. A feature with a large SHAP value may also "
        "stand in for correlated neighbours.", "teal")

with st.expander("Possible bias in these explanations (training-data composition)"):
    st.markdown(
        "Counted on the 1,899 laps of 2022–2024 used by the final model (`data/processed/lap_features.csv.gz`):\n\n"
        "- **Session mix differs by circuit:** all 302 Silverstone 2022 laps and all 232 Spa 2024 laps are practice "
        "laps; all other circuit-seasons are qualifying-type. Part of what SHAP shows for these two circuits was "
        "learned from practice driving.\n"
        "- **Unequal class shares** (Silverstone 23.3 % … Suzuka 11.7 %): SHAP starts from each class's base value, "
        "so explanations of different classes do not start from the same point.\n"
        "- **Unequal driver and team shares:** top teams reach Q3 and drive more laps (Mercedes 249 vs Kick Sauber "
        "42; the top 5 of 26 drivers have 32 % of the laps), so the fingerprints lean towards fast drivers' lines.\n"
        "- **One car era, dry maximum-attack laps:** explanations for race laps, wet laps or other regulations are "
        "untested.")

section("Notebook figures")
a, b = st.columns(2)
with a:
    notebook_figure("18_shap_global.png", "Global SHAP importance")
    notebook_figure("21_shap_beeswarm_monaco.png", "SHAP beeswarm for the Monaco score")
with b:
    notebook_figure("19_shap_segments.png", "SHAP by segment")
    notebook_figure("22_local_Monaco.png", "Local explanation (waterfall) of a Monaco test lap")
evidence(nb="3.9", files=["results/shap_global.csv", "results/shap_segment_by_circuit.csv", "docs/FINAL_AUDIT.md §10"],
         code="src/predict.py · make_explainer(), explain_lap(), segment_importance()")

