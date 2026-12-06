"""Overfitting and development error analysis (out-of-fold predictions, DT threshold case study)."""
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, COLORS, MODEL_COLORS, RED, callout, chart, evidence, load_review,
                             notebook_figure, page_title, plot_style, qa, section)

V = load_review()
case = V["threshold_case"]
page_title("Chapter 13", "Overfitting & error analysis",
           "Where the models fail on development data — and what a single Decision Tree threshold teaches about "
           "generalisation.")
qa("A comparison of training, cross-validation and validation scores plus an analysis of every development error.",
   "A model that memorises training laps (overfitting) or misses patterns (underfitting) must be detected before the "
   "final test.",
   "Out-of-fold (OOF) predictions of the 2 season folds, confusion matrices, the 2024 validation errors and the "
   "decision paths of the Decision Tree (Academic Appendix §5–6).",
   "OOF errors: KNN 2, Decision Tree 21, Random Forest 0 (of 1,231 laps). 18 of the Decision Tree's 21 errors are "
   "2023 Spa laps sent to Suzuka by one speed threshold.",
   "Training accuracy is always 1.0 — only the gap to unseen seasons reveals overfitting.")

c1, c2 = st.columns(2, gap="large")
with c1:
    section("Underfitting vs overfitting")
    st.markdown("""
- **Underfitting:** the model is too simple; training *and* validation scores are low (e.g. a tree with
  `max_depth=1–4` below).
- **Overfitting:** the model memorises the training laps; training score high, validation score clearly lower.
- **Gap** = training score − validation score. A small gap with a high validation score is the goal.
""")
with c2:
    section("Train vs season CV vs 2024 validation (default models)")
    s = V["default_cv_summary"]
    s = s[~s["exploratory"]]
    fig = go.Figure()
    for col, color in [("train accuracy (full 2022-23 fit)", "#4A4B55"), ("CV accuracy mean", "#FFB800"),
                       ("2024 accuracy", RED)]:
        fig.add_trace(go.Bar(x=s["model"], y=s[col], name=col, marker_color=color,
                             text=[f"{v:.4f}" for v in s[col]], textposition="outside"))
    plot_style(fig, height=320, barmode="group", yaxis=dict(range=[0.9, 1.02], title="accuracy"))
    chart(fig)
st.dataframe(s.drop(columns=["exploratory"]).round(4), width="stretch", hide_index=True)

section("Complexity curve — where a single tree under- and overfits")
dc = V["appendix_dt_depth_curve"]
x = dc["max_depth"].fillna(12)
fig = go.Figure([go.Scatter(x=x, y=dc["train macro F1"], name="train", line=dict(color="#9A9BA3"), mode="lines+markers"),
                 go.Scatter(x=x, y=dc["validation macro F1"], name="season-CV validation", line=dict(color=RED),
                            mode="lines+markers", error_y=dict(type="data", array=dc["validation SD"]))])
plot_style(fig, height=340, title="Decision Tree: macro F1 vs max_depth (x = 12 stands for unlimited depth)",
           xaxis=dict(title="max_depth"), yaxis=dict(title="macro F1"))
chart(fig)
st.markdown("Depth 1–4: both curves low → **underfitting**. From depth 5 the training score is 1.0 and validation "
            "stays at 0.969 → the remaining gap (0.031) is **overfitting / instability**, not lack of capacity.")

section("Out-of-fold predictions (each training lap predicted by the fold model that did not see it)")
st.dataframe(V["appendix_oof_summary"], width="stretch", hide_index=True)
m = st.radio("Confusion matrix", ["knn", "decision_tree", "random_forest"], horizontal=True,
             format_func=lambda k: {"knn": "KNN", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}[k])
cm = V[f"appendix_oof_confusion_{m}"].set_index("true").reindex(CIRCUITS)[CIRCUITS]
fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale=[[0, "#15161B"], [0.02, "#3A1414"],
                                                                                 [1, RED]],
                           text=cm.values, texttemplate="%{text}", showscale=False))
plot_style(fig, height=420, title="OOF confusion matrix (rows = true circuit, columns = predicted)",
           xaxis=dict(title="predicted"), yaxis=dict(title="true", autorange="reversed"))
chart(fig)
st.markdown("**Per-circuit OOF F1**")
st.dataframe(V["appendix_oof_per_class_f1"].round(4), width="stretch", hide_index=True)
with st.expander(f"All {len(V['appendix_oof_errors'])} misclassified development laps (OOF) + the 2024 validation "
                 "error"):
    st.dataframe(V["appendix_oof_errors"], width="stretch", hide_index=True)
    st.markdown("**2024 validation (default models trained on 2022–2023):**")
    st.dataframe(V["appendix_valid_2024_errors"], width="stretch", hide_index=True)
    st.caption("KNN: 2 Silverstone laps → Bahrain (one a 2022 practice lap). Random Forest: 0 errors.")

section(f"Case study — one threshold, {case['feature']} ≤ {case['threshold']}")
shift = V["appendix_dt_threshold_shift"]
fig = go.Figure()
for _, r in shift.iterrows():
    fig.add_trace(go.Box(name=f"{r['Circuit']} {int(r['Season'])}", q1=[r["min"]], median=[r["median"]],
                         q3=[r["max"]], lowerfence=[r["min"]], upperfence=[r["max"]],
                         marker_color=COLORS[r["Circuit"]]))
fig.add_hline(y=case["threshold"], line=dict(color="white", dash="dash"),
              annotation_text=f"tree threshold {case['threshold']} km/h (learned on 2022)", annotation_position="top left")
plot_style(fig, height=380, showlegend=False, title=f"{case['feature']}: min – median – max per circuit and season",
           yaxis=dict(title="mean speed in segment 30 (km/h)"))
chart(fig)
st.dataframe(shift.round(2), width="stretch", hide_index=True)
spa22, spa23 = shift.iloc[0], shift.iloc[1]
st.markdown(f"""
**What happened ({case['fold']}).** Trained on 2022, the default tree separated Spa from Suzuka with
`{case['feature']} ≤ {case['threshold']}` → Suzuka. In 2022 every Spa lap was above it (minimum
{spa22['min']:.2f} km/h — a margin of only {spa22['min'] - case['threshold']:.2f} km/h), and every Suzuka lap below
it. In 2023 the Spa laps were slower in that segment (median {spa23['median']:.2f} vs {spa22['median']:.2f} km/h):
{spa23['share <= 285.25']:.1%} of them fell below the threshold and were sent to Suzuka. This explains 18 of the tree's
21 OOF errors.

**Lesson.** A single tree draws one hard boundary, learned with a tiny margin, on one feature. A small shift between
seasons is enough to cross it. The Random Forest averages 100 trees that use different features and thresholds, so one
shifted feature cannot flip the decision — consistent with its 0 OOF errors. (We describe the model's behaviour; we do
not claim a physical cause for the slower 2023 segment.)
""")
notebook_figure("A05_dt_error_season_shift.png", "Season shift behind the Decision Tree errors (appendix)")
callout("<b>Limits of this analysis:</b> 2 folds and 1,231 laps from 14 sessions; laps within a session are "
        "correlated, so 21 errors are not 21 independent events — most come from one session (2023 Spa qualifying).")
evidence(appendix="5.3, 5.4, 6", files=["results/academic_review/appendix_oof_*.csv",
                                         "results/academic_review/appendix_dt_threshold_shift.csv",
                                         "results/academic_review/appendix_threshold_case.json"])
