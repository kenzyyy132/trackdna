"""Final comparison and evaluation of the locked model on the 2025 season."""
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import beta

from showcase.common import (CIRCUITS, GREY, RED, ROOT, callout, chart, evidence, kpis, load_results,
                             load_review, model, notebook_figure, page_title, plot_style, qa, section)

ARTIFACT, _ = model()
R, V = load_results(), load_review()
TM = R["metrics"]["test_metrics"]
page_title("Chapter 14", "Final comparison & evaluation",
           "The locked Random Forest on the untouched 2025 season — the result, and how much it can be trusted.")
qa("The single evaluation of the locked model on the 2025 test season, compared with baselines and the other "
   "development candidates.",
   "Only a season never used for any decision gives an honest estimate of performance on new data.",
   "The default Random Forest (selected on 2022–2024 evidence) was refit on 2022–2024 and then evaluated on the 620 "
   "test laps, with every decision locked beforehand (main notebook §3.5–3.6).",
   f"{TM['test_laps'] - TM['errors']}/{TM['test_laps']} correct — accuracy, macro precision, recall, F1 and ROC-AUC "
   "all 1.000.",
   "A perfect score on correlated laps from 7 sessions is strong evidence, but not a guarantee.")
kpis([("Selected model", ARTIFACT["model_name"], f"{ARTIFACT['stage']} settings"),
      ("Test accuracy", f"{TM['accuracy']:.2%}", f"{TM['test_laps']} laps, season {ARTIFACT['test_season']}"),
      ("Macro F1", f"{TM['f1_macro']:.4f}", f"precision {TM['precision_macro']:.4f} · recall {TM['recall_macro']:.4f}"),
      ("ROC-AUC (OvR)", f"{TM['roc_auc_ovr_macro']:.4f}", "macro one-vs-rest"),
      ("Errors", f"{TM['errors']}", "misclassified test laps")])

section("Evaluation stages")
st.dataframe(R["stages"].style.format("{:.4f}"), width="stretch")
st.markdown('<span class="note">Training accuracy = laps the model has seen (optimistic). Season CV and 2024 validation '
            'were used to choose the model. The 2025 final test was run only after the model was locked and was never used for a decision (evaluation history: Preprocessing &amp; Split page).</span>',
            unsafe_allow_html=True)

section("Baselines and all candidates")
b1, b2 = st.columns([1, 1.25], gap="large")
with b1:
    st.markdown("**Simple baselines on the same 620 test laps**")
    # Display names only: the saved CSV keeps the notebook's original names. "Dummy" there is scikit-learn's
    # DummyClassifier (a rule-based baseline), not dummy data - renamed so it cannot be misread.
    bl = R["baselines"].replace({"model": {
        "Most frequent class (Dummy)": "Majority-class baseline",
        "Stratified random guess (Dummy)": "Random-guess baseline (class proportions)"}})
    st.dataframe(bl.style.format({"test accuracy": "{:.4f}", "test macro F1": "{:.4f}"}), width="stretch",
                 hide_index=True)
    fig = go.Figure(go.Bar(x=bl.iloc[:, 0], y=bl["test accuracy"], marker_color=[GREY, GREY, "#FFB800", RED],
                           text=[f"{v:.3f}" for v in bl["test accuracy"]], textposition="outside"))
    plot_style(fig, height=320, title="Test accuracy: baselines vs locked model", yaxis=dict(range=[0, 1.15],
                                                                                              title="accuracy"))
    chart(fig)
    st.caption("All four rows are evaluated on the same 620 real 2025 test laps (results/baselines.csv). The "
               "majority-class and random-guess baselines are scikit-learn DummyClassifier rules (they ignore the telemetry); a depth-3 "
               "tree on the 23 statistics shows what simple whole-lap statistics achieve.")
with b2:
    st.markdown("**Development candidates (selection evidence, before the test)**")
    show = R["comparison"][["model", "stage", "CV accuracy", "CV macro F1", "2024 accuracy", "2024 macro precision",
                            "2024 macro recall", "2024 macro F1", "fit seconds", "predict ms/lap", "complexity",
                            "best params"]]
    st.dataframe(show.style.format({c: "{:.4f}" for c in show.columns[2:10]}), width="stretch", hide_index=True)
    size = (ROOT / "models" / "track_dna_model.joblib").stat().st_size / 1024
    st.markdown(f"**Locked model size:** {size:.0f} KB (`models/track_dna_model.joblib`, full pipeline + metadata). "
                "**Selection rationale:** highest 2024 macro F1 → higher season-CV macro F1 → default before tuned → "
                "faster fit; default RF, tuned RF and tuned KNN tied at 1.000, the tie-break chose the default RF.")
    st.markdown("**Exploratory models (appendix §9, development only — not candidates):**")
    st.dataframe(V["appendix_exploratory_models"].query("role == 'exploratory'"), width="stretch", hide_index=True)

section("Metric definitions")
st.latex(r"\text{accuracy}=\frac{\#\text{correct}}{N}\qquad \text{precision}_c=\frac{TP_c}{TP_c+FP_c}\qquad "
         r"\text{recall}_c=\frac{TP_c}{TP_c+FN_c}")
st.latex(r"F1_c=\frac{2\,\text{precision}_c\,\text{recall}_c}{\text{precision}_c+\text{recall}_c}\qquad "
         r"\text{macro }F1=\frac{1}{6}\sum_{c=1}^{6}F1_c")
st.markdown("Macro averages weight all six circuits equally, so a small class (Bahrain) counts as much as a large one. "
            "ROC-AUC (one-vs-rest) measures how well the model *scores* rank each circuit's laps above the others "
            "(1.0 = perfect ranking).")

p1, p2 = st.columns([1.1, 1], gap="large")
with p1:
    section("Confusion matrix — 2025 test")
    cm = R["confusion"]
    fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale=[[0, "#15161B"], [1, RED]],
                               text=cm.values, texttemplate="%{text}", showscale=False))
    plot_style(fig, height=420, xaxis=dict(title="predicted"), yaxis=dict(title="true", autorange="reversed"))
    chart(fig)
with p2:
    section("Classification report")
    rep = R["report"].loc[CIRCUITS + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
    st.dataframe(rep.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}", "support": "{:.0f}"}),
                 width="stretch")
notebook_figure("15_confusion_matrix_roc.png", "Confusion matrix and one-vs-rest ROC curves (2025 test)")

section("Score reliability — 2025 test")
pr = R["predictions"]
r1, r2 = st.columns(2, gap="large")
with r1:
    fig = go.Figure(go.Histogram(x=pr["Top score"], marker_color="#00D2BE", xbins=dict(start=0, end=1.0001, size=0.05)))
    plot_style(fig, height=300, title="Top model score of each test lap", xaxis=dict(title="top model score"),
               yaxis=dict(title="laps"))
    chart(fig)
with r2:
    st.markdown("**The 8 least confident test laps** (lowest margin between first and second circuit)")
    st.dataframe(pr.nsmallest(8, "Margin")[["LapId", "Circuit", "Predicted", "Top score", "Runner-up",
                                            "Runner-up score", "Margin"]], width="stretch", hide_index=True)
st.caption("Scores are the share of the 100 trees voting for a circuit — not calibrated probabilities (main notebook "
           "§3.8.1).")

section("How much does 620/620 prove? — confidence and dependence")
n, k = TM["test_laps"], TM["test_laps"] - TM["errors"]
lap_bound = beta.ppf(0.025, k, n - k + 1)
st.markdown(f"""
The notebook's exact 95 % Clopper-Pearson interval for {k}/{n} is **[{lap_bound:.4f}, 1.0000]** — but it treats the 620
laps as **independent**. They are not: a driver produces several near-identical laps per session, and all 620 laps come
from **7 sessions** on **6 weekends**. Since no error occurred, the within-cluster correlation cannot be estimated, so a
conservative view counts clusters instead of laps (all units correct → lower bound 0.025^(1/n)):
""")
st.dataframe([{"unit of independence": u, "n": m, "95 % lower bound for accuracy": f"{0.025 ** (1 / m):.3f}"}
              for u, m in [("lap (notebook)", 620), ("driver-session", 140), ("session", 7), ("weekend", 6)]],
             width="stretch", hide_index=True)
callout("<b>Reading.</b> The model made no error on a full new season, across six circuits, 21 drivers and 140 "
        "driver-sessions. The effective evidence is closer to '140 driver-sessions on 6 weekends' than to '620 "
        "independent laps'. The lap-level interval is <b>not</b> an unconditional guarantee: it applies to these six "
        "very different circuits and to dry push laps (docs/FINAL_AUDIT.md §9).", "red")

section("Robustness checks (descriptive — run after locking, the model was not changed)")
st.dataframe(R["robustness"].fillna({"note": ""}).style.format({"accuracy": "{:.4f}"}, na_rep="—"), width="stretch",
             hide_index=True)
st.caption("The half-lap input is correctly rejected by the lap validation instead of producing a prediction.")
evidence(nb="3.5–3.8", files=["results/final_metrics.json", "results/test_predictions.csv", "results/baselines.csv",
                              "results/robustness.csv", "docs/FINAL_AUDIT.md §8–9"])

