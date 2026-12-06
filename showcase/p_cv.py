"""Cross-validation: season folds, per-fold scores, random-fold comparison."""
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (MODEL_COLORS, callout, chart, evidence, load_review, notebook_figure, page_title,
                             plot_style, qa, section)

V = load_review()
folds, per_fold, summary = V["appendix_fold_definition"], V["default_cv_folds"], V["appendix_default_summary"]
page_title("Chapter 11", "Cross-validation",
           "Estimating how well a model generalises to a season it has never seen — and why 2 season folds beat 5 "
           "random folds here.")
qa("Cross-validation (CV) repeatedly splits the training data into a part to fit on and a part to validate on, and "
   "averages the scores.",
   "One validation split gives one noisy number; CV gives several, plus a spread, and is the basis of GridSearchCV.",
   "LeaveOneGroupOut with groups = Season on the 2022–2023 training data → 2 folds: train 2023 → validate 2022, "
   "train 2022 → validate 2023.",
   "Default KNN 0.9983 ± 0.0003, Decision Tree 0.9794 ± 0.0206, Random Forest 1.0000 ± 0.0000 (accuracy).",
   "Random folds would overstate the Decision Tree (0.9992) because near-identical laps of one session land on both "
   "sides of the split.")

section("The exact folds")
st.dataframe(folds, width="stretch", hide_index=True)
st.markdown("**Overlap prevention:** each fold validates on a complete season, so every lap of a session — and every "
            "session — is on one side only (0 overlapping laps). Every fold contains all 6 circuits in training and "
            "validation (thanks to the wet-qualifying fallback).")
st.code('''season_cv = list(LeaveOneGroupOut().split(train, y_train, groups_train))   # groups = Season
cv = cross_validate(make_pipeline(name), X_train, y_train, cv=season_cv,
                    scoring={"accuracy": "accuracy", "precision_macro": "precision_macro",
                             "recall_macro": "recall_macro", "f1_macro": "f1_macro"},
                    return_train_score=True)''', language="python")
st.caption("Main notebook §2.4 (fold creation) and §3.2 (evaluate()). The imputer/scaler are re-fitted inside each "
           "training fold.")

section("Every fold of every default model")
pf = per_fold.copy()
pf["fold"] = pf["fold"].str.replace(r"\[np\.int64\((\d+)\)\]", r"\1", regex=True)
pf["gap (train − validation accuracy)"] = pf["train accuracy"] - pf["validation accuracy"]
required = pf[pf["model"].isin(["KNN", "Decision Tree", "Random Forest"])]
st.dataframe(required.round(4), width="stretch", hide_index=True)
fig = go.Figure()
for model_name in ["KNN", "Decision Tree", "Random Forest"]:
    sub = required[required["model"] == model_name]
    fig.add_trace(go.Bar(x=["fold 1: 2023→2022", "fold 2: 2022→2023"], y=sub["validation accuracy"], name=model_name,
                         marker_color=MODEL_COLORS[model_name], text=[f"{v:.4f}" for v in sub["validation accuracy"]],
                         textposition="outside"))
plot_style(fig, height=340, barmode="group", title="Validation accuracy per season fold (default models)",
           yaxis=dict(range=[0.9, 1.02], title="accuracy"), xaxis=dict(title="fold (train season → validation season)"))
chart(fig)

section("Mean ± SD and the train–validation gap")
st.dataframe(summary, width="stretch", hide_index=True)
st.markdown("""
**Reading.** Training accuracy is 1.0 for all three models on every fold (KNN finds the lap itself; fully grown trees
memorise). The gap to validation shows overfitting: none for RF, tiny for KNN, and up to 0.041 for the Decision Tree,
whose fold 2 (train 2022 → validate 2023) drops to 0.9588. The SD summarises only **two** numbers — it is a rough
indication of stability, not a confidence interval.
""")
callout("Exploratory models (Logistic Regression, SVM) were evaluated on the same folds in the appendix; they are shown "
        "on the Algorithms page and are not part of the candidate comparison.", "teal")

section("Why 2 season folds instead of 5 random folds?")
schemes = V["appendix_cv_schemes"]
st.dataframe(schemes, width="stretch", hide_index=True)
fig = go.Figure()
for scheme, color in zip(schemes["CV scheme"].unique(), ["#E10600", "#9A9BA3", "#FFB800"]):
    sub = schemes[schemes["CV scheme"] == scheme]
    fig.add_trace(go.Bar(x=sub["model"], y=sub["mean accuracy"], name=scheme, marker_color=color,
                         text=[f"{v:.4f}" for v in sub["mean accuracy"]], textposition="outside"))
plot_style(fig, height=360, barmode="group", title="Mean CV accuracy by CV scheme (same 1,231 training laps)",
           yaxis=dict(range=[0.95, 1.01], title="mean accuracy"))
chart(fig)
st.markdown("""
- **5 random stratified folds** put laps of the same driver and session on both sides of the split. The Decision Tree
  then scores **0.9992** instead of **0.9794** — a higher number, but *weaker* evidence: it measures recognition of
  near-duplicate laps, not of a new season.
- **5 folds grouped by session** avoid duplicates, but some validation folds then contain only 2 circuits, which makes
  macro F1 unstable (KNN 0.8987 ± 0.2004).
- **2 season folds** match the real use case (a new season) and keep all 6 circuits in every fold.

**Limits of 2 folds:** only two estimates per model, so the SD is crude, and the two seasons share drivers, teams and
regulations. This is why the 2024 season was kept as an additional development validation, and why the final test is a
separate, later season.
""")
notebook_figure("A01_cv_schemes.png", "CV schemes compared")
notebook_figure("A02_fold_gaps.png", "Train–validation gap per fold")
evidence(nb="2.4, 3.2", appendix="4, 5", files=["results/academic_review/default_cv_folds.csv",
                                                 "results/academic_review/appendix_cv_schemes.csv",
                                                 "results/academic_review/cv_fold_assignment.csv"])
