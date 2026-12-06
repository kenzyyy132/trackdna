"""GridSearchCV: grids, all 88 configurations, default vs tuned, the DT and RF lessons."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (MODEL_COLORS, RED, callout, chart, evidence, load_results, load_review, notebook_figure,
                             page_title, parse_params, plot_style, qa, section)

R, V = load_results(), load_review()
GRIDS = {
    "KNN": {"n_neighbors": [1, 3, 5, 7, 11, 15], "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"]},
    "Decision Tree": {"criterion": ["gini", "entropy"], "max_depth": [None, 5, 10, 20], "min_samples_split": [2, 10],
                      "min_samples_leaf": [1, 5]},
    "Random Forest": {"n_estimators": [100, 300], "max_depth": [None, 15], "min_samples_split": [2, 5],
                      "min_samples_leaf": [1, 3], "max_features": ["sqrt", "log2"]},
}
FILES = {"KNN": "grid_knn", "Decision Tree": "grid_decision_tree", "Random Forest": "grid_random_forest"}
page_title("Chapter 12", "Hyperparameter tuning with GridSearchCV",
           "Every one of the 88 configurations that were tried — and why tuning did not change the final choice.")
qa("Systematic search over hyperparameter combinations, each scored with the same season cross-validation.",
   "Default settings are not always the best; tuning tests whether other settings generalise better.",
   "GridSearchCV(make_pipeline(name), grid, cv=season_cv, scoring=accuracy/precision/recall/F1, refit='f1_macro') on "
   "2022–2023; the tuned model is then checked on 2024.",
   "KNN 24 · Decision Tree 32 · Random Forest 32 candidates. Tuned KNN reaches 1.000; all 32 RF candidates tie at "
   "1.000; the tuned DT improves CV but gets worse on 2024.",
   "With only two folds, a higher CV score is not automatically a better model — the default RF was kept by the "
   "pre-defined tie-break.")

c1, c2 = st.columns(2, gap="large")
with c1:
    section("Parameter vs hyperparameter")
    st.markdown("""
- **Parameters** are learned from the data during `fit` — e.g. the split thresholds of a tree (242.26 km/h at
  segment 22) or the stored laps of KNN.
- **Hyperparameters** are chosen *before* training and control how the model learns — e.g. `n_neighbors`,
  `max_depth`, `n_estimators`.
- **Default** = scikit-learn's built-in values; **tuned** = the GridSearchCV refit choice.
""")
with c2:
    section("How GridSearchCV works")
    st.markdown("""
1. Build every combination of the grid (Cartesian product).
2. For each combination, run the season CV: fit on one season, score the other, for both folds.
3. Average the fold scores → `mean_test_f1_macro`, rank all candidates (ties share rank 1).
4. Refit the best candidate on all training data (`refit="f1_macro"`); with ties, the first candidate in grid order
   is chosen.
""")
st.code('''search = GridSearchCV(make_pipeline(name), param_grids[name], cv=season_cv, scoring=SCORING,
                      refit="f1_macro", n_jobs=1, return_train_score=True)
search.fit(X_train, y_train)''', language="python")

section("The exact grids")
st.dataframe(pd.DataFrame([{"model": m, "hyperparameter": k, "values": str(v), "n values": len(v)}
                           for m, g in GRIDS.items() for k, v in g.items()]), width="stretch", hide_index=True)
st.markdown("Candidates: KNN 6 × 2 × 2 = **24**, Decision Tree 2 × 4 × 2 × 2 = **32**, Random Forest "
            "2 × 2 × 2 × 2 × 2 = **32** → **88 configurations**, each evaluated on 2 folds.")

section("Explore all 88 configurations")
m = st.radio("Model", list(FILES), horizontal=True)
g = V[FILES[m]].copy()
params = g["params"].apply(parse_params).apply(pd.Series)
table = pd.concat([params, g[["split0_test_f1_macro", "split1_test_f1_macro", "mean_test_f1_macro",
                              "std_test_f1_macro", "rank_test_f1_macro", "mean_test_accuracy", "mean_train_f1_macro",
                              "mean_fit_time"]]], axis=1)
table = table.rename(columns={"split0_test_f1_macro": "fold 1 F1 (2023→2022)", "split1_test_f1_macro":
                              "fold 2 F1 (2022→2023)", "mean_test_f1_macro": "mean CV F1", "std_test_f1_macro": "SD",
                              "rank_test_f1_macro": "rank", "mean_test_accuracy": "mean CV accuracy",
                              "mean_train_f1_macro": "mean train F1", "mean_fit_time": "fit time (s)"})
best = V["appendix_grid_best"].set_index("model").loc[m]
show_ties = st.toggle("Only candidates tied at rank 1")
view = table[table["rank"] == 1] if show_ties else table
st.dataframe(view.sort_values(["rank"]).style.format({c: "{:.4f}" for c in table.columns if "F1" in c or c in
                                                      ("SD", "mean CV accuracy")} | {"fit time (s)": "{:.3f}"}),
             width="stretch", hide_index=True, height=380)
st.markdown(f"**{m}:** best mean CV F1 **{best['best mean CV F1']}** · **{int(best['candidates tied at best'])} of "
            f"{int(best['candidates'])}** candidates tied at the best score · the default ranks "
            f"**{int(best['default rank'])}** (default CV F1 {best['default mean CV F1']}) · worst candidate "
            f"{best['worst candidate F1']:.4f} · refit choice `{parse_params(best['best params (refit choice)'])}`.")
hp = st.selectbox("Effect of one hyperparameter", list(GRIDS[m]))
eff = table.groupby(table[hp].astype(str))["mean CV F1"].agg(["mean", "min", "max"]).reset_index()
fig = go.Figure(go.Bar(x=eff[hp], y=eff["mean"], marker_color=MODEL_COLORS[m], text=[f"{v:.4f}" for v in eff["mean"]],
                       textposition="outside", error_y=dict(type="data", symmetric=False,
                                                            array=eff["max"] - eff["mean"],
                                                            arrayminus=eff["mean"] - eff["min"])))
plot_style(fig, height=320, title=f"{m}: mean CV macro F1 by {hp} (bars = mean over the other settings, whiskers = "
                                   "min–max)", yaxis=dict(title="mean CV macro F1",
                                                          range=[max(0, eff['min'].min() - 0.02), 1.01]),
           xaxis=dict(title=hp))
chart(fig)

section("Default vs tuned")
dvt = V["appendix_default_vs_tuned"]
st.dataframe(dvt, width="stretch", hide_index=True)
fig = go.Figure()
for stage, color in [("Default", "#4A4B55"), ("Tuned", RED)]:
    sub = dvt[dvt["stage"] == stage]
    fig.add_trace(go.Bar(x=[f"{x}<br>CV F1" for x in sub["model"]], y=sub["CV macro F1"], name=stage,
                         marker_color=color, text=[f"{v:.4f}" for v in sub["CV macro F1"]], textposition="outside"))
    fig.add_trace(go.Bar(x=[f"{x}<br>2024 F1" for x in sub["model"]], y=sub["2024 macro F1"], name=stage,
                         showlegend=False, marker_color=color, text=[f"{v:.4f}" for v in sub["2024 macro F1"]],
                         textposition="outside"))
plot_style(fig, height=380, barmode="group", title="Default vs tuned: season-CV and 2024 validation macro F1",
           yaxis=dict(range=[0.94, 1.01], title="macro F1"))
chart(fig)

a, b = st.columns(2, gap="large")
with a:
    section("Decision Tree: tuned CV improved, 2024 got worse")
    d = dvt.set_index(["model", "stage"])
    dd, dt = d.loc[("Decision Tree", "Default")], d.loc[("Decision Tree", "Tuned")]
    st.markdown(f"""
| | default | tuned (entropy) |
|---|---|---|
| season-CV macro F1 | {dd['CV macro F1 (mean ± SD)']} | **{dt['CV macro F1 (mean ± SD)']}** |
| 2024 macro F1 | **{dd['2024 macro F1']:.4f}** | {dt['2024 macro F1']:.4f} |
| 2024 errors | **{int(dd['2024 errors'])}** | {int(dt['2024 errors'])} |

The tuned tree was chosen because it scored higher on two folds — but on a third season it made more errors. With only
two folds and 16 tied candidates, the CV gain is within the noise of a single unstable tree. **Lesson:** a tuned
score is a selection on the validation folds; it needs an independent check (here: 2024).
""")
with b:
    section("Random Forest: 32 ties — why the default was kept")
    st.markdown("""
All **32** Random Forest candidates reach 1.000 mean CV macro F1, the default included (rank 1). The refit choice
(`max_depth=None, max_features="sqrt", min_samples_leaf=1, min_samples_split=2, n_estimators=100`) is simply the first
tied candidate in grid order — it equals the default settings.

The final selection rule (fixed in advance) was: highest 2024 macro F1 → higher season-CV macro F1 → **default before
tuned** → faster fit. Default RF, tuned RF and tuned KNN all tie at 1.000, so the **default Random Forest** was locked.
""")
    callout("Random Forest is <b>not</b> uniquely superior on this evidence: tuned KNN and every RF candidate achieved the "
            "same development accuracy. The choice is a documented tie-break plus practical reasons (no scaling, robust "
            "to correlated features, exact SHAP).", "red")
notebook_figure("A06_grid_parameter_effects.png", "Effect of each hyperparameter (appendix)")
notebook_figure("A07_default_vs_tuned.png", "Default vs tuned (appendix)")
evidence(nb="3.3, 3.4", appendix="7", files=["results/academic_review/grid_*.csv", "results/model_comparison.csv"])
