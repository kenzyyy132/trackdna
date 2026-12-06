"""Algorithm encyclopedia: KNN, Decision Tree, Random Forest (+ clearly separated exploratory LR / SVM)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from showcase.common import (CIRCUITS, COLORS, MODEL_COLORS, RED, callout, chart, evidence, flow, load_dev_features,
                             load_results, load_review, model, page_title, parse_params, plot_style, qa, section)

ARTIFACT, _ = model()
R, V = load_results(), load_review()
comp = R["comparison"].set_index(["model", "stage"])
runtime = V["appendix_runtime"].set_index("model")
gaps = V["appendix_default_summary"].set_index("model")
grid_best = V["appendix_grid_best"].set_index("model")

page_title("Chapter 10", "Algorithm encyclopedia",
           "The three required algorithms — how they work, why we chose them, and how they actually performed.")
qa("Three meaningfully different classifiers: a distance-based method (KNN), a single rule-based model (Decision "
   "Tree) and an ensemble (Random Forest).",
   "The course requires three researched algorithms; comparing different model families shows whether the "
   "fingerprint is learnable in general or only by one method.",
   "scikit-learn Pipelines with the same features, folds and selection rule (main notebook §3.1–3.4).",
   "Default RF, tuned RF and tuned KNN all reach 1.000 on season CV and 2024 validation; the Decision Tree is the "
   "weakest and least stable.",
   "The data is easy for distance- and ensemble-based methods once the Circuit DNA features exist; a single tree "
   "depends on a few thresholds.")


def defaults(est):
    keep = {"KNN": ["n_neighbors", "weights", "metric", "p", "algorithm", "leaf_size"],
            "Decision Tree": ["criterion", "max_depth", "min_samples_split", "min_samples_leaf", "max_features",
                              "splitter", "random_state"],
            "Random Forest": ["n_estimators", "criterion", "max_depth", "min_samples_split", "min_samples_leaf",
                              "max_features", "bootstrap", "random_state", "n_jobs"]}[est[0]]
    params = est[1].get_params()
    return pd.DataFrame({"parameter": keep, "default value": [str(params[k]) for k in keep]})


def results_table(name):
    d, t = comp.loc[(name, "Default")], comp.loc[(name, "Tuned")]
    return pd.DataFrame({
        "": ["train accuracy (2022–23)", "season-CV accuracy", "season-CV macro F1", "2024 accuracy", "2024 macro F1",
             "fit seconds", "predict ms/lap", "complexity"],
        "default": [f"{d['train accuracy']:.4f}", f"{d['CV accuracy']:.4f}", f"{d['CV macro F1']:.4f}",
                    f"{d['2024 accuracy']:.4f}", f"{d['2024 macro F1']:.4f}", f"{d['fit seconds']:.3f}",
                    f"{d['predict ms/lap']:.3f}", d["complexity"]],
        "tuned": [f"{t['train accuracy']:.4f}", f"{t['CV accuracy']:.4f}", f"{t['CV macro F1']:.4f}",
                  f"{t['2024 accuracy']:.4f}", f"{t['2024 macro F1']:.4f}", f"{t['fit seconds']:.3f}",
                  f"{t['predict ms/lap']:.3f}", t["complexity"]]})


INFO = {
    "KNN": dict(
        est=("KNN", KNeighborsClassifier(), "sklearn.neighbors.KNeighborsClassifier"),
        definition="K-Nearest Neighbors stores all training laps. A new lap is compared with every stored lap; the "
                   "*k* closest laps vote for the circuit.",
        how="1. scale every feature (StandardScaler)  2. compute the distance from the new lap to every training "
            "lap  3. take the k nearest  4. majority vote (uniform) or distance-weighted vote.",
        math=[r"d_{\text{euclid}}(a,b)=\sqrt{\textstyle\sum_{i=1}^{273}(a_i-b_i)^2}",
              r"d_{\text{manhattan}}(a,b)=\textstyle\sum_{i=1}^{273}|a_i-b_i|",
              r"\hat y=\arg\max_c \sum_{j\in N_k(x)} w_j\,[y_j=c],\quad w_j=1 \text{ or } 1/d_j"],
        why="Laps of the same circuit have similar fingerprints, so they should be neighbours in feature space.",
        strengths="simple, no training phase, naturally multiclass, easy to explain with real neighbouring laps",
        limits="needs scaling; prediction compares with all 1,231 stored laps; sensitive to k and to irrelevant "
               "features; distances lose meaning in very high dimensions",
        hyper="n_neighbors, weights, metric",
        prep="median imputer + **StandardScaler** (fitted on the training fold)"),
    "Decision Tree": dict(
        est=("Decision Tree", DecisionTreeClassifier(random_state=42), "sklearn.tree.DecisionTreeClassifier"),
        definition="A Decision Tree learns a sequence of yes/no questions (decision nodes) such as "
                   "'segment_22_mean_speed ≤ 242.26?' until it reaches a leaf that predicts a circuit.",
        how="At each node the split (feature + threshold) that makes the child nodes purest is chosen; splitting "
            "continues until the leaves are pure or a limit (max_depth, min_samples_*) is reached.",
        math=[r"\text{Gini}(t)=1-\textstyle\sum_{c} p_{c}^2",
              r"\text{Entropy}(t)=-\textstyle\sum_{c} p_{c}\log_2 p_{c}",
              r"\Delta=I(\text{parent})-\tfrac{n_L}{n}I(L)-\tfrac{n_R}{n}I(R)\ \text{(maximised)}"],
        why="A few speed / brake checks at specific lap positions could separate circuits, giving readable rules.",
        strengths="readable rules, no scaling, very fast prediction",
        limits="a deep tree memorises training laps (overfitting); unstable — a small shift between seasons can send "
               "a lap down the wrong branch (see the threshold case study)",
        hyper="criterion, max_depth, min_samples_split, min_samples_leaf",
        prep="median imputer only (no scaling needed)"),
    "Random Forest": dict(
        est=("Random Forest", RandomForestClassifier(random_state=42, n_jobs=-1),
             "sklearn.ensemble.RandomForestClassifier"),
        definition="A Random Forest is an ensemble of many decision trees. Each tree sees a bootstrap sample of the "
                   "training laps and a random subset of features at each split; the forest averages the trees' "
                   "class votes.",
        how="1. draw a bootstrap sample (with replacement) for each of 100 trees  2. grow each tree, trying only "
            "√273 ≈ 16 random features per split  3. predict: every tree votes, the class with the largest share wins.",
        math=[r"\text{score}_c(x)=\tfrac{1}{T}\textstyle\sum_{t=1}^{T} p_{t,c}(x)\quad(T=100\ \text{trees})",
              r"\hat y=\arg\max_c\ \text{score}_c(x)",
              r"\text{features per split}=\lfloor\sqrt{273}\rfloor=16"],
        why="Many fingerprint features are correlated; random feature subsets make the trees diverse and averaging "
            "reduces variance → better generalisation to new seasons. Exact SHAP explanations exist for trees.",
        strengths="accurate, robust to noise and outliers, no scaling, exact TreeSHAP explanations",
        limits="less readable than one tree; larger model; scores are vote shares, not calibrated probabilities",
        hyper="n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features",
        prep="median imputer only (no scaling needed)"),
}

tabs = st.tabs(["K-Nearest Neighbors", "Decision Tree", "Random Forest", "Side by side", "Exploratory: LR & SVM"])
for tab, name in zip(tabs[:3], ["KNN", "Decision Tree", "Random Forest"]):
    info = INFO[name]
    with tab:
        a, b = st.columns([1.25, 1], gap="large")
        with a:
            st.markdown(f"**Definition.** {info['definition']}")
            st.markdown(f"**How it works.** {info['how']}")
            for m in info["math"]:
                st.latex(m)
            st.markdown(f"**Why we chose it.** {info['why']}")
            st.markdown(f"**Strengths.** {info['strengths']}  \n**Limitations.** {info['limits']}")
            st.markdown(f"**Preprocessing.** {info['prep']}  \n**Tuned hyperparameters.** `{info['hyper']}`")
        with b:
            st.markdown(f"**Actual default hyperparameters** (`{info['est'][2]}().get_params()`, scikit-learn "
                        f"{ARTIFACT['versions']['sklearn']})")
            st.dataframe(defaults(info["est"]), width="stretch", hide_index=True)
            st.markdown("**Best tuned setting (GridSearchCV refit choice)**")
            st.code(str(parse_params(grid_best.loc[name, "best params (refit choice)"])), language="python")
            st.caption(f"{int(grid_best.loc[name, 'candidates tied at best'])} of "
                       f"{int(grid_best.loc[name, 'candidates'])} candidates tied at the best mean CV macro F1 "
                       f"({grid_best.loc[name, 'best mean CV F1']}).")
        st.markdown("**Actual results** (models trained on 2022–2023; results/model_comparison.csv)")
        st.dataframe(results_table(name), width="stretch", hide_index=True)
        g = gaps.loc[name]
        st.markdown(f"**Overfitting check:** training accuracy {g['train accuracy (mean of folds)']:.1f} on every fold; "
                    f"mean train–validation gap **{g['mean gap (accuracy)']:.4f}**, largest fold gap "
                    f"{g['largest fold gap']:.4f}. **Runtime** (appendix §9.5, one run): fit "
                    f"{runtime.loc[name, 'fit on 1,231 laps (s)']:.3f} s, one lap incl. feature extraction "
                    f"{runtime.loc[name, 'predict ONE lap + extraction (ms)']:.0f} ms.")

        if name == "KNN":
            st.markdown("**Visual: the k nearest laps** — two standardised whole-lap features of real development laps, "
                        "a query lap and its 15 nearest neighbours in this 2-D view (the real model uses all 273 "
                        "features).")
            dev = load_dev_features()
            xs = dev[["speed_mean", "braking_pct"]].to_numpy()
            z = (xs - xs.mean(0)) / xs.std(0)
            hits = np.flatnonzero(dev["LapId"].to_numpy() == "2023_Silverstone_Qualifying_HUL_10")
            q = int(hits[0]) if len(hits) else 0
            d = np.sqrt(((z - z[q]) ** 2).sum(1))
            nn = np.argsort(d)[1:16]
            fig = go.Figure()
            for c in CIRCUITS:
                m = (dev["Circuit"] == c).to_numpy()
                fig.add_trace(go.Scattergl(x=z[m, 0], y=z[m, 1], mode="markers", name=c,
                                           marker=dict(color=COLORS[c], size=4, opacity=0.35)))
            fig.add_trace(go.Scatter(x=z[nn, 0], y=z[nn, 1], mode="markers", name="15 nearest",
                                     marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="white", width=1.5))))
            fig.add_trace(go.Scatter(x=[z[q, 0]], y=[z[q, 1]], mode="markers", name="query lap",
                                     marker=dict(symbol="x", size=14, color="white")))
            plot_style(fig, height=420, title="Standardised mean speed vs braking share — query lap and neighbours",
                       xaxis=dict(title="speed_mean (z-score)"), yaxis=dict(title="braking_pct (z-score)"))
            chart(fig)
            votes = dev.iloc[nn]["Circuit"].value_counts()
            st.caption(f"Query: {dev.iloc[q]['LapId']} · neighbour votes in this 2-D view: "
                       + ", ".join(f"{k} {v}" for k, v in votes.items())
                       + ". In 2-D the middle circuits overlap — with all 273 features the neighbours are clean.")
        elif name == "Decision Tree":
            st.markdown("**Visual: a real decision path** — how the default tree of CV fold 2 (trained on 2022) "
                        "routed a misclassified 2023 lap. Thresholds and lap values are the saved appendix output.")
            paths = V["appendix_dt_error_paths"]
            lap = st.selectbox("Lap", paths["LapId"].unique()[:8])
            p = paths[paths["LapId"] == lap]
            flow([(f"node {int(r.node)}", f"{r.feature} ≤ {r.threshold}?<br>lap value {r._7} → {r.went}")
                  for r in p.itertuples()] + [("leaf", f"predicted <b>{p['predicted'].iloc[0]}</b> (true "
                                                      f"{p['true'].iloc[0]})")])
            dc = V["appendix_dt_depth_curve"]
            x = dc["max_depth"].fillna(12)
            fig = go.Figure([go.Scatter(x=x, y=dc["train macro F1"], name="train (fold mean)", line=dict(color="#9A9BA3")),
                             go.Scatter(x=x, y=dc["validation macro F1"], name="validation (season CV)",
                                        line=dict(color=RED))])
            plot_style(fig, height=320, title="Decision Tree complexity curve (x = 12 stands for unlimited depth)",
                       xaxis=dict(title="max_depth"), yaxis=dict(title="macro F1"))
            chart(fig)
        else:
            st.markdown("**Visual: bagging and voting**")
            flow([("1,899 training laps", "2022–2024 (locked model)"),
                  ("100 bootstrap samples", "each tree sees a random sample with replacement"),
                  ("100 trees", "each split tries 16 random features of 273"),
                  ("Vote", "score per circuit = share of tree votes"),
                  ("Prediction", "circuit with the highest share")])
            f = ARTIFACT["pipeline"][-1]
            depths = [t.get_depth() for t in f.estimators_]
            st.markdown(f"**The locked forest:** {len(f.estimators_)} trees, {sum(t.tree_.node_count for t in f.estimators_):,} "
                        f"nodes, depth {min(depths)}–{max(depths)} (mean {np.mean(depths):.1f}), trained on "
                        f"{ARTIFACT['training_laps']:,} laps. (The 1,228-node figure in the comparison table is the "
                        "forest trained on 2022–2023 only.)")

with tabs[3]:
    section("Default vs tuned — all six configurations")
    show = R["comparison"][["model", "stage", "train accuracy", "CV accuracy", "CV macro F1", "2024 accuracy",
                            "2024 macro F1", "fit seconds", "predict ms/lap", "complexity", "best params"]]
    st.dataframe(show.style.format({c: "{:.4f}" for c in show.columns[2:9]}), width="stretch", hide_index=True)
    st.caption("Ordered by the pre-defined selection rule: highest 2024 macro F1 → higher season-CV macro F1 → default "
               "before tuned → faster fit. The first row is the selected (locked) model.")
    fig = go.Figure()
    for stage_name, color in [("Default", "#4A4B55"), ("Tuned", RED)]:
        sub = R["comparison"][R["comparison"]["stage"] == stage_name].set_index("model").reindex(
            ["KNN", "Decision Tree", "Random Forest"])
        fig.add_trace(go.Bar(x=sub.index, y=sub["CV macro F1"], name=f"{stage_name}", marker_color=color,
                             text=[f"{v:.4f}" for v in sub["CV macro F1"]], textposition="outside"))
    plot_style(fig, height=340, barmode="group", title="Season-CV macro F1 (2022–2023)",
               yaxis=dict(range=[0.9, 1.02], title="macro F1"))
    chart(fig)
    st.markdown("""
**Selection rationale.** Default RF, tuned RF and tuned KNN tie at 1.000 on both season CV and 2024 validation. The
rule fixed in advance breaks ties in favour of the **default** configuration (fewer choices made on the data), so the
**default Random Forest** was locked. This is a tie-break, not evidence that the Random Forest is uniquely superior:
on this validation, tuned KNN and every one of the 32 RF grid candidates scored the same.
""")

with tabs[4]:
    callout("<b>Exploratory only — not candidates.</b> Logistic Regression and SVM were run in the Academic Appendix "
            "§9 <i>after</i> the final evaluation, on development data only, to understand why the problem is so easy. "
            "They were never part of model selection and the locked model is unchanged.", "red")
    ex = V["appendix_exploratory_models"]
    st.dataframe(ex, width="stretch", hide_index=True)
    a, b = st.columns(2)
    with a:
        st.markdown("**SVM (RBF) C × gamma grid — season-CV macro F1**")
        st.dataframe(V["appendix_svm_grid"], width="stretch", hide_index=True)
    with b:
        st.markdown("**Logistic Regression regularisation (C) — season-CV macro F1**")
        st.dataframe(V["appendix_lr_c_grid"], width="stretch", hide_index=True)
    st.markdown("""
**What it means (appendix §9.6).** A linear model is also perfect on development data with the Circuit DNA features,
but not with the 23 statistics alone (0.990 on 2024) → the segment features make the six circuits almost linearly
separable. The SVM with the default `gamma="scale"` is slightly worse (0.991 CV); smaller gamma reaches 1.000. These
results describe the difficulty of the task, not a better model.
""")
evidence(nb="3.1–3.4", appendix="3, 5, 7, 9", files=["results/model_comparison.csv",
                                                       "results/academic_review/appendix_*.csv"])
