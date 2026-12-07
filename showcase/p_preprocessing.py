"""Preprocessing, season-aware split, integrity / leakage checks, incident disclosure."""
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, callout, chart, evidence, kpis, load_results, load_review, load_showcase,
                             model, page_title, plot_style, qa, section)

ARTIFACT, _ = model()
R, V, S = load_results(), load_review(), load_showcase()
O = S["overview"]["processed"]
page_title("Chapter 9", "Preprocessing & season-aware split",
           "How X and y are built, what the pipeline does to them, and how the data is split so that every score is "
           "measured on a season the model has never seen.")
qa("The definition of X and y, the preprocessing pipeline and the train / validation / test split by season.",
   "Wrong preprocessing or a random split would leak information and inflate the scores.",
   "X = 273 engineered features, y = Circuit; Pipeline(SimpleImputer(median) [+ StandardScaler for KNN] + model); "
   "train 2022–2023, validation 2024, test 2025 — decided before EDA.",
   f"Train {O['partition laps']['train']} laps · validation {O['partition laps']['validation']} · test "
   f"{O['partition laps']['test']}; 0 sessions in more than one partition; 0 duplicated laps.",
   "Generalisation must be measured across seasons; sessions are the real unit of independence.")

t1, t2, t3, t4 = st.tabs(["X, y & pipeline", "Season split", "Integrity & leakage checks", "Evaluation history"])
with t1:
    section("X and y")
    st.markdown(f"""
| | Definition | Shape (development data) |
|---|---|---|
| **X** | the 273 engineered features, in the fixed order stored in the model artifact | train {O['partition laps']['train']} × 273 · validation {O['partition laps']['validation']} × 273 |
| **y** | `Circuit` (6 text labels; scikit-learn handles text labels, no encoding needed) | train {O['partition laps']['train']} · validation {O['partition laps']['validation']} |
| **groups** | `Season` — used **only** to build the season folds, never as a feature | 2 values in training (2022, 2023) |
""")
    st.code('''train = data[data["Partition"] == "train"].reset_index(drop=True)
valid = data[data["Partition"] == "validation"].reset_index(drop=True)
y_train, y_valid = train["Circuit"], valid["Circuit"]
groups_train = train["Season"]   # used ONLY to build the season folds, never as a feature
forbidden = {"Circuit", "EventName", "SessionId", "LapId", "Driver", "Team", "Season", "LapTime_s", "SourceURL"}
assert not forbidden & set(cols), "metadata in features!"
assert X_check.isna().sum().sum() == 0 and np.isfinite(X_check.to_numpy()).all()''', language="python")
    section("The pipeline (identical preprocessing for every model)")
    st.code('''def make_pipeline(model_name, **params):
    # Same preprocessing for every model; only KNN gets a scaler.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "KNN":
        steps += [("scale", StandardScaler()), ("model", KNeighborsClassifier(**params))]
    elif model_name == "Decision Tree":
        steps += [("model", DecisionTreeClassifier(random_state=SEED, **params))]
    else:
        steps += [("model", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))]
    return Pipeline(steps)''', language="python")
    st.markdown(f"**Locked artifact pipeline:** `{ARTIFACT['pipeline']}`".replace("\n", " "))
    st.markdown("""
| Step | What | Why |
|---|---|---|
| **Imputation** | `SimpleImputer(strategy="median")` | the feature table has **0 missing values** (laps with insufficient telemetry were rejected); the imputer is a safety net for new data and is fitted on training folds only |
| **Scaling (KNN only)** | `StandardScaler`: z = (x − μ) / σ, μ and σ from the training fold | KNN uses distances; without scaling RPM (≈ 10,000) would dominate gear (≈ 5) |
| **No scaling for trees** | — | a tree splits one feature at a time on a threshold; rescaling a feature does not change the split order |
| **No encoding** | — | all inputs are numerical; the target stays as text labels |
| **No resampling** | — | class ratio 1.99 (development data) is moderate; macro F1 weights all classes equally |
""")
    callout("<b>Fit on training data only.</b> Because the imputer and scaler are <i>inside</i> the Pipeline, "
            "cross_validate and GridSearchCV re-fit them on each training fold and only <i>apply</i> them to the "
            "validation fold. Feature extraction itself is per-lap and uses no information from other laps, so it can "
            "safely run before splitting.", "teal")
    section("Class balance per partition")
    part = S["partition_class_counts"].set_index("Circuit").reindex(CIRCUITS)
    shares = (part / part.sum() * 100).round(1)
    st.dataframe(part.join(shares.add_suffix(" %")), width="stretch")
with t2:
    section("Timeline")
    st.markdown("""
<div class="timeline">
 <div class="season" style="background:#2A2B33">2022<small>training + CV fold</small></div>
 <div class="season" style="background:#2A2B33">2023<small>training + CV fold</small></div>
 <div class="season" style="background:#5A4A10">2024<small>development validation</small></div>
 <div class="season" style="background:#5A0A06">2025<small>final test — held out</small></div>
</div>""", unsafe_allow_html=True)
    kpis([("Train 2022–23", f"{O['partition laps']['train']:,}", f"{O['partition sessions']['train']} sessions · "
                                                                  f"{O['partition drivers']['train']} drivers"),
          ("Validation 2024", f"{O['partition laps']['validation']}", f"{O['partition sessions']['validation']} sessions "
                                                                      f"· {O['partition drivers']['validation']} drivers"),
          ("Test 2025", f"{O['partition laps']['test']}", f"{O['partition sessions']['test']} sessions · "
                                                         f"{O['partition drivers']['test']} drivers"),
          ("Locked model trained on", f"{ARTIFACT['training_laps']:,}", "laps of 2022–2024 (refit)")])
    st.markdown("""
| Data role | Meaning in TRACK DNA |
|---|---|
| **Training data** | 2022–2023: used to fit models and, inside it, the two season CV folds |
| **Cross-validation folds** | train on one season, validate on the other (2023→2022, 2022→2023) — used for tuning and model comparison |
| **Development validation** | 2024: a third, later season to check the chosen settings; used in the selection rule |
| **Final test** | 2025: held out until the model was locked; never used for any decision |
| **Final model refit** | after selection, the locked configuration (default Random Forest) was refit on all development data 2022–2024 (1,899 laps), as is standard practice, before the single test evaluation |
""")
    section("Partition sizes per circuit")
    fig = go.Figure()
    for p, color in [("train", "#4A4B55"), ("validation", "#FFB800"), ("test", "#E10600")]:
        fig.add_trace(go.Bar(x=part.index, y=part[p], name=p, marker_color=color, text=part[p], textposition="outside"))
    plot_style(fig, height=340, barmode="group", title="Laps per circuit in each partition",
               yaxis=dict(title="laps"), xaxis=dict(title="circuit"))
    chart(fig)
    section("Why not a random split?")
    st.markdown("""
Laps of the same driver in the same session are **near-identical** (same car, same conditions, minutes apart). With a
random split, almost every test lap would have a "twin" in the training data, so the score would measure memorisation,
not generalisation to new conditions. The real use case — recognising a lap from a session the model has never seen —
is reproduced only by holding out **whole seasons**. The Cross-Validation page shows this effect on real numbers
(random folds overstate the Decision Tree: 0.9992 vs 0.9794).
""")
with t3:
    section("Integrity checks (executed)")
    st.markdown(f"""
| Check | Result |
|---|---|
| Duplicated LapId in the processed table | **{O['duplicated LapId']}** |
| Duplicated feature rows (development data) | **{S['overview']['processed_dev']['duplicated feature rows']}** |
| Missing values in the features (development data) | **{S['overview']['processed_dev']['missing values']}** |
| Sessions in more than one partition | **{O['sessions in more than one partition']}** |
| Seasons per partition | train {O['partition seasons']['train']} · validation {O['partition seasons']['validation']} · test {O['partition seasons']['test']} |
| Laps shared between the two CV folds | **0** (see the fold table on the Cross-Validation page) |
| Forbidden metadata among the 273 features | **none** (schema assertion in the notebook §2.4) |
| Permutation test (shuffled labels → 2024) | 0.166 accuracy ≈ chance (1/6) → no label leak through the pipeline |
""")
    section("Leakage prevention (docs/FINAL_AUDIT.md §4)")
    st.markdown("""
- Features read only Distance, Speed, RPM, Throttle, Brake, nGear; absolute distance, time, lap time, position,
  weather and all identifiers are excluded.
- Eligibility rules use only timing metadata, never the target or a model, and were fixed before modelling.
- Imputer and scaler are fitted inside the Pipeline on training folds only.
- Every session lies in exactly one partition; CV groups are seasons, so laps of one session never cross folds.
- Residual, non-leak dependence: drivers, teams and cars recur across seasons — part of the task; drivers unseen in
  training were checked separately (robustness, 123 laps of 5 rookies, accuracy 1.0).
""")
with t4:
    section("Accurate evaluation history — the accidental test-cell execution")
    callout("<b>Disclosure (docs/FINAL_AUDIT.md §3).</b> During development, on 2026-12-05 between 19:31 and 19:36 UTC, a "
            "notebook run that was meant to stop before Section 3.6 did not stop, because the stop guard had not been "
            "installed. The kernel executed the 2025 <b>test cell once, by accident</b>: it predicted the 620 test laps "
            "and built the metrics in memory. The next cell crashed, nbconvert aborted, and <b>no notebook, figure, "
            "metric or prediction was written, printed or viewed</b>.", "red")
    st.markdown("""
| Question | Answer from the audit |
|---|---|
| What was executed? | the 2025 test cell, once, with in-memory predictions and metrics |
| What was exposed? | nothing — no metric, prediction or figure was printed, saved or viewed |
| Could a decision have been influenced? | no — the hyperparameter grids, the selection rule, the default-vs-tuned code and the feature-set selection are identical before and after (the only change in the feature-set cell was a bug fix made *before* the incident run) |
| What changed afterwards? | only the ROC plotting call (test section), `n_jobs=1` in GridSearchCV (same results), the VIF cell (EDA) and EDA wording — none touched data rules, features, grids or selection |
| First official look at test results | 19:49 UTC, in the first official full run with all decisions locked; a later re-execution gave identical test outputs |
| Also disclosed | the §3.6.1 sanity checks (confidence interval, duplicate check, permutation test) were added after the first official test run; they are diagnostics and changed no model or choice |
""")
    st.markdown("The test season therefore never influenced a decision (strictly, its laps were evaluated more than once: this accidental run, the official run and an identical re-run); the incident is disclosed in the "
                "notebook (§3.6 note), PROJECT_PROGRESS, DISCUSSION_QUESTIONS Q12 and the final audit.")
evidence(nb="2.1, 2.4, 3.5", files=["docs/FINAL_AUDIT.md §3–4", "results/showcase/overview.json",
                                     "results/academic_review/appendix_fold_definition.csv"])
