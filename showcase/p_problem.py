"""Scientific problem definition."""
import streamlit as st

from showcase.common import callout, evidence, flow, kpis, load_results, page_title, qa, section

R = load_results()
page_title("Chapter 2", "The scientific problem",
           "From a curiosity about circuit fingerprints to a precisely defined supervised learning task.")
qa("A formal definition of the research question, task, inputs, output and success criteria.",
   "Without a precise definition, model results cannot be judged or reproduced.",
   "Written down before modelling (main notebook §1.1; rules fixed in docs/EXPERIMENT_LOG.md E0).",
   "A six-class supervised classification problem on complete-lap telemetry, judged on an unseen season.",
   "A careful problem definition already rules out leakage: the circuit must be learned from driving, not metadata.")

section("Research question")
st.markdown('<div class="question">Can the circuit of a Formula 1 lap be identified from the car telemetry of that '
            'single complete lap alone?</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="large")
with c1:
    section("Motivation & real-world problem")
    st.markdown("""
- **Motivation:** every circuit forces a different sequence of straights, braking zones and corners. If that sequence
  is a stable fingerprint, it can be learned.
- **Real-world problem:** telemetry archives can contain laps whose metadata (event, circuit, session) is **missing,
  inconsistent or wrong** — for example after merging files from different tools, renaming exports or copying data
  between seasons. An analyst then has to identify the lap by eye.
- **Use case:** TRACK DNA acts as a *decision-support check*: given one complete lap with doubtful metadata, it
  proposes the circuit and explains why.
- **Possible users:** data analysts, students and enthusiasts working with telemetry archives.
""")
    callout("TRACK DNA is an academic project. It is <b>not</b> an official Formula 1 tool and we do not claim that it "
            "is used by Formula 1 teams.", "red")
with c2:
    section("Objectives")
    st.markdown("""
1. Build a real lap-level telemetry dataset from public FastF1-processed data.
2. Engineer a fixed-length *Circuit DNA* representation of a lap.
3. Compare **KNN, Decision Tree and Random Forest** with season-aware validation (defaults, then GridSearchCV).
4. Evaluate the locked model on an unseen season (2025) and make no decision based on it.
5. Explain predictions with SHAP and deploy the model in this application.
""")
    section("Why Machine Learning?")
    st.markdown("Hand-written rules (\"a long full-throttle section at 60 % of the lap means Monza\") are fragile, "
                "must be written per circuit and break with small variations between drivers and seasons. A classifier "
                "learns these patterns from many real laps of many drivers, teams and seasons.")

section("The machine-learning task")
kpis([("Learning type", "Supervised", "every training lap has a known circuit"),
      ("Task", "Multiclass", "6 circuits, one label per lap"),
      ("Sample", "1 lap", "one complete timed lap"),
      ("Input", "273 numbers", "features from 5 telemetry signals"),
      ("Output", "circuit + scores", "plus a SHAP explanation")])
st.markdown("""
| Element | Definition |
|---|---|
| **Inputs (X)** | 273 numerical features computed from the lap's Speed, RPM, Throttle, Brake and nGear along the relative lap distance. No circuit name, GPS position, lap time, track length, date, weather, driver or team. |
| **Target (y)** | `Circuit` ∈ {Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps, Suzuka} |
| **Output** | the predicted circuit, one model score per circuit (Random Forest vote shares, not calibrated probabilities) and a local SHAP explanation |
| **Success criteria (fixed in advance)** | 97–100 % accuracy and macro F1 on an **unseen season**, with season-aware validation and no leakage (main notebook §1.1) |
| **Scope** | six circuits; complete, dry, green-flag push laps; seasons 2022–2025. A lap from any other circuit is still assigned to one of the six. |
""")

section("Pipeline")
flow([("Raw telemetry", "one lap: hundreds of samples of Speed, RPM, Throttle, Brake, nGear"),
      ("Feature extraction", "relative distance, 1000-point resampling, 23 statistics + 250 segment features"),
      ("ML pipeline", "median imputer (safety net) → locked Random Forest"),
      ("Circuit prediction", "predicted circuit + score per circuit"),
      ("Explainability", "SHAP TreeExplainer: which features and lap positions drove the decision")])

section("Why classification — and not regression or clustering?")
st.markdown("""
| Approach | Fits the problem? | Reason |
|---|---|---|
| **Classification** | ✅ chosen | the answer is one of a fixed set of named categories, and labelled examples exist for every category |
| Regression | ❌ | regression predicts a continuous number; circuit names have no numeric order (Monaco is not "between" Bahrain and Monza) |
| Clustering | ❌ as the main task | clustering finds groups without labels; we *have* labels and need a named answer that can be evaluated with accuracy / F1. (A PCA view is used only for exploration in EDA.) |
""")
evidence(nb="1.1, 1.2", files=["docs/EXPERIMENT_LOG.md (E0)", "docs/FINAL_REPORT.md §1"])
D = R["metrics"]["dataset"]
st.caption(f"Dataset used: {D['clean_laps']:,} clean laps from {D['raw_laps']:,} raw laps · {D['drivers']} drivers · "
           f"{D['sessions']} sessions.")
