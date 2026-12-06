"""Our story + academic journey (landing page)."""
import streamlit as st

from showcase.common import (callout, car_showroom, goto, kpis, lap_grid, load_results, load_showcase, model, section,
                             start_lights, team_info)

ARTIFACT, _ = model()
R, S, T = load_results(), load_showcase(), team_info()
TM, D = R["metrics"]["test_metrics"], R["metrics"]["dataset"]

st.markdown('<div class="hero">Two Friends. One Passion.<br><span>One Scientific Question.</span></div>',
            unsafe_allow_html=True)
left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("""
<div class="story">
We are two Computer Science students and friends who share a passion for Formula 1. Watching qualifying, we kept
noticing that every circuit <i>feels</i> different on the onboard telemetry: the long full-throttle blasts of Monza,
the stop-and-go rhythm of Monaco, the flowing high-speed sequences of Suzuka and Silverstone.
<br><br>
That observation became the scientific question of our Machine Learning project:
</div>""", unsafe_allow_html=True)
    st.markdown('<div class="question">What if every racing circuit had its own fingerprint?</div>',
                unsafe_allow_html=True)
    st.markdown("""
<div class="story">
If a circuit really leaves a fingerprint in the car's speed, throttle, brake, gear and RPM signals, then a machine
learning model should be able to recognise the circuit from <b>one complete lap of telemetry alone</b> — without the
circuit name, GPS position, lap time or track length. <b>TRACK DNA</b> is our answer: a supervised multiclass classifier
for six circuits, built and validated with a season-aware methodology and explained with SHAP.
</div>""", unsafe_allow_html=True)
with right:
    start_lights()
    st.markdown('<span class="note">Six circuits, six fingerprints — each dot replays a real 2023 qualifying lap '
                '(timing from its telemetry, 10× faster), so it slows down in the corners.</span>',
                unsafe_allow_html=True)
    lap_grid(size=170)

section("The team")
members = [m for m in T.get("members", []) if m.get("name")]
cols = st.columns(len(members) + 1)
for col, m in zip(cols, members):
    with col:
        st.markdown(f'<div class="member"><div style="font-size:1.25rem;font-weight:700;color:#F5F5F7">{m["name"]}'
                    f'</div>ID {m.get("student_id", "")} · Group {m.get("group", "")}'
                    + (f'<br>{m["role"]}' if m.get("role") else "") + '</div>', unsafe_allow_html=True)
with cols[-1]:
    staff = [(label, T.get(key)) for label, key in [("Course", "course"), ("Instructor", "instructor"),
                                                    ("Teaching assistant", "teaching_assistant")] if T.get(key)]
    st.markdown('<div class="member" style="text-align:left">' + "<br>".join(f"<b>{a}</b> · {b}" for a, b in staff)
                + "</div>", unsafe_allow_html=True)

section("The machine behind the telemetry — 3D showroom")
v1, v2 = st.columns([1.7, 1], gap="large")
with v1:
    car_showroom()
with v2:
    st.markdown("""
<div class="story">
Every number in TRACK DNA starts on a car like this one. Sensors on the car measure, several times per second:
<ul>
<li><b>Speed</b> — how fast the car is moving (km/h)</li>
<li><b>RPM</b> — how fast the engine turns</li>
<li><b>Throttle</b> — how far the accelerator pedal is pressed (%)</li>
<li><b>Brake</b> — whether the brake pedal is pressed (on/off)</li>
<li><b>Gear</b> — which of the 8 gears is engaged</li>
</ul>
Recorded along one full lap, these five signals are all the model ever sees. Drag to rotate the car, scroll to zoom.
</div>""", unsafe_allow_html=True)

section("The project at a glance")
kpis([("Circuits", "6", "supervised classes"),
      ("Raw laps", f"{D['raw_laps']:,}", f"{S['overview']['raw_laps_all_seasons']['sessions']} sessions downloaded"),
      ("Clean laps", f"{D['clean_laps']:,}", f"{D['drivers']} drivers · {D['sessions']} sessions"),
      ("Features", f"{len(ARTIFACT['feature_names'])}", "23 statistics + 250 Circuit DNA"),
      ("Locked model", ARTIFACT["model_name"], f"{ARTIFACT['stage']} settings · trained 2022–2024"),
      ("Final test 2025", f"{TM['test_laps'] - TM['errors']}/{TM['test_laps']}", "laps correct (evaluated once)")])
callout("A perfect score on 620 test laps is <b>not</b> a guarantee. The laps come from only 7 sessions on 6 race "
        "weekends and are strongly correlated; see <b>Final Evaluation</b> and <b>Limitations &amp; Integrity</b> for "
        "the honest interpretation.", "red")

section("The academic journey — follow the project step by step")
st.markdown("Every page answers five questions: **What is it? Why did we need it? How did we implement it? What was "
            "the actual result? What did we learn?** Each result links back to the notebook section and saved file "
            "it comes from — the application complements the notebooks, it does not replace them.")
JOURNEY = [
    ("1", "Formula 1 in 5 minutes", "circuits, sessions, laps and telemetry", "p_f1.py"),
    ("2", "The scientific problem", "research question, ML task, success criteria", "p_problem.py"),
    ("3", "Circuit encyclopedia", "the six circuits and their fingerprints", "p_circuits.py"),
    ("4", "Dataset explorer", "provenance, raw → clean → processed data", "p_dataset.py"),
    ("5", "Data dictionary", "every column, its role and what happened to it", "p_dictionary.py"),
    ("6", "Data cleaning", "9,917 → 2,521 → 2,519 laps", "p_cleaning.py"),
    ("7", "EDA lab", "univariate, bivariate, multivariate, F1 views", "p_eda.py"),
    ("8", "Feature engineering", "from a variable-length lap to 273 features", "p_features.py"),
    ("9", "Preprocessing & split", "X, y, pipelines, season split, leakage checks", "p_preprocessing.py"),
    ("10", "Algorithms", "KNN, Decision Tree, Random Forest", "p_models.py"),
    ("11", "Cross-validation", "2 season folds and why not random folds", "p_cv.py"),
    ("12", "GridSearchCV", "all 88 tuning configurations", "p_tuning.py"),
    ("13", "Overfitting & errors", "gaps, out-of-fold errors, a DT case study", "p_errors.py"),
    ("14", "Final evaluation", "the locked model on the 2025 season", "p_evaluation.py"),
    ("15", "Explainable AI", "SHAP: global and local explanations", "p_xai.py"),
    ("16", "Live demo", "Race Control + Blind Circuit Challenge", "p_demo.py"),
    ("17", "Limitations & integrity", "what the result does and does not show", "p_limitations.py"),
    ("18", "Requirements & evidence", "every course requirement → evidence", "p_requirements.py"),
    ("19", "Conclusion & references", "findings, sources, credits", "p_conclusion.py"),
]
for start in range(0, len(JOURNEY), 4):
    cols = st.columns(4)
    for col, (n, title, text, page) in zip(cols, JOURNEY[start:start + 4]):
        with col:
            st.markdown(f'<div class="step"><span class="n">{n}</span> <span class="t">{title}</span>'
                        f'<div class="d">{text}</div></div>', unsafe_allow_html=True)
            goto(page, f"Open: {title}", icon="➡️")

section("Where the full work lives")
st.markdown("""
| Artefact | What it contains |
|---|---|
| `notebooks/TRACK_DNA.ipynb` | the complete, executed project workflow (Tasks 1–3) — the primary source of truth |
| `notebooks/TRACK_DNA_Academic_Appendix.ipynb` | detailed validation, tuning and error-analysis evidence (development data only) |
| `docs/FINAL_AUDIT.md` | independent audit, incident disclosure, leakage audit, statistics |
| `docs/DATA_DICTIONARY.md`, `docs/REQUIREMENTS_CHECKLIST.md` | data provenance and requirement-by-requirement evidence |
| `models/track_dna_model.joblib` | the locked Random Forest pipeline used by this application |
""")
st.markdown('<span class="note">TRACK DNA is an academic project. It is not an official Formula 1 product and is not '
            'used by Formula 1 teams.</span>', unsafe_allow_html=True)
