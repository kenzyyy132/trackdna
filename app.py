"""
TRACK DNA - Streamlit application (academic showcase + live demo).

Run from the project root:   .venv\\Scripts\\python.exe -m streamlit run app.py

Everything shown comes from real project outputs:
  models/track_dna_model.joblib        - the locked, saved pipeline (created by notebooks/TRACK_DNA.ipynb)
  results/*.csv / *.json / figures/     - results saved by the main notebook
  results/academic_review/              - development-only evidence of the academic appendix
  results/showcase/                     - small development-only data tables (src/build_showcase_data.py)
  data/samples/*.csv                    - real 2025 test laps for the demo (never used for training)
Predictions use src/predict.py -> src/features.py, the SAME code used to build the training data.
The pages live in showcase/; shared styling and helpers in showcase/common.py.
"""

import streamlit as st

st.set_page_config(page_title="TRACK DNA · F1 Circuit Recognition", page_icon="🏁", layout="wide")

from showcase.common import inject_css, intro_overlay, load_model  # noqa: E402

inject_css()
intro_overlay()   # race-start loading screen, once per session
try:
    ARTIFACT, _ = load_model()
except FileNotFoundError as error:
    st.error(f"Model not found ({error.filename}). Run the notebook `notebooks/TRACK_DNA.ipynb` first (see README).")
    st.stop()

st.markdown(f"""
<div class="brand">
  <div><div class="wordmark">TRACK<span>/</span>DNA</div><div class="stripe"></div></div>
  <div style="text-align:right">
    <div class="tagline">Formula 1 circuit recognition from car telemetry</div>
    <div style="margin-top:6px"><span class="pill">{ARTIFACT['model_name']}</span>
      <span class="pill">{len(ARTIFACT['feature_names'])} features</span>
      <span class="pill">trained {ARTIFACT['trained_on_seasons'][0]}–{ARTIFACT['trained_on_seasons'][-1]}</span>
      <span class="pill">tested {ARTIFACT['test_season']}</span></div>
  </div>
</div>""", unsafe_allow_html=True)

P = "showcase/"
pages = {
    "Start": [
        st.Page(P + "p_home.py", title="Our Story & Journey", icon="🏁", default=True, url_path="home"),
        st.Page(P + "p_f1.py", title="Formula 1 in 5 Minutes", icon="🏎️", url_path="formula1"),
        st.Page(P + "p_problem.py", title="The Scientific Problem", icon="🎯", url_path="problem"),
    ],
    "Academic notebook": [
        st.Page(P + "p_notebook.py", title="ML Notebook", icon="📓", url_path="ml-notebook"),
    ],
    "Data": [
        st.Page(P + "p_circuits.py", title="Circuit Encyclopedia", icon="🗺️", url_path="circuits"),
        st.Page(P + "p_dataset.py", title="Dataset Explorer", icon="🗄️", url_path="dataset"),
        st.Page(P + "p_dictionary.py", title="Data Dictionary", icon="📖", url_path="dictionary"),
        st.Page(P + "p_cleaning.py", title="Data Cleaning", icon="🧹", url_path="cleaning"),
        st.Page(P + "p_eda.py", title="EDA Lab", icon="📊", url_path="eda"),
    ],
    "Features & preparation": [
        st.Page(P + "p_features.py", title="Feature Engineering Lab", icon="🧬", url_path="features"),
        st.Page(P + "p_preprocessing.py", title="Preprocessing & Split", icon="⚙️", url_path="preprocessing"),
    ],
    "Models & validation": [
        st.Page(P + "p_models.py", title="Algorithm Encyclopedia", icon="🌳", url_path="models"),
        st.Page(P + "p_cv.py", title="Cross-Validation", icon="🔁", url_path="cross-validation"),
        st.Page(P + "p_tuning.py", title="GridSearchCV Tuning", icon="🎛️", url_path="tuning"),
        st.Page(P + "p_errors.py", title="Overfitting & Errors", icon="🔍", url_path="errors"),
    ],
    "Results": [
        st.Page(P + "p_evaluation.py", title="Final Evaluation", icon="🏆", url_path="evaluation"),
        st.Page(P + "p_xai.py", title="Explainable AI", icon="💡", url_path="xai"),
        st.Page(P + "p_demo.py", title="Live Demo · Race Control", icon="🚦", url_path="demo"),
    ],
    "Integrity & wrap-up": [
        st.Page(P + "p_limitations.py", title="Limitations & Integrity", icon="⚖️", url_path="limitations"),
        st.Page(P + "p_requirements.py", title="Requirements & Evidence", icon="✅", url_path="requirements"),
        st.Page(P + "p_conclusion.py", title="Conclusion & References", icon="📚", url_path="conclusion"),
    ],
}
st.navigation(pages).run()
