"""Conclusion, references, image credits and team."""
import streamlit as st

from showcase.common import (CAR_3D, CIRCUIT_INFO, CIRCUITS, F1_URL, LAYOUT_FILES, LAYOUT_LICENSE, PHOTO_FILES, callout,
                             load_results, model, page_title, section, team_info)

ARTIFACT, _ = model()
R, T = load_results(), team_info()
TM, D = R["metrics"]["test_metrics"], R["metrics"]["dataset"]
page_title("Chapter 19", "Conclusion & references")

section("Answer to the research question")
st.markdown(f"""
<div class="question">Yes — for these six circuits, one complete dry push lap of car telemetry is enough to identify
the circuit.</div>
""", unsafe_allow_html=True)
st.markdown(f"""
- **Data:** {D['raw_laps']:,} raw laps → {D['clean_laps']:,} clean laps of {D['drivers']} drivers from {D['sessions']}
  sessions (2022–2025), with eligibility rules fixed before modelling.
- **Features:** the 50-segment *Circuit DNA* (where the car is fast, brakes and changes gear) plus 23 whole-lap
  statistics → 273 features. With the 23 statistics alone the Decision Tree reached only 0.916 macro F1 on 2024.
- **Models:** KNN, Decision Tree and Random Forest, compared on 2 season folds, GridSearchCV (88 configurations) and the
  2024 season. Default RF, tuned RF and tuned KNN tied at 1.000; the pre-defined tie-break locked the **default Random
  Forest**. The Decision Tree was the least stable (one season-shifted threshold caused 18 of its 21 OOF errors).
- **Final test (2025, decisions locked beforehand):** {TM['test_laps'] - TM['errors']}/{TM['test_laps']} laps correct — accuracy,
  macro F1 and ROC-AUC 1.000.
- **Explanations:** SHAP shows the model relies mainly on segment speed, gear and throttle at specific lap positions.
""")
callout("<b>Interpretation.</b> The perfect score comes from 7 sessions on 6 weekends; the conservative session-level "
        "lower bound is 0.59. The result is strong evidence for this task — six distinctive circuits, dry push laps — "
        "not a guarantee for other circuits or conditions.", "red")

section("What we learned")
st.markdown("""
- **Representation beats algorithm:** the position-aware segment features mattered more than the choice of model.
- **Validation design matters:** random folds would have overstated the Decision Tree; season folds reflect the real
  use case.
- **A higher tuned CV score is not automatically better:** the tuned Decision Tree improved on two folds and got worse on
  2024.
- **Honest reporting:** a perfect result needs dependence-aware interpretation, robustness checks and full disclosure
  of the evaluation history.
""")

section("References")
st.markdown(f"""
**Formula 1 (official)**
- What is F1? — <https://www.formula1.com/en/page/what-is-f1>
- Everything you need to know about F1 —
  <https://www.formula1.com/en/latest/article.drivers-teams-cars-circuits-and-more-everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc.html>
- The beginner's guide to the Formula 1 weekend —
  <https://www.formula1.com/en/latest/article/the-beginners-guide-to-the-formula-1-weekend.5RFZzGXNhEi9AEuMXwo987>
- F1 glossary — <https://www.formula1.com/en/page/f1-glossary>
- 2025 event pages: {" · ".join(f"[{c}]({F1_URL}{CIRCUIT_INFO[c]['slug']})" for c in CIRCUITS)}

**Data**
- FastF1 (Python package for F1 timing and telemetry) — <https://github.com/theOehrly/Fast-F1> ·
  documentation <https://docs.fastf1.dev/>
- TracingInsights public data archive — <https://github.com/TracingInsights>

**Methods (scikit-learn {ARTIFACT['versions']['sklearn']} and SHAP documentation)**
- KNeighborsClassifier — <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html>
- DecisionTreeClassifier — <https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html>
- RandomForestClassifier —
  <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html>
- Cross-validation — <https://scikit-learn.org/stable/modules/cross_validation.html> · LeaveOneGroupOut —
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html>
- GridSearchCV — <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html>
- Pipeline — <https://scikit-learn.org/stable/modules/compose.html>
- Model evaluation metrics — <https://scikit-learn.org/stable/modules/model_evaluation.html>
- SHAP documentation — <https://shap.readthedocs.io/> · TreeExplainer —
  <https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html>
- Streamlit — <https://docs.streamlit.io/> · Plotly — <https://plotly.com/python/>
""")

section("Image credits")
rows = ["| Circuit | Aerial photo (Planet Labs, Inc., SkySat — CC BY-SA 4.0) | Layout map (ごひょううべこ) |",
        "|---|---|---|"]
for c in CIRCUITS:
    lic, url = LAYOUT_LICENSE[c]
    rows.append(f"| {c} | [Commons file](https://commons.wikimedia.org/wiki/File:{PHOTO_FILES[c]}) · "
                f"{CIRCUIT_INFO[c]['photo_date']} | [Commons file](https://commons.wikimedia.org/wiki/File:"
                f"{LAYOUT_FILES[c]}) · [{lic}]({url}) |")
st.markdown("\n".join(rows))
st.markdown(f'3D model (home page): [{CAR_3D["title"]}]({CAR_3D["page"]}) by [{CAR_3D["author"]}]({CAR_3D["author_url"]}) · '
            f'[{CAR_3D["license"]}]({CAR_3D["license_url"]}) · embedded with the Sketchfab viewer, not modified.')
st.caption("Photos are stored as downscaled copies (1280 px) and shown cropped by CSS; layout maps are unmodified SVG "
           "files. Full attribution: docs/ASSET_CREDITS.md. Track outlines in the charts are drawn from FastF1 position "
           "data of one 2024 lap per circuit.")

section("Team")
for m in T.get("members", []):
    if m.get("name"):
        st.markdown(f"- **{m['name']}** · ID {m.get('student_id', '')} · Group {m.get('group', '')}")
staff = [(label, T.get(key)) for label, key in [("Course", "course"), ("Instructor", "instructor"),
                                                ("Teaching assistant", "teaching_assistant")] if T.get(key)]
st.markdown(" · ".join(f"**{a}:** {b}" for a, b in staff))
st.markdown('<span class="note">TRACK DNA is a non-commercial academic project. It is not affiliated with or endorsed by '
            'Formula 1, the FIA or any team. F1 data © Formula One World Championship Ltd.</span>',
            unsafe_allow_html=True)
