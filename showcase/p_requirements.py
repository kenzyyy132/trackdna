"""Requirements & evidence: every course requirement mapped to notebook, appendix, artifacts and app page."""
import re

import pandas as pd
import streamlit as st

from showcase.common import ROOT, callout, evidence, page_title, qa, section

page_title("Chapter 18", "Requirements & evidence",
           "Every requirement of the course specification, where it is implemented and which saved evidence proves "
           "it.")
qa("A traceability matrix from the course requirements to the implementation.",
   "Examiners must be able to verify each requirement quickly; the GUI complements the notebook, it does not replace "
   "it.",
   "Parsed live from docs/REQUIREMENTS_CHECKLIST.md (based on References/ML_Project_Requirements_Final.pdf) and "
   "linked to the pages of this application.",
   "Status per requirement is read from the checklist: PARTIAL and UNVERIFIED items are shown with their "
   "remaining issue (e.g. the short demo video, which the team must record).",
   "Each number in the app can be traced back to a notebook section and a saved file.")

APP_PAGE = {"01": "Scientific Problem · Dataset Explorer · Data Dictionary", "02": "Data Cleaning · EDA Lab (outliers)",
            "03": "EDA Lab", "04": "Feature Engineering Lab · Preprocessing & Split",
            "05": "Algorithm Encyclopedia · Cross-Validation · GridSearchCV",
            "06": "Final Evaluation · Overfitting & Errors · Limitations", "07": "Explainable AI",
            "08": "Live Demo · Race Control", "Fi": "Our Story & Journey · Conclusion"}


ICON = {"PASS": "✅ PASS", "PARTIAL": "🟡 PARTIAL", "FAIL": "❌ FAIL", "NOT APPLICABLE": "➖ N/A",
        "UNVERIFIED": "❔ UNVERIFIED"}


@st.cache_data(show_spinner=False)
def checklist():
    """One row per requirement; the status is READ from the checklist file (never assumed)."""
    text = (ROOT / "docs" / "REQUIREMENTS_CHECKLIST.md").read_text(encoding="utf-8")
    rows, area = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            area = line[3:].strip()
            continue
        if area is None or not (area[:2].isdigit() or area.startswith("Final")):
            continue
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "Requirement" or len(cells) < 6:
            continue
        req, status, impl, section_, ev, issue = cells[:6]
        rows.append({"area": area, "requirement": req, "status": ICON.get(status, status),
                     "notebook / appendix": section_, "implementation": impl, "evidence": ev,
                     "remaining issue": issue, "app page": APP_PAGE.get(area[:2], "—")})
    return pd.DataFrame(rows)


table = checklist()
c1, c2, c3 = st.columns([2, 1.4, 1])
q = c1.text_input("Search requirements", placeholder="e.g. VIF, confusion, GridSearchCV")
areas = c2.multiselect("Area", table["area"].unique().tolist())
open_only = c3.toggle("Only items not PASS")
view = table
if q:
    view = view[view.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
if areas:
    view = view[view["area"].isin(areas)]
if open_only:
    view = view[~view["status"].str.contains("PASS|N/A")]
counts = table["status"].value_counts()
st.caption(f"{len(view)} of {len(table)} rows · " + " · ".join(f"{k} {v}" for k, v in counts.items()))
st.dataframe(view, width="stretch", hide_index=True, height=520)

section("Supporting documents")
st.markdown("""
| Document | Purpose |
|---|---|
| `docs/REQUIREMENTS_CHECKLIST.md` | the source of this table |
| `docs/ACADEMIC_REVIEW.md` | 56-item academic review: 52 Correct, 4 N/A |
| `docs/FINAL_AUDIT.md` | independent audit with evidence (incident, leakage, statistics, validation) |
| `docs/FINAL_REPORT.md`, `docs/STUDY_NOTES.md`, `docs/DISCUSSION_QUESTIONS.md` | written report and oral-exam preparation |
| `notebooks/TRACK_DNA.ipynb` | executed main workflow — primary evidence |
| `notebooks/TRACK_DNA_Academic_Appendix.ipynb` | executed development-only validation evidence |
""")
callout("The application <b>complements</b> the notebooks: every page names the notebook section and the saved file "
        "behind its numbers. When a number here and in a notebook ever disagree, the executed notebook output is the "
        "source of truth.", "teal")
evidence(files=["docs/REQUIREMENTS_CHECKLIST.md", "References/ML_Project_Requirements_Final.pdf"])
