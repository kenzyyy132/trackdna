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
   "All technical requirements are met with executed evidence; the short demo video is left to the team.",
   "Each number in the app can be traced back to a notebook section and a saved file.")

APP_PAGE = {"01": "Scientific Problem · Dataset Explorer · Data Dictionary", "02": "Data Cleaning · EDA Lab (outliers)",
            "03": "EDA Lab", "04": "Feature Engineering Lab · Preprocessing & Split",
            "05": "Algorithm Encyclopedia · Cross-Validation · GridSearchCV",
            "06": "Final Evaluation · Overfitting & Errors · Limitations", "07": "Explainable AI",
            "08": "Live Demo · Race Control", "Fi": "Our Story & Journey · Conclusion"}


@st.cache_data(show_spinner=False)
def checklist():
    text = (ROOT / "docs" / "REQUIREMENTS_CHECKLIST.md").read_text(encoding="utf-8")
    rows, area = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            area = line[3:].strip()
            continue
        if not line.startswith("|") or line.startswith("|---") or area is None or area.startswith("Academic"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("Requirement", "Item from the review"):
            continue
        req, impl, ev = (cells + ["", ""])[:3] if len(cells) >= 3 else (cells[0], "", cells[-1])
        if area.startswith("Final"):
            req, impl, ev = cells[0], "", cells[1]
        nb = ", ".join(re.findall(r"NB §\s?[\d.]+(?:\s?[A-H])?", impl + " " + ev))
        apx = ", ".join(re.findall(r"Appendix §\s?[\d.–]+", impl + " " + ev))
        status = "⏳ pending (team)" if "to be recorded" in ev else "✅ met"
        rows.append({"area": area, "requirement": req, "status": status, "notebook": nb or "—", "appendix": apx or "—",
                     "implementation": impl or "—", "evidence / artifacts": ev,
                     "app page": APP_PAGE.get(area[:2], "—")})
    return pd.DataFrame(rows)


table = checklist()
c1, c2, c3 = st.columns([2, 1.4, 1])
q = c1.text_input("Search requirements", placeholder="e.g. VIF, confusion, GridSearchCV")
areas = c2.multiselect("Area", table["area"].unique().tolist())
pending = c3.toggle("Only open items")
view = table
if q:
    view = view[view.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
if areas:
    view = view[view["area"].isin(areas)]
if pending:
    view = view[view["status"].str.contains("pending")]
st.caption(f"{len(view)} of {len(table)} requirements · {int(table['status'].str.contains('met').sum())} met · "
           f"{int(table['status'].str.contains('pending').sum())} pending")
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
