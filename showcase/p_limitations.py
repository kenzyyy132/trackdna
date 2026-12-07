"""Limitations, integrity statement and future work."""
import streamlit as st

from showcase.common import callout, evidence, load_results, page_title, qa, section

R = load_results()
page_title("Chapter 17", "Limitations & scientific integrity",
           "What the result shows, what it does not show, and how the evaluation history is reported.")
qa("An honest list of the project's limits and of the integrity measures behind every number.",
   "A perfect score invites over-interpretation; academic work must state its boundaries.",
   "Collected from the main notebook (§3.6.1, §3.8, §4), the academic appendix (§8) and docs/FINAL_AUDIT.md.",
   "Eleven documented limitations; one disclosed evaluation incident with no exposure of results.",
   "The model solves this six-circuit task very well; it is not evidence about arbitrary circuits or conditions.")

c1, c2 = st.columns(2, gap="large")
with c1:
    section("Limitations")
    st.markdown("""
1. **Six circuits only.** A lap from any other circuit is always assigned to one of the six — the model cannot say
   "unknown". Example (checked 2026-12-07): a real 2024 Austrian GP qualifying lap → "Silverstone", score 0.46.
2. **Mostly qualifying laps.** Race laps (traffic, fuel and tyre management) and most practice laps are not
   represented.
3. **Few independent sessions.** 28 sessions with eligible laps; the 2025 test has 7 sessions on 6 weekends.
4. **Only 2 season CV folds** on 2022–2023: the SD is crude, not a confidence interval.
5. **Correlated samples.** Laps of one driver in one session are near-identical, so the lap-level confidence interval
   is optimistic (Final Evaluation page).
6. **Limited robustness evidence.** Noise, half the sampling rate, unseen drivers and wet laps were checked
   descriptively; other car generations or regulations were not.
7. **Incomplete-lap detection is heuristic.** About 33 % of part-laps cut from real 2022–2024 laps (6,489 cuts) that pass the length check are
   detected; a part-lap that starts and ends on similar straights can pass.
8. **Uncalibrated scores.** Scores are tree-vote shares, not probabilities.
9. **Coarse telemetry.** ≈ 4 Hz car data, on/off brake, distance integrated from speed.
10. **Very different circuits.** The six layouts are distinctive; neighbouring or similar layouts would be harder.
11. **Data rights.** Formula 1's Guidelines reserve text and data mining and AI use of its timing data and exclude public
    postings from educational use; we have no F1 licence. The archive we used is MIT/Apache-2.0-licensed but does not own the data.
    This app and repository publish 24 + 6 + 2 recorded laps, 6 outlines and derived features (docs/DATASET_PROVENANCE.md §6).
""")
with c2:
    section("What the 100 % does and does not show")
    st.markdown("""
| It **does** show | It does **not** show |
|---|---|
| the locked model recognised every lap of a complete, unseen season (2025) | that the model is never wrong |
| on six circuits, 21 drivers, 140 driver-sessions | that it works for other circuits, wet races, race laps or the 2026-regulation cars (not tested: docs/EXTERNAL_VALIDATION_2026.md) |
| with a model chosen without the test data | that the accuracy on 7 sessions is a precise population estimate |
| consistent with season CV and 2024 validation | that the scores are calibrated probabilities |
""")
    section("Integrity measures")
    st.markdown("""
- Split by season decided **before EDA**; eligibility rules fixed before modelling (EXPERIMENT_LOG E0).
- Selection rule written **before** tuning; ties broken in favour of defaults.
- No metadata, position, lap time or absolute distance among the features (schema assertions, permutation test).
- 2025 test evaluated with locked decisions (evaluation history disclosed below); results saved and verified (620/620, FINAL_AUDIT §8).
- Post-test material (robustness, SHAP, appendix) is descriptive and changed no model or choice.
""")
    callout("<b>Evaluation-history disclosure.</b> On 2026-12-05 a development run executed the 2025 test cell once by "
            "accident because a stop guard had not been installed. The run crashed in the next cell; no metric, "
            "prediction or figure was written, printed or viewed, and the grids, selection rule and selection code are "
            "identical before and after (docs/FINAL_AUDIT.md §3; details on the Preprocessing &amp; Split page).", "red")

section("Future work (not performed — no new experiments were run for this application)")
st.markdown("""
- add more circuits and an explicit "unknown circuit" option (e.g. a distance or score threshold validated on held-out
  circuits);
- include race and wet laps and test the fingerprint under those conditions;
- calibrate the scores (e.g. on a separate validation season) before presenting them as probabilities;
- evaluate on more seasons, including future regulation changes;
- a more reliable completeness check for uploaded laps.
""")
evidence(nb="3.6.1, 3.8, 4", appendix="8", files=["docs/FINAL_AUDIT.md §3, §9–11"])
