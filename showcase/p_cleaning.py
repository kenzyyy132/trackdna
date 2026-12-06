"""Data cleaning: real counts, waterfall, before/after, reasons."""
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (RED, callout, chart, evidence, kpis, load_showcase, notebook_figure, page_title,
                             plot_style, qa, section)

S = load_showcase()
steps = S["cleaning_steps"]
page_title("Chapter 6", "Data cleaning",
           "From every downloaded lap to the laps that really show a circuit's fingerprint: 9,917 → 2,521 → 2,519.")
qa("Lap eligibility rules applied to the raw lap table, plus telemetry validation of every lap.",
   "A qualifying session also contains out-laps, in-laps, cool-down, yellow-flag, deleted and wet laps — they do "
   "not show the circuit's real driving pattern.",
   "src/dataset.py applies 8 metadata-only rules, fixed before any model was trained (EXPERIMENT_LOG E0); the "
   "telemetry of each lap is checked by validate_lap in src/features.py.",
   "9,917 raw laps → 2,521 eligible laps → 2,519 laps with telemetry (2 telemetry files missing).",
   "Most removals are expected (out/in-laps, cool-down laps), not data errors. Extreme F1 values are kept.")
kpis([("Raw laps", f"{steps['remaining'].iloc[0]:,}", "32 sessions, all seasons"),
      ("Eligible laps", f"{steps['remaining'].iloc[-2]:,}", "passed all 8 rules"),
      ("Clean laps", f"{steps['remaining'].iloc[-1]:,}", "with valid telemetry"),
      ("Removed", f"{steps['remaining'].iloc[0] - steps['remaining'].iloc[-1]:,}",
       f"{1 - steps['remaining'].iloc[-1] / steps['remaining'].iloc[0]:.1%} of raw laps")])

section("Waterfall — every lap counted under the first rule it fails")
fig = go.Figure(go.Waterfall(
    x=["Raw laps"] + [s if len(s) < 42 else s[:40] + "…" for s in steps["step"].iloc[1:]] + ["Clean laps"],
    measure=["absolute"] + ["relative"] * (len(steps) - 1) + ["total"],
    y=[steps["remaining"].iloc[0]] + (-steps["removed"].iloc[1:]).tolist() + [0],
    text=[f"{steps['remaining'].iloc[0]:,}"] + [f"−{v:,}" for v in steps["removed"].iloc[1:]]
         + [f"{steps['remaining'].iloc[-1]:,}"],
    textposition="outside", connector=dict(line=dict(color="#3A3B44")),
    decreasing=dict(marker=dict(color=RED)), increasing=dict(marker=dict(color="#00D2BE")),
    totals=dict(marker=dict(color="#00D2BE"))))
plot_style(fig, height=470, title="Laps remaining after each cleaning rule (all seasons)",
           yaxis=dict(title="laps", range=[0, 11000]), xaxis=dict(tickangle=-30))
chart(fig)
st.dataframe(steps.rename(columns={"step": "rule (in order)", "removed": "laps removed", "remaining": "laps remaining"}),
             width="stretch", hide_index=True)
st.markdown("**Reading.** The order matters for the counts: a lap without a lap time is usually also an out-lap, but it "
            "is counted only once, under the first failed rule. The table below counts each rule **independently**.")
st.dataframe(S["cleaning_rule_failures"], width="stretch", hide_index=True)
evidence(nb="1.4.4", files=["results/showcase/cleaning_steps.csv", "docs/FINAL_AUDIT.md §6"],
         code="src/dataset.py (RULES, flag_eligibility)")
st.caption("Verified: src/build_showcase_data.py re-applies the rules to the raw lap table and asserts that the "
           "counts equal the documented sequence 9,917 → 6,904 → 4,524 → 4,522 → 4,407 → 4,251 → 3,654 → 3,598 → "
           "2,521 → 2,519.")

section("Why each rule exists")
st.markdown("""
| Rule | Why the lap is removed |
|---|---|
| has a lap time | without a recorded time the lap was not completed as a timed lap (e.g. aborted) |
| not a pit lap | out-laps and in-laps are driven slowly to or from the pit lane |
| accurate timing | FastF1 could not synchronise timing and telemetry |
| not deleted | lap time deleted by race control (e.g. track limits) |
| green flag | yellow flags, safety car, VSC or red flag force the driver to slow down |
| slick tyres | intermediate / wet tyres mean wet conditions → different driving pattern |
| no rain | rain changes braking points and speeds |
| push lap (≤ 107 % of the session's fastest clean lap) | removes cool-down and preparation laps |
| telemetry available | the telemetry file of 2 eligible laps was missing in the archive |
""")
callout("<b>The wet-qualifying fallback.</b> Silverstone 2022 and Spa-Francorchamps 2024 qualifying were wet (0 dry "
        "laps). A rule written <b>before</b> modelling added the practice sessions FP1–FP3 of those two events with "
        "exactly the same eligibility rules — it depends only on lap counts, never on model results (notebook §1.4.5).")

section("Before / after")
a, b = st.columns(2, gap="large")
with a:
    st.markdown("**By session type** (all seasons)")
    t = S["cleaning_by_session_type"].assign(**{"kept %": lambda d: (d["eligible"] / d["raw"] * 100).round(1)})
    st.dataframe(t, width="stretch", hide_index=True)
with b:
    st.markdown("**By season and circuit** (eligible = passed the rules; clean = also has telemetry)")
    st.dataframe(S["cleaning_by_season_circuit"], width="stretch", hide_index=True, height=320)
notebook_figure("01_laps_before_after.png", "Laps before and after cleaning")

section("Telemetry validation of every lap (validate_lap)")
st.markdown("""
| Check | Rule | Action |
|---|---|---|
| Required columns | Distance, Speed, RPM, Throttle, Brake, nGear | reject the lap if missing |
| Types | Brake as True/False or text → 0/1 | convert |
| Throttle 100–105 % | known sensor artefact | clip to 100 % |
| Value ranges | Speed 0–400 km/h, RPM 0–16,000, Throttle 0–100, Brake 0–1, nGear 0–8 | reject if outside |
| Enough samples | ≥ 150 rows | reject otherwise |
| Lap length | 3,000–7,500 m | reject (part-lap or wrong data) |
| Gaps | no gap larger than 5 % of the lap | reject |
| Missing values / duplicates | 0 duplicated laps and 0 duplicated (LapId, Time) readings | checked |
""")

section("Why extreme F1 readings are kept")
st.markdown("""
- 354 km/h, 13,000+ RPM or a 60 km/h hairpin are **real F1 values**, not errors — removing them would remove the
  fingerprint itself.
- Outliers were checked with the IQR rule **within each circuit** (otherwise every Monaco lap would be an outlier
  of the whole dataset): 0.1–1.8 % of laps were flagged per feature, and they are genuine laps (notebook §2.3 C).
- Only physically impossible values are rejected by the range checks above; nothing is imputed for a lap.
""")
evidence(nb="1.4.1–1.4.7, 2.3 C", files=["docs/FINAL_AUDIT.md §6"], code="src/features.py · validate_lap()")
