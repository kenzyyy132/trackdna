"""Complete, searchable data dictionary (raw, intermediate, processed) + Added/Changed/Removed table."""
import pandas as pd
import streamlit as st

from showcase.common import FEATURE_CHANGES, evidence, feature_catalog, load_showcase, page_title, qa, section

S = load_showcase()
page_title("Chapter 5", "Data dictionary",
           "Every column of every stage — what it means, whether the model sees it, and what happened to it.")
qa("A searchable dictionary of the raw, intermediate and processed columns.",
   "To prove which information reaches the model and which is excluded (leakage control).",
   "Built from docs/DATA_DICTIONARY.md, src/dataset.py, src/features.py and the real column profiles "
   "(dtypes and example values from development data).",
   "Raw lap table 29 columns, raw telemetry 11 columns, intermediate profile 6 columns, processed table 281 columns "
   "(273 model inputs).",
   "Only engineered telemetry features enter the model; identifiers, timing, weather and position never do.")

# (column, stage, feature type, unit, description, role, model input, status, reason)
RAW_LAPS = [
    ("Season", "categorical (ordinal)", "year", "championship season", "grouping / split", "no", "retained",
     "defines the season split and CV folds; never a feature"),
    ("Circuit", "target", "–", "our label (6 circuits)", "target", "target (y)", "retained", "the class to predict"),
    ("EventName", "identifier", "–", "event name, e.g. 'Italian Grand Prix'", "identifier", "no", "removed",
     "directly names the circuit → target leakage"),
    ("SessionName", "categorical", "–", "Qualifying / Sprint Shootout / Sprint Qualifying / Practice 1–3",
     "metadata (provenance)", "no", "retained (metadata)", "describes the session; not telemetry"),
    ("Driver", "categorical / identifier", "–", "three-letter driver code", "metadata", "no", "removed",
     "personal identifier; used only for robustness and error analysis"),
    ("DriverNumber", "identifier", "–", "car number", "identifier", "no", "removed", "personal identifier"),
    ("Team", "categorical", "–", "team name", "metadata", "no", "removed", "not telemetry; used for error analysis"),
    ("LapNumber", "identifier", "–", "lap number in the session", "identifier", "no", "removed",
     "part of the LapId key only"),
    ("LapTime_s", "numerical", "s", "lap time", "cleaning only", "no", "removed",
     "≈ track length / speed → proxy of the target (leakage); used only in the 107 % rule"),
    ("LapStart_s", "numerical (timestamp)", "s", "session time at lap start", "metadata", "no", "removed", "timestamp"),
    ("LapEnd_s", "numerical (timestamp)", "s", "session time at lap end", "metadata", "no", "removed", "timestamp"),
    ("Compound", "categorical", "–", "SOFT / MEDIUM / HARD / INTERMEDIATE / WET", "cleaning only", "no", "removed",
     "used by the dry-tyre rule"),
    ("TyreLife", "numerical", "laps", "laps driven on the tyre set", "context", "no", "removed", "EDA context only"),
    ("FreshTyre", "boolean", "–", "new tyre set", "context", "no", "removed", "EDA context only"),
    ("Stint", "numerical", "–", "stint number", "context", "no", "removed", "EDA context only"),
    ("TrackStatus", "categorical (code)", "code", "track states during the lap (1 green, 2 yellow, 4 SC, 5 red, 6/7 VSC)",
     "cleaning only", "no", "removed", "used by the green-flag rule"),
    ("IsAccurate", "boolean", "–", "FastF1 flag: timing and telemetry synchronised", "cleaning only", "no", "removed",
     "used by the accurate-timing rule"),
    ("Deleted", "boolean", "–", "lap deleted by race control (track limits)", "cleaning only", "no", "removed",
     "used by the not-deleted rule"),
    ("DeletedReason", "text", "–", "reason for deletion", "cleaning only", "no", "removed", "free text"),
    ("IsPersonalBest", "boolean", "–", "personal best lap", "not used", "no", "removed", "not needed"),
    ("QualifyingPart", "categorical", "–", "Q1 / Q2 / Q3", "not used", "no", "removed", "not needed"),
    ("Rainfall", "boolean", "–", "rain recorded at the lap", "cleaning only", "no", "removed", "used by the no-rain rule"),
    ("TrackTemp", "numerical", "°C", "track temperature", "context", "no", "removed",
     "weather would identify the location → never a feature"),
    ("AirTemp", "numerical", "°C", "air temperature", "context", "no", "removed",
     "weather would identify the location → never a feature"),
    ("PitOutLap", "boolean", "–", "out-lap from the pits", "cleaning only", "no", "removed", "used by the pit rule"),
    ("PitInLap", "boolean", "–", "in-lap into the pits", "cleaning only", "no", "removed", "used by the pit rule"),
    ("SourceURL", "identifier", "–", "download folder", "identifier", "no", "removed", "contains the event name → leakage"),
    ("LapId", "identifier", "–", "built key season_circuit_session_driver_lap", "identifier", "no", "retained (key)",
     "contains the circuit name → never a feature"),
    ("SessionId", "grouping / identifier", "–", "built key season_circuit_session", "grouping", "no", "retained (key)",
     "integrity checks: each session lies in exactly one partition"),
]
RAW_TEL = [
    ("Driver", "identifier", "–", "link to the lap table", "key", "no", "removed", "join key only"),
    ("LapNumber", "identifier", "–", "link to the lap table", "key", "no", "removed", "join key only"),
    ("Time", "numerical", "s", "time since lap start", "alignment", "no", "removed",
     "laps are aligned by distance, not time; time ≈ lap time → leakage"),
    ("Distance", "numerical", "m", "distance from the start line (integrated from speed by FastF1)", "alignment",
     "no", "modified", "→ RelativeDistance 0–1; absolute length would reveal the circuit"),
    ("Speed", "numerical", "km/h", "car speed (valid 0–400)", "input signal", "via features", "modified",
     "resampled to 1000 points, then summarised"),
    ("RPM", "numerical", "1/min", "engine speed (valid 0–16,000)", "input signal", "via features", "modified",
     "resampled, then summarised"),
    ("Throttle", "numerical", "%", "accelerator position (valid 0–100; 100–105 clipped)", "input signal",
     "via features", "modified", "clipped, resampled, summarised"),
    ("Brake", "boolean", "0/1", "brake pedal pressed", "input signal", "via features", "modified",
     "converted to 0/1, resampled, summarised"),
    ("nGear", "numerical (discrete)", "gear", "gear 0–8", "input signal", "via features", "modified",
     "resampled; rounded for gear statistics"),
    ("DRS", "categorical (code)", "0/1", "rear-wing flap open", "not used", "no", "removed",
     "DRS zones are set per event and the encoding changed between seasons"),
    ("LapId", "identifier", "–", "lap key added on loading", "key", "no", "retained (key)", "join key"),
]
INTERMEDIATE = [
    ("RelativeDistance", "engineered", "0–1", "(Distance − first) / (last − first) of the lap", "alignment", "no",
     "added", "aligns all laps; removes the absolute length"),
    ("Speed / RPM / Throttle / Brake / nGear (profile)", "engineered", "as raw",
     "each signal linearly interpolated onto 1000 equally spaced RelativeDistance points (k + 0.5)/1000",
     "intermediate profile", "no", "added", "every lap gets the same length"),
    ("Partition", "categorical", "–", "train / validation / test (by season)", "data role", "no", "added",
     "season split label, decided before EDA"),
]


def rows(items, stage, profile):
    dtypes = dict(zip(profile["column"], profile["dtype"])) if profile is not None else {}
    examples = dict(zip(profile["column"], profile["example"])) if profile is not None else {}
    return [{"column": c, "stage": stage, "dtype": dtypes.get(c, "float64" if "engineered" in t else "–"),
             "feature type": t, "unit": u, "description": d, "example (dev data)": examples.get(c, ""), "role": r,
             "model input?": m, "status": s, "reason": why} for c, t, u, d, r, m, s, why in items]


cat = feature_catalog()
proc_profile = S["processed_profile"]
ex = dict(zip(proc_profile["column"], proc_profile["example"]))
feat_rows = [{"column": f["feature"], "stage": "processed", "dtype": "float64",
              "feature type": "engineered numerical (" + ("segment" if f["segment"] else "statistic") + ")",
              "unit": f["unit"], "description": f"{f['meaning']} — {f['computation']}",
              "example (dev data)": ex.get(f["feature"], ""), "role": "model input", "model input?": "yes",
              "status": "added", "reason": f["why useful"]}
             for f in cat.to_dict("records")]
meta_proc = [r for r in RAW_LAPS if r[0] in ("Season", "Circuit", "SessionName", "Driver", "Team", "LapId",
                                             "SessionId")] + [INTERMEDIATE[2]]
dictionary = pd.DataFrame(rows(RAW_LAPS, "raw lap table", S["raw_laps_profile"])
                          + rows(RAW_TEL, "raw telemetry", S["raw_telemetry_profile"])
                          + rows(INTERMEDIATE, "intermediate", None)
                          + rows(meta_proc, "processed (metadata)", proc_profile) + feat_rows)
dictionary["example (dev data)"] = dictionary["example (dev data)"].astype(str)

section("Search the dictionary")
c1, c2, c3, c4 = st.columns([2, 1.2, 1.2, 1])
q = c1.text_input("Search name, description or reason", placeholder="e.g. brake, leakage, segment_30")
stages = c2.multiselect("Stage", dictionary["stage"].unique().tolist())
types = c3.multiselect("Feature type", sorted(dictionary["feature type"].unique()))
only_inputs = c4.toggle("Model inputs only")
view = dictionary
if q:
    view = view[view.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
if stages:
    view = view[view["stage"].isin(stages)]
if types:
    view = view[view["feature type"].isin(types)]
if only_inputs:
    view = view[view["model input?"] == "yes"]
st.caption(f"{len(view)} of {len(dictionary)} entries")
st.dataframe(view, width="stretch", hide_index=True, height=460)

section("Column categories")
st.markdown("""
| Category | Columns | Model input? |
|---|---|---|
| **Numerical (engineered)** | the 273 features: 23 whole-lap statistics + 250 segment features | ✅ yes — the only model inputs |
| **Numerical (raw signals)** | Speed, RPM, Throttle, Brake, nGear | only through the engineered features |
| **Categorical** | SessionName, Driver, Team, Compound, QualifyingPart, TrackStatus | ❌ (no categorical input → no encoding needed) |
| **Boolean** | IsAccurate, Deleted, Rainfall, PitOutLap, PitInLap, FreshTyre, IsPersonalBest | ❌ cleaning flags only |
| **Target** | Circuit | the label y |
| **Metadata** | SessionName, Driver, Team, Partition, LapStart_s, LapEnd_s | ❌ analysis only |
| **Identifiers** | LapId, SessionId, EventName, SourceURL, DriverNumber, LapNumber | ❌ |
| **Grouping** | Season (CV folds and split), SessionId (integrity check) | ❌ never a feature |
| **Leakage risks (excluded)** | EventName, SourceURL, LapId, LapTime_s, Time, absolute Distance, TrackTemp, AirTemp, position X/Y | ❌ would reveal the circuit |
""")

section("Feature engineering summary — Added / Changed / Removed (Task 2 format)")
chg = st.radio("Show", ["All", "Added", "Changed", "Removed", "Not selected"], horizontal=True)
st.dataframe(FEATURE_CHANGES if chg == "All" else FEATURE_CHANGES[FEATURE_CHANGES["Change"] == chg],
             width="stretch", hide_index=True)
st.caption("From the Academic Appendix §2 (identical wording). The numbers in the last row are the mean values of "
           "the three default models in results/feature_set_comparison.csv.")
st.caption("Discrepancy note: docs/DATA_DICTIONARY.md describes segment braking_pct as the 'share with brake on'. The "
           "code (src/features.py) computes 100 × the mean of the linearly interpolated 0/1 brake signal in the "
           "segment — almost the same, but interpolation creates values between 0 and 1 at the edges of braking zones. "
           "The code is the source of truth.")
evidence(nb="1.3, 2.2", appendix="2", files=["docs/DATA_DICTIONARY.md", "results/showcase/*_profile.csv"],
         code="src/features.py")
