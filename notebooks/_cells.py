# flake8: noqa  -- cell definitions for TRACK_DNA.ipynb (executed by _build_notebook.py)

md(r"""
# TRACK DNA
## An Explainable Machine Learning System for Formula 1 Circuit Recognition from Car Telemetry

**Task 1** Problem, data understanding & cleaning · **Task 2** EDA, feature engineering & preprocessing · **Task 3** models, tuning, evaluation, explainability & saving

| | |
|---|---|
| **ML task** | Supervised learning · multiclass classification (6 classes) · tabular data |
| **Sample** | one complete Formula 1 lap |
| **Input** | car telemetry of the lap: Speed, RPM, Throttle, Brake, nGear, Distance |
| **Target** | `Circuit` — Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps, Suzuka |
| **Models** | K-Nearest Neighbors, Decision Tree, Random Forest |
| **Data** | real 2022–2025 qualifying telemetry (FastF1 data via the TracingInsights archive) |

> Team members: *[Student 1 name / ID]* · *[Student 2 name / ID]* — *[Course, instructor, university]*

> **Companion notebook:** [`TRACK_DNA_Academic_Appendix.ipynb`](TRACK_DNA_Academic_Appendix.ipynb) adds the detailed validation evidence for Sections 2.2 and 3.2–3.4: default hyperparameters, the Added/Changed/Removed feature table, exact CV folds with per-fold scores (mean ± SD), train–validation gaps, out-of-fold error analysis, complete GridSearchCV results, and an exploratory Logistic Regression / SVM comparison. It uses **only 2022–2024 development data** and does not change the locked model or the 2025 test results.
""")

md(r"""
## 0 · Setup & reproducibility
All shared code lives in `../src`:
- `features.py` — lap validation and feature extraction (**also used by the Streamlit app**, so training and prediction use exactly the same code),
- `dataset.py` — loading raw files and the lap eligibility rules,
- `predict.py` — prediction and SHAP explanation helpers for the saved model.

Data must first be collected with `python src/collect_data.py` (see README). A fixed random seed makes every result reproducible.
""")

code(r"""
import sys, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib
import sklearn
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from features import (validate_lap, resample_lap, statistical_features, segment_features,
                      extract_features, feature_names, LapValidationError, VALID_RANGES)
from dataset import load_raw_laps, load_raw_telemetry, flag_eligibility, build_feature_table, RULES

SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CIRCUITS = ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
PALETTE = dict(zip(CIRCUITS, ["#E10600", "#F5A623", "#2E86DE", "#10AC84", "#8E44AD", "#7F8C8D"]))

print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| numpy", np.__version__)
""")

md(r"""
---
# TASK 1 — Problem Definition, Data Understanding & Cleaning

## 1.1 · Problem definition

**Real-world problem.** Telemetry archives often contain laps whose metadata (event, circuit, session) is missing, inconsistent or wrong — e.g. after merging files from different tools, renaming exports or copying data between seasons. An analyst then has to identify the lap by eye.

Every circuit has a distinctive *driving fingerprint*: the order of straights and corners, where the driver brakes, which gears are used and how long the throttle stays fully open. **TRACK DNA learns this fingerprint** and identifies the circuit of a complete lap **from car telemetry only** — without circuit name, location, GPS coordinates or other identifying metadata.

**Intended users.** Motorsport data analysts, telemetry researchers, sim-racing enthusiasts and F1 data fans who need to check or recover the circuit label of a lap.

**How the application is used.** The user uploads one lap (CSV) or picks a sample lap → TRACK DNA predicts the circuit, shows the model score for every circuit, the telemetry, and an explanation of which parts of the lap drove the decision. It is a *decision-support* tool: a low score or a mismatch with the recorded metadata is a reason to review the record.

**Why Machine Learning?** Writing manual rules for every circuit (e.g. "a long full-throttle section at 60 % of the lap") is fragile and does not scale to new circuits. A classifier learns the patterns from real laps of many drivers, teams and seasons.

**Objectives and success criteria**
1. Build a real, documented telemetry dataset (one row = one lap).
2. Engineer a fixed-length "Circuit DNA" representation of a lap.
3. Compare KNN, Decision Tree and Random Forest fairly (defaults → tuning) with season-aware validation.
4. **Target: 97–100 % accuracy and macro F1 on an unseen season (2025)** — an aspiration, reported honestly.
5. Explain predictions globally and locally (SHAP) and deploy the model in a Streamlit application.

**Scope / limitation:** the model knows only 6 circuits. A lap from any other circuit will still be assigned to one of these 6.
""")

md(r"""
## 1.2 · Dataset source, collection method and licence

| Item | Details |
|---|---|
| Original data | Official Formula 1 live-timing data (timing + car telemetry), processed by the open-source **FastF1** library (car data merged with position timing, distance integrated from speed). |
| Access route | Since FastF1 3.10 the official live-timing archive requires a Formula 1 account (anonymous requests return HTTP 401). We downloaded the same FastF1-processed data from the public **TracingInsights** archive `github.com/TracingInsights/<season>` (repositories published under MIT / Apache-2.0, "Public F1 telemetry files"). |
| Collection | `src/collect_data.py`: for 6 events × 4 seasons it downloads every driver's lap table and the telemetry of every timed lap; resume support, retries, duplicate prevention and a collection log. |
| Sessions | Qualifying (all 24 events) + Sprint Shootout (Spa 2023) + Sprint Qualifying (Spa 2025): drivers attack on every timed lap, which gives the cleanest fingerprint. Practice sessions FP1–FP3 only for the two events whose qualifying was wet (pre-registered coverage fallback, Section 1.4.5). |
| Licence / terms | F1 timing data is the property of Formula One World Championship Ltd; FastF1 and TracingInsights are unofficial. We use the data for **non-commercial academic research only** and do **not** redistribute the dataset (raw data is git-ignored and re-created by the script); only a few sample laps are kept for the demo. |
| Limitations | Telemetry is sampled at ~4 Hz for car data (merged to ~7–9 samples/s), Brake is only on/off, distance is integrated from speed (small drift), only 6 circuits and 4 seasons. |
""")

code(r"""
log = pd.read_csv(ROOT / "data" / "raw" / "collection_log.csv")
log = log[log["status"] == "ok"].drop_duplicates("session_id", keep="last")
print("Sessions collected:", len(log), "| telemetry rows:", f"{log['telemetry_rows'].sum():,}")
display(log[["session_id", "laps", "telemetry_rows", "seconds", "collected_utc"]])
""")

md(r"""
## 1.3 · Data understanding

We have two raw tables:
1. **Lap table** — one row per lap recorded by the timing system (metadata used for cleaning, grouping and provenance).
2. **Telemetry table** — many rows per lap (one row per telemetry sample).

We inspect both **before changing anything**.
""")

code(r"""
laps_raw = load_raw_laps()
print("Lap table shape:", laps_raw.shape)
display(laps_raw.sample(5, random_state=SEED))
""")

code(r"""
print("Column names and data types (lap table):")
display(pd.DataFrame({"dtype": laps_raw.dtypes.astype(str), "non-null": laps_raw.notna().sum(),
                      "unique": laps_raw.nunique()}))
""")

md(r"""
### Feature roles in the lap table
None of these columns is given to the model. They are used for **cleaning** (eligibility rules), **grouping** (season split) and **provenance**.

| Role | Columns | Why |
|---|---|---|
| **Target** | `Circuit` | class label to predict |
| Direct identifiers → **excluded** | `EventName`, `SourceURL`, `SessionId`, `LapId` | reveal the circuit (target leakage) |
| Personal / group IDs → **excluded** | `Driver`, `DriverNumber`, `Team` | not telemetry; used only for robustness analysis |
| Time/season → **excluded** | `Season`, `LapStart_s`, `LapEnd_s` | used only to split the data |
| Lap time → **excluded** | `LapTime_s` | lap time ≈ circuit length ÷ speed, i.e. a proxy of absolute circuit length |
| Cleaning flags | `IsAccurate`, `Deleted`, `DeletedReason`, `TrackStatus`, `PitOutLap`, `PitInLap`, `Compound`, `Rainfall` | eligibility rules |
| Context (EDA only) | `TrackTemp`, `AirTemp`, `TyreLife`, `QualifyingPart`, ... | weather/temperature would identify a location (e.g. hot Bahrain) → never features |
""")

code(r"""
numeric_cols = laps_raw.select_dtypes("number").columns.tolist()
categorical_cols = [c for c in laps_raw.columns if c not in numeric_cols]
print("Numerical columns:", numeric_cols)
print("Categorical / boolean / text columns:", categorical_cols)
display(laps_raw[["LapTime_s", "TyreLife", "TrackTemp", "AirTemp"]].describe().T.round(2))
""")

code(r"""
print("Laps per circuit and season (ALL raw laps, before cleaning):")
display(pd.crosstab(laps_raw["Circuit"], laps_raw["Season"], margins=True))
print("Sessions:", laps_raw["SessionName"].value_counts().to_dict())
print("Drivers:", laps_raw["Driver"].nunique(), "| Teams:", laps_raw["Team"].nunique())
""")

code(r"""
telemetry_raw = load_raw_telemetry(laps_raw["SessionId"].unique())
print("Telemetry table shape:", telemetry_raw.shape)
print("Telemetry samples per lap (median):", int(telemetry_raw.groupby("LapId").size().median()))
display(telemetry_raw.sample(5, random_state=SEED))
display(telemetry_raw.dtypes.astype(str).to_frame("dtype").T)
display(telemetry_raw[["Distance", "Speed", "RPM", "Throttle", "Brake", "nGear", "DRS"]].describe().T.round(2))
""")

md(r"""
### Telemetry data dictionary (raw columns)

| Column | Unit | Meaning | Role |
|---|---|---|---|
| `Time` | s | time since the lap started | alignment only |
| `Distance` | m | distance driven since the lap started (integrated from speed) | converted to **relative distance** 0–1 |
| `Speed` | km/h | car speed | input signal |
| `RPM` | 1/min | engine revolutions per minute | input signal |
| `Throttle` | % | accelerator pedal position (0–100) | input signal |
| `Brake` | 0/1 | brake pedal pressed | input signal |
| `nGear` | – | selected gear (1–8) | input signal |
| `DRS` | code | drag reduction system state | **not used** (DRS zones are set per event and the encoding changed between seasons) |
""")

md(r"""
## 1.4 · Data cleaning

### 1.4.1 Missing values
""")

code(r"""
print("Missing values in the lap table (columns with any):")
missing_laps = laps_raw.isna().sum()
display(missing_laps[missing_laps > 0].to_frame("missing").assign(pct=lambda d: (d["missing"] / len(laps_raw) * 100).round(1)))
print("Missing values in the telemetry table:")
display(telemetry_raw.isna().sum().to_frame("missing").T)
""")

md(r"""
**Interpretation & decisions**
- Missing `LapTime_s` means the lap was not completed or not timed (e.g. aborted laps, in-laps after a red flag). These laps are **removed** by the `has_lap_time` rule — imputing a lap time would invent a lap.
- `DeletedReason` is empty for laps that were not deleted — this is "not applicable", not a data error.
- Missing weather values are rare; laps with unknown rainfall are treated as *not dry* (conservative).
- Telemetry contains missing readings only if listed above; `validate_lap` drops such rows only if they are ≤ 5 % of a lap, otherwise rejects the lap. **No imputation of telemetry values is needed.**
""")

md(r"""
### 1.4.2 Duplicates
""")

code(r"""
dup_lap_ids = laps_raw["LapId"].duplicated().sum()
dup_lap_rows = laps_raw.duplicated().sum()
dup_tel_rows = telemetry_raw.duplicated().sum()
dup_tel_samples = telemetry_raw.duplicated(subset=["LapId", "Time"]).sum()
print("Duplicated lap rows:", dup_lap_rows, "| duplicated LapId:", dup_lap_ids)
print("Fully duplicated telemetry rows:", dup_tel_rows, "| duplicated (LapId, Time) samples:", dup_tel_samples)
""")

md(r"""
### 1.4.3 Invalid values and inconsistent types
We check every telemetry signal against fixed **physical** limits (decided before modelling, independent of the target).
""")

code(r"""
checks = []
for col, (low, high) in VALID_RANGES.items():
    values = telemetry_raw[col]
    checks.append({"signal": col, "valid range": f"{low}–{high}", "min": values.min(), "max": values.max(),
                   "below": int((values < low).sum()), "above": int((values > high).sum())})
display(pd.DataFrame(checks))
above_100 = telemetry_raw.loc[telemetry_raw["Throttle"] > 100, "Throttle"]
print(f"Throttle > 100 %: {len(above_100)} samples in {telemetry_raw.loc[above_100.index, 'LapId'].nunique()} laps; values:",
      np.round(np.sort(above_100.unique()), 1)[:10])
print("Gear values:", sorted(telemetry_raw["nGear"].unique()), "| Brake values:", sorted(telemetry_raw["Brake"].unique()))
print("Boolean columns stored as:", laps_raw[["IsAccurate", "Deleted", "Rainfall", "PitOutLap"]].dtypes.astype(str).to_dict())
""")

md(r"""
**Decisions**
- **Throttle slightly above 100 %** (≤ 105) is a known FastF1/F1 sensor artefact (a pedal cannot exceed 100 %). These samples are **clipped to 100 %** inside `validate_lap` (same rule in training and in the app). Values > 105 would make the lap invalid.
- Gear 0 (neutral) only appears in slow pit/garage phases, which the eligibility rules remove.
- Boolean flags are read as `True/False`; `TrackStatus` is a text code (e.g. `"12"` = green then yellow) and is handled as text.
""")

md(r"""
### 1.4.4 Lap eligibility rules (sample definition)
A qualifying session contains out-laps, cool-down laps, in-laps, laps under yellow flags, deleted laps and — in some sessions — wet laps. These are **not** representative full-attack laps. The rules below were **fixed before any model was trained** (see `docs/EXPERIMENT_LOG.md`, E0) and use only timing metadata, never the model or the target.
""")

code(r"""
laps = flag_eligibility(laps_raw)
display(pd.DataFrame({"rule": list(RULES), "meaning": list(RULES.values()),
                      "laps passing": [int(laps[r].sum()) for r in RULES],
                      "laps failing": [int((~laps[r]).sum()) for r in RULES]}))

# Sequential effect ("waterfall"): how many laps remain after applying the rules one by one
remaining, keep = [], pd.Series(True, index=laps.index)
for rule in RULES:
    keep &= laps[rule]
    remaining.append({"after rule": rule, "laps remaining": int(keep.sum())})
display(pd.DataFrame(remaining))
""")

code(r"""
print("Why were laps removed for weather? Compounds of laps that failed 'slick_tyres' or 'no_rain':")
wet = laps[(~laps["slick_tyres"]) | (~laps["no_rain"])]
display(pd.crosstab(wet["SessionId"], wet["Compound"].fillna("unknown")))
""")

code(r"""
is_quali = ~laps["SessionName"].str.startswith("Practice")
print("Eligible QUALIFYING-type laps per circuit and season:")
display(pd.crosstab(laps.loc[is_quali & laps["eligible"], "Circuit"], laps.loc[is_quali & laps["eligible"], "Season"]))
""")

md(r"""
### 1.4.5 Coverage problem and the pre-registered fallback
Two qualifying sessions were **wet**: Silverstone 2022 and Spa-Francorchamps 2024 → **0 dry laps**. Without these, (a) a model trained on 2022 never sees Silverstone, and (b) the 2024 validation season contains no Spa lap, so Spa could not be validated at all (our feasibility experiment, `docs/EXPERIMENT_LOG.md` E1, showed exactly this: season-CV accuracy capped at ≈ 0.93).

Our sampling policy, written down **before** any model was trained, says: *if a circuit-season has fewer than 30 eligible qualifying laps, add the practice sessions (FP1–FP3) of the same event with exactly the same eligibility rules.* This depends only on lap counts, never on model results. It applies to the 2022 British GP and the 2024 Belgian GP only; every 2025 (test) event already had enough laps.

Note: practice laps within 107 % include some laps with more fuel (race simulations). They are genuine, dry, green-flag laps of the same circuit — slightly more varied than qualifying laps, which makes the training data more realistic rather than easier.
""")

code(r"""
eligible_laps = laps[laps["eligible"]].copy()
print("Eligible laps per session type:")
display(pd.crosstab(eligible_laps["SessionName"], eligible_laps["Season"]))
print("Eligible laps per circuit and season (all session types, before telemetry validation):")
display(pd.crosstab(eligible_laps["Circuit"], eligible_laps["Season"], margins=True))
""")

md(r"""
### 1.4.6 Telemetry validation (`validate_lap`)
Each eligible lap must also pass the telemetry checks of `features.validate_lap`: required columns, numeric types, ≤ 5 % bad rows, valid physical ranges, ≥ 150 samples, lap distance between 3.0 and 7.5 km (shortest to longest F1 lap) and no gap larger than 5 % of the lap.
""")

code(r"""
eligible_tel = telemetry_raw[telemetry_raw["LapId"].isin(eligible_laps["LapId"])]
rejections = []
for lap_id, lap_tel in eligible_tel.groupby("LapId"):
    try:
        validate_lap(lap_tel)
    except LapValidationError as error:
        rejections.append({"LapId": lap_id, "reason": str(error)})
missing_tel = set(eligible_laps["LapId"]) - set(eligible_tel["LapId"])
rejections += [{"LapId": lap_id, "reason": "no telemetry file"} for lap_id in sorted(missing_tel)]
rejections = pd.DataFrame(rejections, columns=["LapId", "reason"])
print("Eligible laps rejected by telemetry validation:", len(rejections))
display(rejections.head(10))

clean_laps = eligible_laps[~eligible_laps["LapId"].isin(rejections["LapId"])].copy()
clean_tel = eligible_tel[eligible_tel["LapId"].isin(clean_laps["LapId"])].copy()
print("Final clean dataset:", len(clean_laps), "laps |", f"{len(clean_tel):,}", "telemetry rows")
""")

md(r"""
### 1.4.7 Before / after data-quality evidence
""")

code(r"""
quality = pd.DataFrame({
    "raw": [len(laps_raw), laps_raw["LapTime_s"].isna().sum(), (~laps["not_pit_lap"]).sum(),
            (~laps["green_flag"]).sum(), ((~laps["slick_tyres"]) | (~laps["no_rain"])).sum(),
            (telemetry_raw["Throttle"] > 100).sum(), laps_raw["Driver"].nunique()],
    "clean": [len(clean_laps), clean_laps["LapTime_s"].isna().sum(), (~clean_laps["not_pit_lap"]).sum(),
              (~clean_laps["green_flag"]).sum(), ((~clean_laps["slick_tyres"]) | (~clean_laps["no_rain"])).sum(),
              (clean_tel["Throttle"] > 100).sum(), clean_laps["Driver"].nunique()],
}, index=["laps", "laps without lap time", "pit in/out laps", "non-green laps", "wet laps",
          "throttle samples > 100 % (clipped later)", "drivers"])
display(quality)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, (title, table) in zip(axes, [("Raw laps", laps_raw), ("Clean laps", clean_laps)]):
    sns.countplot(data=table, x="Circuit", hue="Season", order=CIRCUITS, ax=ax, palette="rocket")
    ax.set_title(f"{title} per circuit and season (n = {len(table)})"); ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG / "01_laps_before_after.png", dpi=120); plt.show()
""")

md(r"""
---
# TASK 2 — Season-Aware Split, Feature Engineering, EDA & Preprocessing

## 2.1 · Season-aware data split (decided before EDA)
Laps from the **same session are strongly correlated**: same track conditions, same cars, same driver lines, often several laps by the same driver minutes apart. An ordinary random split would put almost identical laps into training and test and give an over-optimistic score.

We therefore split **by season**:

| Partition | Seasons | Use |
|---|---|---|
| **Training** | 2022, 2023 | fit models; leave-one-season-out cross-validation (2 folds — each fold contains all 6 circuits) |
| **Development validation** | 2024 | compare feature sets, models, default vs tuned → model selection |
| **Final test** | 2025 | untouched until the model is locked; evaluated **once** |

The final test set is separated **now**. EDA, feature selection and tuning use only 2022–2024.
""")

code(r"""
TRAIN_SEASONS, VALID_SEASON, TEST_SEASON = [2022, 2023], 2024, 2025
clean_laps["Partition"] = np.select(
    [clean_laps["Season"].isin(TRAIN_SEASONS), clean_laps["Season"] == VALID_SEASON, clean_laps["Season"] == TEST_SEASON],
    ["train", "validation", "test"], default="unused")
split_table = pd.crosstab(clean_laps["Circuit"], clean_laps["Partition"])[["train", "validation", "test"]]
split_table.loc["TOTAL"] = split_table.sum()
display(split_table)
display(clean_laps.groupby("Partition").agg(laps=("LapId", "size"), seasons=("Season", lambda s: sorted(s.unique())),
                                            sessions=("SessionId", "nunique"), drivers=("Driver", "nunique"),
                                            teams=("Team", "nunique")).loc[["train", "validation", "test"]])

# Integrity: no lap or session appears in two partitions
assert clean_laps["LapId"].is_unique
assert clean_laps.groupby("SessionId")["Partition"].nunique().max() == 1
dev_laps = clean_laps[clean_laps["Partition"] != "test"].copy()
test_laps = clean_laps[clean_laps["Partition"] == "test"].copy()   # sealed until Section 3.6
print("Every session belongs to exactly one partition ✔ | development laps:", len(dev_laps), "| sealed test laps:", len(test_laps))
""")

md(r"""
## 2.2 · Feature engineering — from raw telemetry to a lap fingerprint
A lap has hundreds of irregularly spaced telemetry samples, and circuits have different lengths. A classifier needs **one fixed-length row per lap**.

**Step 1 — Relative distance.** `RelativeDistance = (Distance − start) / (end − start)` → 0 = start/finish line, 1 = end of lap. This aligns laps of different drivers and **removes the absolute circuit length** (which would be a trivial give-away).

**Step 2 — Resampling.** Every signal is linearly interpolated (`np.interp`) onto **1000 equally spaced points** along the lap. This removes irregular sampling: a 4 Hz and a 9 Hz recording of the same lap give almost the same profile.

**Step 3a — 23 statistical features** (whole lap, computed on the profile, so percentages are *shares of lap distance*):

| Feature | Formula | Purpose |
|---|---|---|
| `speed_mean`, `speed_median` | mean / median of Speed | overall circuit speed (Monza fast, Monaco slow) |
| `speed_max`, `speed_min`, `speed_range` | max, min, max − min | longest straight / slowest hairpin |
| `speed_std` | standard deviation of Speed | stop-and-go vs flowing circuit |
| `rpm_mean`, `rpm_std` | mean / std of RPM | engine load pattern |
| `throttle_mean` | mean Throttle | how much of the lap is spent accelerating |
| `full_throttle_pct` | % of lap with Throttle ≥ 98 % | "power circuit" indicator |
| `braking_pct` | % of lap with Brake on | number/length of braking zones |
| `gear_changes` | number of changes of the rounded gear | how twisty the lap is |
| `gear_mean`, `gear_1_pct` … `gear_8_pct` | mean gear, % of lap in each gear | corner-speed mix |
| `high_speed_pct`, `low_speed_pct` | % of lap ≥ 250 km/h, < 120 km/h | fast vs slow sections |

**Step 3b — "Circuit DNA" segment features** (our main idea). The lap is cut into *N* equal parts of relative distance. For every segment we store the mean speed, mean RPM, mean throttle, mean gear and braking %. Example: `segment_07_mean_speed` = average speed between 12 % and 14 % of the lap (N = 50). Because the segments are **in lap order**, the fingerprint keeps *where* the straights, braking zones and slow corners are — a sequence that is unique to each circuit. With N = 50 → 5 × 50 = 250 features; N = 20 → 100 features.

All three steps are deterministic and use only the lap's own data (no information from other laps or from the target), so they can be applied before splitting without leakage. The same function `extract_features` is used by the Streamlit app.
""")

code(r"""
example_id = dev_laps.query("Circuit == 'Monza'")["LapId"].iloc[0]
example_raw = clean_tel[clean_tel["LapId"] == example_id]
example_profile = resample_lap(validate_lap(example_raw))
print(f"Example lap {example_id}: {len(example_raw)} raw samples -> {len(example_profile)} profile points")

fig, ax = plt.subplots(figsize=(14, 3.5))
rel = (example_raw["Distance"] - example_raw["Distance"].min()) / (example_raw["Distance"].max() - example_raw["Distance"].min())
ax.plot(rel, example_raw["Speed"], ".", ms=3, color="grey", label="raw samples (irregular)")
ax.plot(example_profile["RelativeDistance"], example_profile["Speed"], color="#E10600", lw=1.2, label="resampled profile (1000 points)")
seg_speed = example_profile["Speed"].to_numpy().reshape(50, 20).mean(axis=1)
ax.step(np.arange(50) / 50, seg_speed, where="post", color="black", lw=1.5, label="50 segment means (Circuit DNA)")
ax.set(xlabel="Relative lap distance", ylabel="Speed (km/h)", title="From raw telemetry to the Circuit DNA fingerprint (one Monza lap)")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "02_feature_engineering_example.png", dpi=120); plt.show()
""")

code(r"""
CONFIG_COMBINED = {"feature_set": "combined", "n_segments": 50}
CONFIG_SEG20 = {"feature_set": "segments", "n_segments": 20}

start = time.perf_counter()
features_50, rejected_50 = build_feature_table(clean_laps, clean_tel, CONFIG_COMBINED)
features_20, rejected_20 = build_feature_table(clean_laps, clean_tel, CONFIG_SEG20)
print(f"Feature extraction for {len(clean_laps)} laps x 2 configurations: {time.perf_counter() - start:.1f} s")
print("Rejected during extraction:", len(rejected_50), len(rejected_20))

STAT_FEATURES = feature_names({"feature_set": "statistical"})
SEG50_FEATURES = feature_names({"feature_set": "segments", "n_segments": 50})
SEG20_FEATURES = feature_names(CONFIG_SEG20)
COMBINED_FEATURES = feature_names(CONFIG_COMBINED)
print("Statistical:", len(STAT_FEATURES), "| 20 segments:", len(SEG20_FEATURES),
      "| 50 segments:", len(SEG50_FEATURES), "| combined:", len(COMBINED_FEATURES))

META_COLS = ["LapId", "Season", "Circuit", "SessionId", "SessionName", "Driver", "Team", "Partition"]
# Two tables: segment names (segment_01_...) mean different distances for N=20 and N=50
data = clean_laps[META_COLS].merge(features_50, on="LapId")
data20 = clean_laps[META_COLS].merge(features_20, on="LapId")
assert len(data) == len(data20) == len(clean_laps) and data["LapId"].is_unique
data.to_csv(ROOT / "data" / "processed" / "lap_features.csv.gz", index=False, compression="gzip")
clean_laps.drop(columns=list(RULES) + ["eligible"]).to_csv(ROOT / "data" / "cleaned" / "clean_laps.csv", index=False)
print("Saved data/processed/lap_features.csv.gz", data.shape)
dev = data[data["Partition"] != "test"].reset_index(drop=True)
display(dev[META_COLS[:3] + STAT_FEATURES[:8]].sample(5, random_state=SEED))
""")

md(r"""
## 2.3 · Exploratory Data Analysis (development data 2022–2024 only)

### A) Univariate analysis — target and lap-level features
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.countplot(data=dev, x="Circuit", order=CIRCUITS, palette=PALETTE, hue="Circuit", legend=False, ax=axes[0])
axes[0].set_title("Class distribution (development laps)"); axes[0].tick_params(axis="x", rotation=20)
for c in axes[0].containers: axes[0].bar_label(c)
share = dev["Circuit"].value_counts(normalize=True).reindex(CIRCUITS) * 100
sns.countplot(data=dev, x="Season", hue="Circuit", hue_order=CIRCUITS, palette=PALETTE, ax=axes[1])
axes[1].set_title("Laps per season and circuit")
plt.tight_layout(); plt.savefig(FIG / "03_class_distribution.png", dpi=120); plt.show()
print("Class shares (%):", share.round(1).to_dict(), "| imbalance ratio max/min:", round(share.max() / share.min(), 2))
""")

code(r"""
key_stats = ["speed_mean", "speed_max", "speed_min", "full_throttle_pct", "braking_pct", "rpm_mean", "gear_mean", "gear_changes"]
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
for ax, col in zip(axes.ravel(), key_stats):
    sns.histplot(dev[col], bins=40, kde=True, ax=ax, color="#E10600")
    ax.set_title(col)
plt.suptitle("Distributions of key lap features (all development laps)", y=1.0)
plt.tight_layout(); plt.savefig(FIG / "04_histograms.png", dpi=120); plt.show()
display(dev[key_stats].agg(["skew", "kurt"]).T.round(2))
""")

md(r"""
Most whole-lap features are **multi-modal** (several separate peaks), not normally distributed. Each peak is one circuit — e.g. `speed_mean` has a low peak (Monaco) and a high peak (Monza). This multi-modality is the first sign that the features separate the circuits. Skewness/kurtosis are therefore not useful for transformations here: we do **not** log-transform, because tree models do not need it and KNN uses standardisation.
""")

code(r"""
sample_tel = clean_tel[clean_tel["LapId"].isin(dev["LapId"])].sample(200_000, random_state=SEED)
fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
sns.histplot(sample_tel["Speed"], bins=60, ax=axes[0], color="#E10600"); axes[0].set_title("Speed (km/h)")
sns.histplot(sample_tel["RPM"], bins=60, ax=axes[1], color="#333333"); axes[1].set_title("RPM")
sns.histplot(sample_tel["Throttle"], bins=50, ax=axes[2], color="#10AC84"); axes[2].set_title("Throttle (%)")
sns.countplot(x=sample_tel["Brake"], ax=axes[3], color="#F5A623"); axes[3].set_title("Brake (0/1)")
sns.countplot(x=sample_tel["nGear"].astype(int), ax=axes[4], color="#2E86DE"); axes[4].set_title("Gear")
plt.suptitle("Raw telemetry sample distributions (200,000 random samples of development laps)", y=1.03)
plt.tight_layout(); plt.savefig(FIG / "05_raw_signal_distributions.png", dpi=120); plt.show()
""")

md(r"""
Throttle is almost **binary** (mostly 0 % or 100 %) — F1 drivers are either flat out or off the throttle, which is why `full_throttle_pct` is a meaningful feature. Brake is on for only a small part of the lap, and 8th gear is the most frequent gear because most of a lap is spent on straights.

### B) Boxplots — spread and unusual values per circuit
""")

code(r"""
fig, axes = plt.subplots(2, 4, figsize=(17, 7))
for ax, col in zip(axes.ravel(), key_stats):
    sns.boxplot(data=dev, x="Circuit", y=col, order=CIRCUITS, palette=PALETTE, hue="Circuit", legend=False, ax=ax, fliersize=2)
    ax.set_title(col); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(FIG / "06_boxplots_by_circuit.png", dpi=120); plt.show()
""")

md(r"""
### C) Outlier detection (IQR) — and why we keep the outliers
The IQR rule flags a value as an outlier if it is below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. Because the features are multi-modal by circuit, we apply IQR **within each circuit** (otherwise every Monaco lap would be an "outlier").
""")

code(r"""
def iqr_outliers(group, col):
    q1, q3 = group[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((group[col] < q1 - 1.5 * iqr) | (group[col] > q3 + 1.5 * iqr))

outlier_report = []
for col in key_stats:
    flags = dev.groupby("Circuit", group_keys=False)[[col, "Circuit"]].apply(lambda g: iqr_outliers(g, col))
    outlier_report.append({"feature": col, "outlier laps (within circuit)": int(flags.sum()),
                           "pct": round(flags.mean() * 100, 2)})
outlier_report = pd.DataFrame(outlier_report)
display(outlier_report)

flags_speed = dev.groupby("Circuit", group_keys=False)[["speed_mean", "Circuit"]].apply(lambda g: iqr_outliers(g, "speed_mean"))
print("Example: laps with unusual mean speed for their circuit")
display(dev.loc[flags_speed[flags_speed].index, ["LapId", "Circuit", "Driver", "speed_mean", "speed_max", "full_throttle_pct"]].head(8))
""")

md(r"""
**Decision: keep all outliers.** The flagged laps passed every validity rule (green flag, dry, accurate, within 107 %) and their values are physically possible. They come from genuine racing situations — a slipstream on a straight (higher top speed), a small mistake, a different set-up or track evolution during the session. Removing them would make the test conditions unrealistically clean and would remove difficult but real samples. Domain-based **range validation** (Section 1.4.3) already removed impossible values. Tree models are robust to extreme values, and KNN uses standardised features.
""")

md(r"""
### D) Bivariate analysis — features vs. target
""")

code(r"""
summary = dev.groupby("Circuit")[["speed_mean", "speed_max", "speed_min", "full_throttle_pct", "braking_pct",
                                  "gear_changes", "rpm_mean", "low_speed_pct", "high_speed_pct"]].mean().round(1)
summary["laps"] = dev["Circuit"].value_counts()
display(summary.sort_values("speed_mean"))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=dev, x="speed_mean", y="full_throttle_pct", hue="Circuit", hue_order=CIRCUITS, palette=PALETTE, s=18, alpha=.7, ax=axes[0])
axes[0].set_title("Mean speed vs full-throttle share")
sns.scatterplot(data=dev, x="braking_pct", y="gear_changes", hue="Circuit", hue_order=CIRCUITS, palette=PALETTE, s=18, alpha=.7, ax=axes[1])
axes[1].set_title("Braking share vs number of gear changes")
plt.tight_layout(); plt.savefig(FIG / "07_scatter_by_circuit.png", dpi=120); plt.show()
""")

md(r"""
Two pairs of simple features already form clear clusters: Monza (fast, long full-throttle) and Monaco (slow, many gear changes) are isolated. **Bahrain, Silverstone, Suzuka and Spa overlap** in these 2-D views — their average speed and throttle use are similar. Whole-lap statistics alone may therefore confuse these circuits; the *order* of events within the lap (segment features) should help.

### E) Correlation and multicollinearity
""")

code(r"""
corr = dev[STAT_FEATURES].corr()
plt.figure(figsize=(13, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, square=True, cbar_kws={"shrink": .7})
plt.title("Correlation of the 23 statistical features (development laps)")
plt.tight_layout(); plt.savefig(FIG / "08_correlation_heatmap.png", dpi=120); plt.show()
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().sort_values(key=abs, ascending=False)
print("Most correlated feature pairs:"); display(pairs.head(8).round(3).to_frame("Pearson r"))
""")

code(r"""
from statsmodels.stats.outliers_influence import variance_inflation_factor
# speed_range = max - min and the 8 gear shares sum to ~100 % -> exact linear dependencies, so they are left out
vif_cols = [c for c in STAT_FEATURES if c != "speed_range" and not (c.startswith("gear_") and c.endswith("_pct"))]
X_vif = dev[vif_cols].assign(const=1.0)
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(len(vif_cols))], index=vif_cols, name="VIF")
display(vif.sort_values(ascending=False).round(1).to_frame())
print("Features with VIF > 10:", int((vif > 10).sum()), "of", len(vif))
""")

md(r"""
**Multicollinearity is strong** (VIF ≫ 10 for speed, RPM and throttle features), which is expected: a faster lap has higher RPM, more full throttle and less braking. This would be a problem for interpreting the coefficients of a *linear* model, but **KNN, Decision Trees and Random Forests do not estimate coefficients**, so we keep the features. For explanations we remember that SHAP credit may be shared between correlated features.

### F) Formula 1-specific analysis — the circuit fingerprints
""")

code(r"""
def mean_profiles(lap_ids, n_points=200):
    # average resampled profile of many laps (200 points for plotting)
    profiles = []
    for lap_id, lap_tel in clean_tel[clean_tel["LapId"].isin(lap_ids)].groupby("LapId"):
        profiles.append(resample_lap(validate_lap(lap_tel), n_points).assign(LapId=lap_id))
    return pd.concat(profiles, ignore_index=True)

dev_profiles = mean_profiles(dev["LapId"]).merge(dev[["LapId", "Circuit", "Season", "Driver"]], on="LapId")
signals = [("Speed", "Speed (km/h)"), ("Throttle", "Throttle (%)"), ("Brake", "Brake on (share of laps)"), ("nGear", "Gear")]
fig, axes = plt.subplots(len(signals), 1, figsize=(15, 13), sharex=True)
for ax, (signal, label) in zip(axes, signals):
    stats = dev_profiles.groupby(["Circuit", "RelativeDistance"])[signal].agg(["mean", "std"]).reset_index()
    for circuit in CIRCUITS:
        s = stats[stats["Circuit"] == circuit]
        ax.plot(s["RelativeDistance"], s["mean"], color=PALETTE[circuit], lw=1.4, label=circuit)
        if signal == "Speed":
            ax.fill_between(s["RelativeDistance"], s["mean"] - s["std"], s["mean"] + s["std"], color=PALETTE[circuit], alpha=.12)
    ax.set_ylabel(label)
axes[0].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.25))
axes[-1].set_xlabel("Relative lap distance (0 = start line, 1 = finish line)")
plt.suptitle("Average telemetry fingerprint of each circuit (development laps; band = ±1 std of speed)", y=0.995)
plt.tight_layout(); plt.savefig(FIG / "09_circuit_fingerprints.png", dpi=120); plt.show()
""")

code(r"""
dna = dev.groupby("Circuit")[[f"segment_{i:02d}_mean_speed" for i in range(1, 51)]].mean().reindex(CIRCUITS)
dna.columns = range(1, 51)
fig, axes = plt.subplots(2, 1, figsize=(15, 6.5))
sns.heatmap(dna, cmap="inferno", ax=axes[0], cbar_kws={"label": "mean speed (km/h)"})
axes[0].set_title("Circuit DNA barcode — mean speed in each of the 50 segments"); axes[0].set_xlabel("")
brake_dna = dev.groupby("Circuit")[[f"segment_{i:02d}_braking_pct" for i in range(1, 51)]].mean().reindex(CIRCUITS)
brake_dna.columns = range(1, 51)
sns.heatmap(brake_dna, cmap="Reds", ax=axes[1], cbar_kws={"label": "braking (% of segment)"})
axes[1].set_title("Braking zones — % of each segment with the brake on"); axes[1].set_xlabel("Segment (1 = start of lap, 50 = end)")
plt.tight_layout(); plt.savefig(FIG / "10_circuit_dna_barcode.png", dpi=120); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.2), sharey=True)
for ax, circuit in zip(axes, ["Silverstone", "Spa-Francorchamps"]):
    stats = dev_profiles[dev_profiles["Circuit"] == circuit].groupby(["Season", "RelativeDistance"])["Speed"].mean().reset_index()
    sns.lineplot(data=stats, x="RelativeDistance", y="Speed", hue="Season", palette="viridis", ax=ax, lw=1.2)
    ax.set_title(f"{circuit}: mean speed profile per season")
plt.tight_layout(); plt.savefig(FIG / "11_season_variation.png", dpi=120); plt.show()

variation = (dev.groupby(["Circuit", "Season"])["speed_mean"].mean().unstack().round(1))
display(variation.assign(max_minus_min=variation.max(axis=1) - variation.min(axis=1)))
driver_var = dev.groupby(["Circuit", "Driver"])["speed_mean"].mean().groupby("Circuit").agg(["std", "min", "max"]).round(2)
print("Variation of mean lap speed between drivers (per circuit):"); display(driver_var)
""")

md(r"""
### G) Multivariate view, rare categories and generalisation risks
""")

code(r"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
pca_input = StandardScaler().fit_transform(dev[SEG50_FEATURES])   # exploratory only (not part of the model)
pca = PCA(n_components=2, random_state=SEED).fit(pca_input)
coords = pca.transform(pca_input)
fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=dev["Circuit"], hue_order=CIRCUITS, palette=PALETTE,
                style=dev["Season"], s=22, alpha=.75, ax=ax)
ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%} variance)",
       title="PCA of the 250 Circuit-DNA features (development laps)")
plt.tight_layout(); plt.savefig(FIG / "12_pca_segments.png", dpi=120); plt.show()
""")

code(r"""
laps_per_driver = dev.groupby("Driver").size().sort_values()
print("Drivers with fewer than 10 development laps (rare categories):")
display(laps_per_driver[laps_per_driver < 10].to_frame("laps").T)
cell_counts = pd.crosstab(dev["Circuit"], dev["Season"])
print("Smallest circuit-season cells:", cell_counts.stack().nsmallest(3).to_dict())
""")

md(r"""
### H) EDA findings (evidence-based)

1. **Speed level alone separates the extreme circuits.** Monza has the highest mean speed (≈ 275 km/h), top speed (≈ 344 km/h) and full-throttle share (≈ 80 %); Monaco the lowest mean speed (≈ 190 km/h), the largest braking share (≈ 23 %) and low-speed share (≈ 18 %) (GroupBy summary, scatter plots). These two classes should be almost impossible to confuse. Interestingly, Bahrain — not Monaco — has the most gear changes per lap (≈ 50 vs ≈ 44).
2. **The middle four circuits overlap in whole-lap statistics.** Bahrain, Silverstone, Suzuka and Spa have similar mean speed and throttle use (scatter plots, boxplots). Statistical features alone are therefore at risk of confusing them → motivates the segment-based fingerprint.
3. **The position of events along the lap is circuit-specific and very stable.** The speed/brake profiles and the DNA barcode show each circuit's braking zones and straights at fixed relative positions, and the ±1 std band is narrow. Profiles of the same circuit in different seasons are almost identical, while different circuits differ strongly → segment features should generalise from 2022–2023 to new seasons.
4. **Strong multicollinearity** (VIF ≫ 10, |r| up to ~1) between speed, RPM and throttle features. Not a problem for the chosen non-linear models, but SHAP importance may be shared between correlated features.
5. **Generalisation risks:** the mean lap speed of a circuit changes by 3–10 km/h between seasons (largest for Silverstone, whose 2022 laps come from practice), one driver (COL) has a single development lap, the class shares differ between partitions (Silverstone 30 % of training because of the practice fallback, Spa 35 % of validation), and laps from one session are correlated — which is why we validate on whole unseen seasons and report macro metrics.
""")

md(r"""
## 2.4 · Preprocessing — X, y, schema checks and pipelines
- **X** = engineered telemetry features only (no metadata), **y** = `Circuit`.
- **Missing values:** the feature table has none (laps with insufficient telemetry were rejected), but a `SimpleImputer(median)` is kept inside each pipeline as a safety net for new data; it is fitted on training folds only.
- **Scaling:** `StandardScaler` for KNN (distances need comparable units: RPM ≈ 10,000 vs gear ≈ 5). Trees split on one feature at a time and do not need scaling.
- **Encoding:** no categorical inputs → no encoding needed. The target stays as text labels (scikit-learn handles them).
- **Class imbalance:** checked below; we do not resample.
""")

code(r"""
train = data[data["Partition"] == "train"].reset_index(drop=True)
valid = data[data["Partition"] == "validation"].reset_index(drop=True)
y_train, y_valid = train["Circuit"], valid["Circuit"]
groups_train = train["Season"]   # used ONLY to build the season folds, never as a feature

FEATURE_SETS = {"Statistical (23)": STAT_FEATURES, "Segments N=20 (100)": SEG20_FEATURES,
                "Segments N=50 (250)": SEG50_FEATURES, "Combined: stats + N=50 (273)": COMBINED_FEATURES}
FEATURE_TABLES = {name: (data20 if "N=20" in name else data) for name in FEATURE_SETS}
forbidden = {"Circuit", "EventName", "SessionId", "LapId", "Driver", "Team", "Season", "LapTime_s", "SourceURL"}
for name, cols in FEATURE_SETS.items():
    X_check = FEATURE_TABLES[name][cols]
    assert not forbidden & set(cols), "metadata in features!"
    assert X_check.isna().sum().sum() == 0 and np.isfinite(X_check.to_numpy()).all()
print("Schema checks passed: no metadata columns, no missing or infinite values in any feature set ✔")
print("Train:", train.shape[0], "laps | Validation:", valid.shape[0], "laps")
display(pd.DataFrame({"train %": y_train.value_counts(normalize=True).mul(100).round(1),
                      "validation %": y_valid.value_counts(normalize=True).mul(100).round(1)}).reindex(CIRCUITS))
""")

code(r"""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut, cross_validate, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve)

def make_pipeline(model_name, **params):
    # Same preprocessing for every model; only KNN gets a scaler.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "KNN":
        steps += [("scale", StandardScaler()), ("model", KNeighborsClassifier(**params))]
    elif model_name == "Decision Tree":
        steps += [("model", DecisionTreeClassifier(random_state=SEED, **params))]
    else:
        steps += [("model", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))]
    return Pipeline(steps)

MODEL_NAMES = ["KNN", "Decision Tree", "Random Forest"]
season_cv = list(LeaveOneGroupOut().split(train, y_train, groups_train))
for i, (tr, va) in enumerate(season_cv, 1):
    print(f"Fold {i}: train season {sorted(train.loc[tr, 'Season'].unique())} ({len(tr)} laps) -> "
          f"validate season {sorted(train.loc[va, 'Season'].unique())} ({len(va)} laps), "
          f"circuits in validation fold: {train.loc[va, 'Circuit'].nunique()}")
""")

md(r"""
## 2.5 · Feature-set comparison (statistical vs. segments vs. combined)
Requirement: *compare validation results with and without the new features.* All three **default** models are trained on 2022–2023 and evaluated (a) with leave-one-season-out CV and (b) on the 2024 development validation season.
""")

code(r"""
SCORING = {"accuracy": "accuracy", "precision_macro": "precision_macro", "recall_macro": "recall_macro", "f1_macro": "f1_macro"}
feature_rows = []
for set_name, cols in FEATURE_SETS.items():
    table = FEATURE_TABLES[set_name]
    tr, va = table[table["Partition"] == "train"], table[table["Partition"] == "validation"]
    assert (tr["LapId"].to_numpy() == train["LapId"].to_numpy()).all()   # same laps, same order, same folds
    for model_name in MODEL_NAMES:
        cv = cross_validate(make_pipeline(model_name), tr[cols], y_train, cv=season_cv, scoring=SCORING)
        model = make_pipeline(model_name).fit(tr[cols], y_train)
        pred = model.predict(va[cols])
        feature_rows.append({"feature set": set_name, "model": model_name, "season-CV accuracy": cv["test_accuracy"].mean(),
                             "2024 accuracy": accuracy_score(y_valid, pred),
                             "2024 macro F1": f1_score(y_valid, pred, average="macro")})
feature_comparison = pd.DataFrame(feature_rows)
feature_comparison.to_csv(ROOT / "results" / "feature_set_comparison.csv", index=False)
display(feature_comparison.pivot(index="feature set", columns="model", values="2024 macro F1").round(4)
        .style.background_gradient(cmap="Reds", axis=None).format("{:.4f}"))
display(feature_comparison.round(4))
""")

code(r"""
# Choose the feature representation with the best average 2024 macro F1 of the three default models.
# Ties -> higher season-CV accuracy -> fewer features (simpler).
fs_rank = feature_comparison.groupby("feature set")[["2024 macro F1", "season-CV accuracy"]].mean()
fs_rank["n_features"] = [len(FEATURE_SETS[n]) for n in fs_rank.index]
fs_rank = fs_rank.sort_values(["2024 macro F1", "season-CV accuracy", "n_features"], ascending=[False, False, True])
display(fs_rank.round(4))
SELECTED_SET = fs_rank.index[0]
FEATURES = FEATURE_SETS[SELECTED_SET]
FEATURE_CONFIG = {"Statistical (23)": {"feature_set": "statistical", "n_segments": 50},
                  "Segments N=20 (100)": CONFIG_SEG20,
                  "Segments N=50 (250)": {"feature_set": "segments", "n_segments": 50},
                  "Combined: stats + N=50 (273)": CONFIG_COMBINED}[SELECTED_SET]
assert feature_names(FEATURE_CONFIG) == FEATURES
data = FEATURE_TABLES[SELECTED_SET]
train = data[data["Partition"] == "train"].reset_index(drop=True)
valid = data[data["Partition"] == "validation"].reset_index(drop=True)
X_train, X_valid = train[FEATURES], valid[FEATURES]
print(f"Selected feature representation: {SELECTED_SET} -> {len(FEATURES)} features, config = {FEATURE_CONFIG}")
""")

md(r"""
**Interpretation.** The engineered *Circuit DNA* clearly beats whole-lap statistics: with only the 23 statistical features the Decision Tree reaches 0.916 macro F1 on 2024 and KNN/RF ≈ 0.99, while every segment-based representation lifts KNN and Random Forest to **1.000** and the Decision Tree to ≈ 0.997. Knowing *where* in the lap the car brakes and accelerates is much more informative than knowing *how much* it does overall — exactly the hypothesis behind TRACK DNA. N = 50 and the combined set tie on 2024 macro F1; the combined set (statistics + 50 segments) wins the pre-defined tie-break (higher season-CV accuracy, 0.993 vs 0.982), mainly because the statistical features help the single Decision Tree.
""")

md(r"""
---
# TASK 3 — Models, Validation, Tuning, Evaluation & Explainability

## 3.1 · Model research
The course requires three meaningfully different algorithms (the same three as in our Task 3).

| Model | How it works | Why it suits lap fingerprints | Strength | Limitation | Tuned parameters |
|---|---|---|---|---|---|
| **K-Nearest Neighbors** | Stores all training laps. A new lap is compared with every stored lap using a distance (Euclidean $\sqrt{\sum (a_i-b_i)^2}$ or Manhattan $\sum |a_i-b_i|$); the *k* closest laps vote. | Laps from the same circuit have similar fingerprints → they are neighbours. | Simple, no training, naturally multiclass | Needs **scaling** (RPM ≈ 10⁴ would dominate gear ≈ 5); slow prediction; sensitive to *k* and irrelevant features | `n_neighbors`, `weights`, `metric` |
| **Decision Tree** | Learns yes/no questions (*decision nodes*) such as "segment_23_mean_speed ≤ 180?" until it reaches a *leaf* with a class. Splits are chosen to make the children as pure as possible, measured by **Gini impurity** $1-\sum p_k^2$ or **entropy** $-\sum p_k \log_2 p_k$. | A few speed/brake checks at specific lap positions can separate circuits. | Readable rules, no scaling needed, fast | A deep tree **overfits** (memorises training laps); unstable | `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf` |
| **Random Forest** | **Ensemble** of many trees. Each tree is trained on a **bootstrap sample** (random sampling with replacement = *bagging*) and considers a random subset of features at each split; the forest **votes** (averages class shares). | Many fingerprint features are correlated; random feature subsets make trees diverse, and averaging reduces variance → better generalisation to new seasons. | Accurate, robust to outliers/noise, built-in feature importance, works with SHAP TreeExplainer | Larger, slower, less readable than one tree | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` |

References: scikit-learn documentation — [KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html), [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html), [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html). No deep learning is used — the course scope is classical ML.

## 3.2 · Default baselines
All three models use the same features, the same season folds and the same 2024 validation set. We record training accuracy, season-CV scores, 2024 validation metrics, runtime and model complexity.
""")

code(r"""
def complexity(pipeline):
    model = pipeline.named_steps["model"]
    if isinstance(model, KNeighborsClassifier):
        return f"stores {model.n_samples_fit_} laps x {model.n_features_in_} features"
    if isinstance(model, DecisionTreeClassifier):
        return f"depth {model.get_depth()}, {model.get_n_leaves()} leaves"
    nodes = sum(t.tree_.node_count for t in model.estimators_)
    depth = np.mean([t.get_depth() for t in model.estimators_])
    return f"{len(model.estimators_)} trees, {nodes:,} nodes, mean depth {depth:.1f}"

def evaluate(name, stage, pipeline):
    cv = cross_validate(pipeline, X_train, y_train, cv=season_cv, scoring=SCORING, return_train_score=True)
    start = time.perf_counter(); fitted = clone(pipeline).fit(X_train, y_train); fit_s = time.perf_counter() - start
    start = time.perf_counter(); pred = fitted.predict(X_valid); predict_ms = (time.perf_counter() - start) / len(X_valid) * 1000
    return fitted, {
        "model": name, "stage": stage,
        "train accuracy": accuracy_score(y_train, fitted.predict(X_train)),
        "CV accuracy": cv["test_accuracy"].mean(), "CV accuracy SD": cv["test_accuracy"].std(),
        "CV macro F1": cv["test_f1_macro"].mean(),
        "CV train-fold accuracy": cv["train_accuracy"].mean(),
        "2024 accuracy": accuracy_score(y_valid, pred),
        "2024 macro precision": precision_score(y_valid, pred, average="macro", zero_division=0),
        "2024 macro recall": recall_score(y_valid, pred, average="macro"),
        "2024 macro F1": f1_score(y_valid, pred, average="macro"),
        "fit seconds": fit_s, "predict ms/lap": predict_ms, "complexity": complexity(fitted)}

from sklearn.base import clone
default_models, rows = {}, []
for name in MODEL_NAMES:
    default_models[name], row = evaluate(name, "Default", make_pipeline(name))
    rows.append(row)
baseline_table = pd.DataFrame(rows).set_index("model")
display(baseline_table.drop(columns="stage").round(4))
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 4))
baseline_table[["train accuracy", "CV accuracy", "2024 accuracy"]].plot(kind="bar", ax=ax, color=["#333333", "#F5A623", "#E10600"], rot=0)
ax.set_ylim(max(0, baseline_table[["CV accuracy", "2024 accuracy"]].min().min() - 0.1), 1.005)
ax.set_title("Default models: training vs season-CV vs 2024 validation accuracy (gap = overfitting)")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "13_baseline_overfitting.png", dpi=120); plt.show()
""")

md(r"""
**Reading the table.** Training accuracy is 100 % for all three models (fully grown trees can memorise the training laps; KNN finds the lap itself among its neighbours). What matters is the **gap** to the season-CV and 2024 scores, which are measured on seasons the model has *not* seen. The 2-fold season CV SD describes how much the score changes between the two held-out seasons — with only 2 folds it is a rough indication, not a confidence interval.

## 3.3 · Hyperparameter tuning (GridSearchCV with season folds)
Compact grids chosen to control the main bias–variance trade-off of each model. All candidates use the **same leave-one-season-out folds on 2022–2023**; the 2024 season is then used to check the tuned model.
""")

code(r"""
param_grids = {
    "KNN": {"model__n_neighbors": [1, 3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"]},
    "Decision Tree": {"model__criterion": ["gini", "entropy"], "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_split": [2, 10], "model__min_samples_leaf": [1, 5]},
    "Random Forest": {"model__n_estimators": [100, 300], "model__max_depth": [None, 15],
                      "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 3],
                      "model__max_features": ["sqrt", "log2"]},
}
searches, tuned_models, tuned_rows = {}, {}, []
for name in MODEL_NAMES:
    start = time.perf_counter()
    search = GridSearchCV(make_pipeline(name), param_grids[name], cv=season_cv, scoring=SCORING,
                          refit="f1_macro", n_jobs=1, return_train_score=True)
    search.fit(X_train, y_train)
    searches[name] = search
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    tuned_models[name], row = evaluate(name, "Tuned", make_pipeline(name, **best))
    row["best params"] = str(best); row["search seconds"] = time.perf_counter() - start
    row["candidates"] = len(search.cv_results_["params"])
    tuned_rows.append(row)
    print(f"{name}: {row['candidates']} candidates in {row['search seconds']:.0f} s -> {best}")
tuned_table = pd.DataFrame(tuned_rows).set_index("model")
display(tuned_table[["best params", "CV accuracy", "CV macro F1", "2024 accuracy", "2024 macro F1", "fit seconds"]].round(4))
""")

code(r"""
for name in MODEL_NAMES:
    res = pd.DataFrame(searches[name].cv_results_)
    n_best = (res["rank_test_f1_macro"] == 1).sum()
    print(f"{name}: {n_best} of {len(res)} candidates share the best CV macro F1 ({res['mean_test_f1_macro'].max():.4f}); "
          f"worst candidate {res['mean_test_f1_macro'].min():.4f}")
""")

md(r"""
**Interpretation.** For KNN, larger neighbourhoods (k = 15) removed the last season-CV errors (0.998 → 1.000). For the Random Forest **all 32 candidates** reach 1.000, so tuning cannot improve it — the defaults are already at the ceiling of what this validation can measure. The Decision Tree remains the weakest and least stable model (season-CV 0.97–0.99): a single tree relies on a few thresholds, and a small shift between seasons (e.g. a different braking point) can send a lap down the wrong branch.
""")

md(r"""
## 3.4 · Compare default vs tuned and select the final model
**Selection rule (fixed in advance):** the highest **2024 validation macro F1**; ties → higher season-CV macro F1 → the *default* version (fewer choices made on the data) → shorter fit time. The 2025 test set is still unused.
""")

code(r"""
comparison = pd.concat([baseline_table.assign(stage="Default"), tuned_table]).reset_index()
cols = ["model", "stage", "train accuracy", "CV accuracy", "CV macro F1", "2024 accuracy", "2024 macro precision",
        "2024 macro recall", "2024 macro F1", "fit seconds", "predict ms/lap", "complexity", "best params"]
comparison = comparison[cols]
comparison["stage_order"] = comparison["stage"].map({"Default": 0, "Tuned": 1})
ranking = comparison.sort_values(["2024 macro F1", "CV macro F1", "stage_order", "fit seconds"],
                                 ascending=[False, False, True, True]).drop(columns="stage_order")
display(ranking.round(4))
ranking.to_csv(ROOT / "results" / "model_comparison.csv", index=False)

winner = ranking.iloc[0]
SELECTED_MODEL, SELECTED_STAGE = winner["model"], winner["stage"]
selected_params = ({} if SELECTED_STAGE == "Default"
                   else {k.replace("model__", ""): v for k, v in searches[SELECTED_MODEL].best_params_.items()})
print(f"Selected: {SELECTED_MODEL} ({SELECTED_STAGE}) params={selected_params} | "
      f"2024 macro F1 = {winner['2024 macro F1']:.4f}, season-CV macro F1 = {winner['CV macro F1']:.4f}")
""")

code(r"""
plot_df = comparison.melt(id_vars=["model", "stage"], value_vars=["CV accuracy", "2024 accuracy", "2024 macro F1"])
g = sns.catplot(data=plot_df, x="model", y="value", hue="stage", col="variable", kind="bar", palette=["#555555", "#E10600"], height=3.6, aspect=1.2)
for ax in g.axes.ravel():
    ax.set_ylim(max(0, plot_df["value"].min() - 0.05), 1.005)
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
g.figure.suptitle("Default vs tuned (season CV on 2022-23 and 2024 validation)", y=1.04)
plt.savefig(FIG / "14_default_vs_tuned.png", dpi=120, bbox_inches="tight"); plt.show()
""")

md(r"""
**Decision.** The Random Forest (default settings), the tuned Random Forest and the tuned KNN all reach 1.000 on both season-CV and 2024 validation. Following the rule fixed in advance, ties are broken in favour of the **default** configuration, so the **default Random Forest** is selected (100 trees, Gini, unlimited depth, `max_features="sqrt"`). Besides the tie-break, it is a sensible choice: it is robust to noisy and correlated features, needs no scaling, predicts in ~0.1 ms per lap, and supports exact SHAP explanations.
""")

md(r"""
### 3.4.1 Detailed validation evidence → Academic Appendix
The tables above summarise the validation. The **full evidence** behind them is in the companion notebook [`TRACK_DNA_Academic_Appendix.ipynb`](TRACK_DNA_Academic_Appendix.ipynb). It was added after the final evaluation and uses only 2022–2024 data. It contains:
- the exact fold membership, every fold score (accuracy and macro F1 as mean ± SD) and the train–validation gap of each model, plus a Decision Tree complexity curve;
- why 2 season folds were used instead of 5 random folds. On the same laps, random folds would overstate the Decision Tree (0.9992 vs 0.9794 accuracy);
- out-of-fold predictions, classification reports and confusion matrices. 18 of the Decision Tree's 21 errors are 2023 Spa laps sent to Suzuka by a single speed threshold;
- all 88 GridSearchCV candidates, where each default ranks, and the default-vs-tuned table (identical to `results/model_comparison.csv`);
- an **exploratory** Logistic Regression / SVM comparison. Logistic Regression is also perfect on development data because the Circuit DNA segments make the circuits almost linearly separable. It is not a candidate, and the locked model is unchanged.
""")

md(r"""
## 3.5 · Lock the model and refit on all development data
The selected configuration is now **frozen**. Following standard practice, it is refit on **2022–2024** (all development data, more drivers and conditions) before the single test evaluation. As a final development check (still without the test set) we run a 3-fold leave-one-season-out CV over 2022–2024.
""")

code(r"""
dev_all = data[data["Partition"] != "test"].reset_index(drop=True)
X_dev, y_dev = dev_all[FEATURES], dev_all["Circuit"]
dev_cv = list(LeaveOneGroupOut().split(X_dev, y_dev, dev_all["Season"]))
final_pipeline = make_pipeline(SELECTED_MODEL, **selected_params)
cv3 = cross_validate(final_pipeline, X_dev, y_dev, cv=dev_cv, scoring=SCORING)
print("3-fold leave-one-season-out CV on 2022-2024:",
      {k.replace("test_", ""): np.round(v, 4).tolist() for k, v in cv3.items() if k.startswith("test_")})

start = time.perf_counter()
final_pipeline.fit(X_dev, y_dev)
final_fit_seconds = time.perf_counter() - start
print(f"Final model fitted on {len(X_dev)} laps (2022-2024) in {final_fit_seconds:.1f} s — model is now LOCKED.")
""")

md(r"""
## 3.6 · Final evaluation on the untouched 2025 season (used once)

*Integrity note.* During development, one automated run of an unfinished version of this notebook reached this section by mistake (the guard that should stop development runs before Section 3.6 had not been installed). Its test cell computed predictions in memory and the run crashed in the next cell; nothing was saved, printed or looked at, and no data, feature, model or hyperparameter choice was changed because of it. Details: `docs/FINAL_AUDIT.md`, Section 3.
""")

code(r"""
test = data[data["Partition"] == "test"].reset_index(drop=True)
X_test, y_test = test[FEATURES], test["Circuit"]
test_pred = final_pipeline.predict(X_test)
test_scores = final_pipeline.predict_proba(X_test)
classes = final_pipeline.classes_

test_metrics = {
    "accuracy": accuracy_score(y_test, test_pred),
    "precision_macro": precision_score(y_test, test_pred, average="macro", zero_division=0),
    "recall_macro": recall_score(y_test, test_pred, average="macro"),
    "f1_macro": f1_score(y_test, test_pred, average="macro"),
    "roc_auc_ovr_macro": roc_auc_score(y_test, test_scores, multi_class="ovr", average="macro", labels=classes),
    "test_laps": len(test), "errors": int((test_pred != y_test).sum()),
}
display(pd.Series(test_metrics, name="2025 final test").to_frame().round(4))
report = pd.DataFrame(classification_report(y_test, test_pred, output_dict=True, zero_division=0)).T
display(report.round(4))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, labels=CIRCUITS, ax=axes[0], cmap="Reds", colorbar=False)
axes[0].set_title("Confusion matrix — 2025 test laps"); axes[0].tick_params(axis="x", rotation=30)
for i, circuit in enumerate(classes):
    fpr, tpr, _ = roc_curve((y_test == circuit).astype(int), test_scores[:, i])
    auc = roc_auc_score((y_test == circuit).astype(int), test_scores[:, i])
    axes[1].plot(fpr, tpr, color=PALETTE[circuit], lw=1.6, label=f"{circuit} (AUC = {auc:.4f})")
axes[1].set(xlabel="False positive rate", ylabel="True positive rate"); axes[1].legend(loc="lower right")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8); axes[1].set_title("One-vs-rest ROC curves — 2025 test laps")
plt.tight_layout(); plt.savefig(FIG / "15_confusion_matrix_roc.png", dpi=120); plt.show()
""")

code(r"""
# Simple baselines for comparison (fitted on the same 2022-2024 data, evaluated on the same test laps)
baselines = {
    "Most frequent class (Dummy)": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
    "Stratified random guess (Dummy)": Pipeline([("model", DummyClassifier(strategy="stratified", random_state=SEED))]),
    "Decision Tree depth 3, statistical features": Pipeline([("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
}
baseline_rows = []
for name, pipe in baselines.items():
    cols = STAT_FEATURES if "statistical" in name else FEATURES
    pred = pipe.fit(dev_all[cols], y_dev).predict(test[cols])
    baseline_rows.append({"model": name, "test accuracy": accuracy_score(y_test, pred),
                          "test macro F1": f1_score(y_test, pred, average="macro", zero_division=0)})
baseline_rows.append({"model": f"TRACK DNA: {SELECTED_MODEL} ({SELECTED_STAGE})", "test accuracy": test_metrics["accuracy"],
                      "test macro F1": test_metrics["f1_macro"]})
display(pd.DataFrame(baseline_rows).round(4))

stages = pd.DataFrame({
    "accuracy": [accuracy_score(y_dev, final_pipeline.predict(X_dev)), winner["CV accuracy"], winner["2024 accuracy"],
                 cv3["test_accuracy"].mean(), test_metrics["accuracy"]],
    "macro F1": [f1_score(y_dev, final_pipeline.predict(X_dev), average="macro"), winner["CV macro F1"], winner["2024 macro F1"],
                 cv3["test_f1_macro"].mean(), test_metrics["f1_macro"]]},
    index=["Training (2022-24, refit model)", "Season CV (2022-23, 2 folds)", "Development validation (2024)",
           "Season CV (2022-24, 3 folds)", "FINAL TEST (2025, once)"])
print("Training vs validation vs test — different numbers measure different things:")
display(stages.round(4))
""")

md(r"""
**Interpretation of the final test.** The locked Random Forest classified **all 620 laps of the unseen 2025 season correctly** (accuracy, macro precision, recall and F1 = 1.000; one-vs-rest ROC-AUC = 1.000). Every circuit has precision and recall 1.000, and the confusion matrix is perfectly diagonal. The simple baselines show that this is not trivial: guessing the most frequent class gives 14 %, and a small Decision Tree on whole-lap statistics only 69 %.

Different numbers measure different things: *training* accuracy (laps the model has seen), *season-CV* and *2024 validation* (used to choose the model) and the *final test* (2025, evaluated once). All are 1.000 here, so there is no visible overfitting gap.

### 3.6.1 A perfect score needs extra checks
100 % can also be a symptom of leakage or duplicated data. We therefore check: (1) a confidence interval — 620 laps are a finite sample; (2) whether any test lap is an exact or near copy of a development lap; (3) a **label-permutation test** on development data — if the pipeline leaked the label, a model trained on *shuffled* labels would still score well; (4) that no identifying metadata is in the features.
""")

code(r"""
from scipy.stats import beta
n_test, n_correct = len(test), int((test_pred == y_test).sum())
ci_low = beta.ppf(0.025, n_correct, n_test - n_correct + 1) if n_correct > 0 else 0.0
ci_high = 1.0 if n_correct == n_test else beta.ppf(0.975, n_correct + 1, n_test - n_correct)
print(f"(1) Test accuracy {n_correct}/{n_test}; exact 95 % Clopper-Pearson interval: [{ci_low:.4f}, {ci_high:.4f}]")

# (2) exact duplicates and nearest-neighbour distances (standardised with development statistics)
exact_dups = pd.merge(dev_all[FEATURES].round(6), test[FEATURES].round(6), how="inner")
scaler = StandardScaler().fit(X_dev)
from sklearn.neighbors import NearestNeighbors
nn_dev = NearestNeighbors(n_neighbors=2).fit(scaler.transform(X_dev))
test_to_dev = nn_dev.kneighbors(scaler.transform(X_test), n_neighbors=1)[0][:, 0]
dev_to_dev = nn_dev.kneighbors(scaler.transform(X_dev), n_neighbors=2)[0][:, 1]   # nearest OTHER dev lap
print(f"(2) Identical feature rows shared by development and test: {len(exact_dups)}")
print(f"    Median distance test lap -> nearest development lap: {np.median(test_to_dev):.2f} "
      f"(development lap -> nearest other development lap, often same session: {np.median(dev_to_dev):.2f}); "
      f"minimum test distance: {test_to_dev.min():.2f}")
print(f"    Sessions shared by development and test: {len(set(dev_all['SessionId']) & set(test['SessionId']))}")

# (3) label-permutation test on DEVELOPMENT data (train 2022-23 with shuffled labels, score on 2024)
shuffled = y_train.sample(frac=1, random_state=SEED).to_numpy()
perm_model = make_pipeline(SELECTED_MODEL, **selected_params).fit(X_train, shuffled)
perm_acc = accuracy_score(y_valid, perm_model.predict(X_valid))
print(f"(3) Permutation test: trained on shuffled labels -> 2024 accuracy {perm_acc:.3f} "
      f"(chance level ≈ {y_valid.value_counts(normalize=True).max():.3f} for the largest class)")

# (4) metadata
print("(4) Identifying columns among the model features:", sorted(forbidden & set(FEATURES)) or "none",
      "| all features come from extract_features():", FEATURES == feature_names(FEATURE_CONFIG))
""")

md(r"""
**Conclusion of the checks.** No test lap duplicates a development lap and no session is shared. A test lap is on average somewhat *further* from its nearest development lap (median distance 4.95) than a development lap is from its nearest neighbour, usually a session-mate (4.13), and no test lap is closer than 2.27 — so the model is not simply recognising near-copies of training laps. With shuffled labels the same pipeline scores 0.166 on 2024, i.e. random guessing among six circuits (1/6 ≈ 0.167, even below always predicting the largest class), so the labels cannot leak through the features or the pipeline. The features contain no identifying metadata. The perfect score is therefore genuine **for these six, physically very different circuits** — but 0 errors in 620 laps does not mean the error rate is zero. The Clopper-Pearson interval assumes 620 **independent** laps, which is optimistic: laps by the same driver in the same session are very similar, and all test laps come from only 7 sessions. Counting the 140 driver-session groups instead of laps gives a 95 % lower bound of ≈ 97.4 %, counting the 7 sessions only ≈ 59 % (computed in `docs/FINAL_AUDIT.md`). The honest summary: no error was observed on a new season, the lap-level bound (≈ 99.4 %) is the most optimistic of these bounds, and the result only applies to these six circuits and to similar laps.
""")

md(r"""
## 3.7 · Error analysis
Which test laps were misclassified, with what scores, and why? If there are no errors we study the **least confident** correct predictions instead, because they show where the model is closest to failing.
""")

code(r"""
order = np.argsort(-test_scores, axis=1)
results_test = test[["LapId", "Season", "Circuit", "SessionName", "Driver", "Team"]].copy()
results_test["Predicted"] = test_pred
results_test["Top score"] = test_scores.max(axis=1)
results_test["Runner-up"] = classes[order[:, 1]]
results_test["Runner-up score"] = test_scores[np.arange(len(test)), order[:, 1]]
results_test["Margin"] = results_test["Top score"] - results_test["Runner-up score"]
results_test["Correct"] = results_test["Circuit"] == results_test["Predicted"]
errors = results_test[~results_test["Correct"]]
print(f"Misclassified test laps: {len(errors)} of {len(results_test)}")
display(errors if len(errors) else results_test.nsmallest(8, "Top score"))
print("Accuracy by session type / team (test):")
display(results_test.groupby("SessionName")["Correct"].agg(["mean", "size"]).round(4))
display(results_test.groupby("Team")["Correct"].agg(["mean", "size"]).round(4).T)
""")

code(r"""
# Compare the hardest test laps (errors, or else the 3 least confident) with the average fingerprint
# of their true circuit and of the runner-up circuit (average profiles come from DEVELOPMENT laps).
hard = errors if len(errors) else results_test.nsmallest(3, "Top score")
mean_dev = dev_profiles.groupby(["Circuit", "RelativeDistance"])[["Speed", "Brake"]].mean().reset_index()
fig, axes = plt.subplots(len(hard.head(3)), 1, figsize=(15, 3.6 * len(hard.head(3))), squeeze=False)
for ax, (_, row) in zip(axes[:, 0], hard.head(3).iterrows()):
    lap_profile = resample_lap(validate_lap(clean_tel[clean_tel["LapId"] == row["LapId"]]), 200)
    ax.plot(lap_profile["RelativeDistance"], lap_profile["Speed"], color="black", lw=1.8, label=f"this lap ({row['Driver']})")
    other = row["Predicted"] if row["Predicted"] != row["Circuit"] else row["Runner-up"]
    for circuit, style in [(row["Circuit"], "-"), (other, "--")]:
        m = mean_dev[mean_dev["Circuit"] == circuit]
        ax.plot(m["RelativeDistance"], m["Speed"], style, color=PALETTE[circuit], lw=1.3, label=f"average {circuit}")
    ax.set_title(f"{row['LapId']} | true {row['Circuit']} | predicted {row['Predicted']} (score {row['Top score']:.2f}) | "
                 f"runner-up {row['Runner-up']} ({row['Runner-up score']:.2f})", fontsize=10)
    ax.set_ylabel("Speed (km/h)"); ax.legend(loc="lower right", fontsize=8)
axes[-1, 0].set_xlabel("Relative lap distance")
plt.tight_layout(); plt.savefig(FIG / "16_hardest_test_laps.png", dpi=120); plt.show()
""")

md(r"""
**Error analysis.** There are **no misclassified test laps**, so we studied the least confident ones instead. They are mostly Spa-Francorchamps laps whose runner-up is Silverstone (score ≈ 0.92–0.93 vs ≈ 0.07), and one Suzuka lap (0.90, runner-up Silverstone). Spa and Silverstone are both fast, flowing circuits with similar speed levels (EDA finding 2), and the Spa training data contain practice laps (2024) whose style differs slightly from qualifying. Even these "hard" laps follow the average fingerprint of their true circuit closely (plot above): the braking points and slow corners are at the same relative positions. Performance is identical for all teams and for sprint qualifying laps.
""")

md(r"""
## 3.8 · Reliability analysis
### 3.8.1 How should the model scores be interpreted?
`predict_proba` of a Random Forest is the **share of trees voting** for each circuit (for KNN: the share of neighbours). These numbers sum to 1 but are **not calibrated probabilities** — a score of 0.8 does not guarantee 80 % correctness. We therefore call them **model scores** everywhere (also in the app) and check how they relate to correctness.
""")

code(r"""
from sklearn.calibration import calibration_curve
# Validation-stage model (trained on 2022-23, scored on 2024) — the scores we could inspect before testing
val_model = (tuned_models if SELECTED_STAGE == "Tuned" else default_models)[SELECTED_MODEL]
val_scores = val_model.predict_proba(X_valid)
val_correct = (val_model.predict(X_valid) == y_valid).to_numpy()

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
sns.histplot(results_test["Top score"], bins=20, ax=axes[0], color="#E10600")
axes[0].set_title("Top model score of each 2025 test lap"); axes[0].set_xlabel("top score")
sns.histplot(results_test["Margin"], bins=20, ax=axes[1], color="#333333")
axes[1].set_title("Margin between best and runner-up circuit"); axes[1].set_xlabel("top score − runner-up score")
for name, scores, correct in [("2024 validation", val_scores.max(axis=1), val_correct),
                              ("2025 test", results_test["Top score"].to_numpy(), results_test["Correct"].to_numpy())]:
    frac, mean_score = calibration_curve(correct.astype(int), scores, n_bins=5, strategy="quantile")
    axes[2].plot(mean_score, frac, "o-", label=name)
axes[2].plot([0, 1], [0, 1], "k--", lw=.8, label="perfect calibration")
axes[2].set(xlabel="top model score", ylabel="observed accuracy", title="Reliability diagram (top score vs accuracy)")
axes[2].legend(); plt.tight_layout(); plt.savefig(FIG / "17_reliability.png", dpi=120); plt.show()

score_bins = pd.cut(results_test["Top score"], [0, .5, .7, .9, 1.0001], labels=["≤0.5", "0.5–0.7", "0.7–0.9", ">0.9"])
display(results_test.groupby(score_bins, observed=False)["Correct"].agg(["size", "mean"]).rename(columns={"size": "laps", "mean": "accuracy"}).round(3))
""")

md(r"""
**Reliability.** 619 of 620 test laps have a top score above 0.9 and the smallest margin to the runner-up is about 0.8, so the predictions are not borderline decisions. Because every lap was correct, the reliability diagram lies *above* the diagonal: the vote shares are, if anything, **under-confident** (a score of 0.93 corresponded to 100 % observed accuracy). This confirms that the scores must not be read as probabilities. In the app we therefore show "model score" and the runner-up, and a low top score (e.g. < 0.6, never observed here) should be treated as a reason to review the lap.
""")

md(r"""
### 3.8.2 Robustness checks (descriptive — the model is NOT changed after these)
1. **Unseen drivers:** 2025 laps by drivers who never appear in 2022–2024 (rookies).
2. **Lower sampling rate:** keep every 2nd telemetry sample (≈ 4 Hz, like raw FastF1 car data).
3. **Sensor noise:** add random noise (speed σ = 5 km/h, RPM σ = 200, throttle σ = 3 %).
4. **Wet-weather stress test:** laps excluded *only* because of wet tyres/rain (all seasons, never used for training). The model was trained on dry laps only, so this tests a different condition.
5. **Incomplete lap:** half a lap must be rejected by validation, not classified.
""")

code(r"""
rng = np.random.default_rng(SEED)
test_tel = {lap_id: t for lap_id, t in clean_tel[clean_tel["LapId"].isin(test["LapId"])].groupby("LapId")}

def accuracy_on(lap_ids, labels, transform=lambda t: t):
    preds = []
    for lap_id in lap_ids:
        feats = extract_features(transform(test_tel[lap_id].copy()), FEATURE_CONFIG)
        preds.append(final_pipeline.predict(feats)[0])
    return accuracy_score(labels, preds), len(preds)

def add_noise(t):
    t["Speed"] = (t["Speed"] + rng.normal(0, 5, len(t))).clip(0, 400)
    t["RPM"] = (t["RPM"] + rng.normal(0, 200, len(t))).clip(0, 16000)
    t["Throttle"] = (t["Throttle"] + rng.normal(0, 3, len(t))).clip(0, 100)
    return t

known_drivers = set(dev_all["Driver"])
rookies = test[~test["Driver"].isin(known_drivers)]
robustness = [{"check": "Full 2025 test set (reference)", "laps": len(test), "accuracy": test_metrics["accuracy"]}]
robustness.append({"check": f"Unseen drivers {sorted(rookies['Driver'].unique())}", "laps": len(rookies),
                   "accuracy": accuracy_score(rookies["Circuit"], final_pipeline.predict(rookies[FEATURES])) if len(rookies) else np.nan})
acc, n = accuracy_on(test["LapId"], test["Circuit"], lambda t: t.iloc[::2])
robustness.append({"check": "Every 2nd sample only (~4 Hz)", "laps": n, "accuracy": acc})
acc, n = accuracy_on(test["LapId"], test["Circuit"], add_noise)
robustness.append({"check": "Gaussian sensor noise", "laps": n, "accuracy": acc})
""")

code(r"""
# Wet-weather stress test: laps that fail ONLY the weather rules
base_rules = ["has_lap_time", "not_pit_lap", "accurate_timing", "not_deleted", "green_flag"]
wet_candidates = laps[laps[base_rules].all(axis=1) & ~(laps["slick_tyres"] & laps["no_rain"])].copy()
fastest_wet = wet_candidates.groupby("SessionId")["LapTime_s"].transform("min")
wet_laps = wet_candidates[wet_candidates["LapTime_s"] <= 1.07 * fastest_wet]
wet_rows = []
for lap_id, lap_tel in telemetry_raw[telemetry_raw["LapId"].isin(wet_laps["LapId"])].groupby("LapId"):
    try:
        wet_rows.append(extract_features(lap_tel, FEATURE_CONFIG).assign(LapId=lap_id))
    except LapValidationError:
        pass
wet_data = wet_laps.merge(pd.concat(wet_rows), on="LapId")
wet_data["Predicted"] = final_pipeline.predict(wet_data[FEATURES])
print("Wet laps by session and compound:")
display(pd.crosstab(wet_data["SessionId"], wet_data["Compound"]))
robustness.append({"check": "Wet-weather laps (intermediate/wet tyres or rain)", "laps": len(wet_data),
                   "accuracy": accuracy_score(wet_data["Circuit"], wet_data["Predicted"])})
display(wet_data.assign(correct=wet_data["Circuit"] == wet_data["Predicted"]).groupby("Circuit").agg(
    laps=("LapId", "size"), accuracy=("correct", "mean"), most_common_prediction=("Predicted", lambda s: s.mode()[0])))

half_lap = next(iter(test_tel.values()))
half_lap = half_lap[half_lap["Distance"] < half_lap["Distance"].max() / 2]
try:
    extract_features(half_lap, FEATURE_CONFIG); outcome = "classified (unexpected)"
except LapValidationError as error:
    outcome = f"rejected: {error}"
robustness.append({"check": "Half lap (incomplete input)", "laps": 1, "accuracy": np.nan, "note": outcome})
robustness = pd.DataFrame(robustness)
display(robustness.round(4))
""")

md(r"""
**Robustness.** The model kept 100 % accuracy for 123 laps by drivers who never appear in 2022–2024 (2025 rookies), with half the sampling rate, and with added sensor noise — the resampling to 1000 points and the averaging inside 50 segments make the fingerprint insensitive to these changes. Surprisingly, all **431 wet-weather laps** (intermediate tyres, Silverstone and Spa only) were also recognised, although the model never saw a wet lap: the braking zones and corners stay at the same positions in the rain, only the speeds are lower. This stress test is weaker than it looks: it covers only two circuits, and all wet laps come from 2022–2024 events (Silverstone 2022–2024, Spa 2023–2024) whose *dry* laps are part of the final model's training data — same weekends, drivers and cars. It does not prove robustness to rain in general. An incomplete lap is rejected by validation instead of being classified. Limitation: `validate_lap` only checks the lap length range (3.0–7.5 km), so half of a very long lap (Spa, 7 km → 3.5 km) passes it. After the final evaluation, the **app** received an extra input check (`check_lap_completeness`: `Distance` must start at the line and speed/gear at the end must match the start; thresholds set on 2022–2024 laps only). It is not part of this training/evaluation pipeline and changes no result above. It catches only part of the incomplete laps, so users must still upload complete laps.
""")

md(r"""
## 3.9 · Explainable AI (SHAP)
**Method.** SHAP (SHapley Additive exPlanations) splits a prediction into contributions of the input features, based on Shapley values from game theory: for one lap and one circuit, each feature receives a value that pushes the score for that circuit **up (positive)** or **down (negative)**, and *base value + sum of SHAP values = model output*. For tree ensembles `shap.TreeExplainer` computes these values **exactly and quickly**, which is why SHAP suits our tree-based model.

- **Global explainability** = which features matter *on average over many laps* (what the model has learned in general).
- **Local explainability** = why the model chose a circuit for *one specific lap*.

SHAP describes the model's behaviour, **not causation**: a feature with high SHAP value is used by the model, not necessarily the physical "reason" a circuit is what it is. Correlated features (e.g. speed and RPM in the same segment) can share credit.
""")

code(r"""
import shap
assert SELECTED_MODEL in ("Random Forest", "Decision Tree"), "TreeExplainer requires a tree model"
explainer = shap.TreeExplainer(final_pipeline[-1])
X_test_t = final_pipeline[:-1].transform(X_test)
start = time.perf_counter()
shap_values = np.asarray(explainer.shap_values(X_test_t))          # (laps, features, classes)
print("SHAP values:", shap_values.shape, f"computed in {time.perf_counter() - start:.1f} s")
check = explainer.expected_value + shap_values.sum(axis=1)
print("Additivity check (base + sum of SHAP = model score):", np.allclose(check, test_scores, atol=1e-6))

def feature_group(name):
    if not name.startswith("segment_"):
        return "lap statistics", 0
    signal = name[11:].replace("mean_", "").replace("_pct", "")
    return signal, int(name[8:10])

shap_global = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(shap_values).mean(axis=(0, 2))})
groups = pd.DataFrame([feature_group(f) for f in shap_global["feature"]], columns=["signal", "segment"])
shap_global["signal"], shap_global["segment"] = groups["signal"].to_numpy(), groups["segment"].to_numpy()
for k, circuit in enumerate(classes):
    shap_global[f"mean_abs_shap_{circuit}"] = np.abs(shap_values[:, :, k]).mean(axis=0)
shap_global = shap_global.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
display(shap_global.head(15)[["feature", "signal", "segment", "mean_abs_shap"]].round(4))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={"width_ratios": [1.2, 1]})
top = shap_global.head(20).iloc[::-1]
axes[0].barh(top["feature"], top["mean_abs_shap"], color="#E10600")
axes[0].set(title="Global importance: top 20 features (mean |SHAP| over test laps and circuits)", xlabel="mean |SHAP value|")
by_signal = shap_global.groupby("signal")["mean_abs_shap"].sum().sort_values()
axes[1].barh(by_signal.index, by_signal / by_signal.sum() * 100, color="#333333")
axes[1].set(title="Share of total importance by telemetry signal", xlabel="% of total mean |SHAP|")
plt.tight_layout(); plt.savefig(FIG / "18_shap_global.png", dpi=120); plt.show()
""")

code(r"""
seg_rows = shap_global[shap_global["segment"] > 0]
n_seg = FEATURE_CONFIG["n_segments"]
seg_by_circuit = pd.DataFrame({c: seg_rows.groupby("segment")[f"mean_abs_shap_{c}"].sum() for c in classes}).T.reindex(CIRCUITS)
fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=False)
overall = seg_rows.groupby("segment")["mean_abs_shap"].sum().reindex(range(1, n_seg + 1), fill_value=0)
axes[0].bar(overall.index, overall.values, color="#E10600")
axes[0].set(title="Which parts of the lap matter most? (sum of mean |SHAP| of all signals per segment)", xlabel="segment", ylabel="importance")
sns.heatmap(seg_by_circuit, cmap="Reds", ax=axes[1], cbar_kws={"label": "mean |SHAP| for this circuit's score"})
axes[1].set(title="Segment importance for each circuit's score", xlabel="segment (1 = start of lap)")
plt.tight_layout(); plt.savefig(FIG / "19_shap_segments.png", dpi=120); plt.show()
print("Top 3 segments per circuit:", {c: seg_by_circuit.loc[c].nlargest(3).index.tolist() for c in CIRCUITS})
""")

code(r"""
outlines = pd.read_csv(ROOT / "assets" / "circuit_outlines.csv")
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, circuit in zip(axes.ravel(), CIRCUITS):
    o = outlines[outlines["Circuit"] == circuit]
    seg_index = np.clip((o["RelativeDistance"] * n_seg).astype(int) + 1, 1, n_seg)
    importance = seg_by_circuit.loc[circuit].reindex(seg_index).to_numpy()
    ax.plot(o["X"], o["Y"], color="lightgrey", lw=6, zorder=1)
    sc = ax.scatter(o["X"], o["Y"], c=importance, cmap="Reds", s=10, zorder=2)
    ax.scatter(o["X"].iloc[0], o["Y"].iloc[0], marker="s", color="black", s=60, zorder=3, label="start/finish")
    ax.set_title(circuit); ax.set_aspect("equal"); ax.axis("off")
axes[0, 0].legend(loc="lower left", fontsize=8)
plt.suptitle("Where on the track does the model look? Segment importance (SHAP) drawn on each circuit outline", y=1.0)
plt.tight_layout(); plt.savefig(FIG / "20_shap_on_track.png", dpi=120); plt.show()
""")

code(r"""
k_monaco = list(classes).index("Monaco")
shap.summary_plot(shap_values[:, :, k_monaco], X_test_t, feature_names=FEATURES, max_display=12, show=False, plot_size=(11, 5))
plt.title("Beeswarm for the 'Monaco' score: red = high feature value, right = pushes towards Monaco")
plt.tight_layout(); plt.savefig(FIG / "21_shap_beeswarm_monaco.png", dpi=120); plt.show()

rf_importance = pd.Series(final_pipeline[-1].feature_importances_, index=FEATURES).nlargest(15)
overlap = set(rf_importance.index) & set(shap_global.head(15)["feature"])
print(f"Built-in impurity importance vs SHAP: {len(overlap)} of the top-15 features agree")
""")

md(r"""
**Global interpretation (compared with domain knowledge).**
- **Speed (≈ 36 %) and gear (≈ 28 %)** carry most of the evidence, followed by throttle (≈ 15 %); whole-lap statistics (≈ 8 %), braking (≈ 7 %) and RPM (≈ 6 %) add less. Gear and speed in a segment describe the corner type at that position (hairpin in 2nd gear vs flat-out in 8th), which is what distinguishes layouts.
- The most important single features are **positional**: e.g. `segment_10_mean_speed` (18–20 % of the lap), `segment_03_braking_pct` (4–6 %) and `segment_49_mean_speed` (96–98 %). The model looks at a handful of places where circuits differ most, not at the whole lap.
- The **on-track maps** match well-known characteristics: for **Spa** the evidence sits at the La Source hairpin right after the start line (the only place where a lap begins with heavy braking — segment 3) and at the final chicane before the line (segment 49); for **Monza** on the long full-throttle straights (segments 3, 9, 22); for **Suzuka** at the slow final chicane (segment 47, ≈ 92–94 %); for **Monaco** in slow sections — segments 17–19 around the hairpin (≈ 0.37 of the lap, ≈ 50 km/h, the slowest corner of all six circuits) and segment 41.
- `speed_min` (slowest corner speed) is the most useful lap statistic — Monaco (≈ 46 km/h) and Silverstone (≈ 87 km/h) are extreme.
- SHAP and the forest's built-in impurity importance agree on 13 of the top-15 features, which increases trust in the ranking.

These patterns are associations used by the model, **not causes**; correlated features of neighbouring segments can share or swap credit.
""")

md(r"""
### Local explanation — why this lap?
We explain one test lap per circuit with a SHAP waterfall plot for the **predicted** circuit: the model starts from the base value (average score) and each feature moves the score up (red) or down (blue).
""")

code(r"""
local_examples = results_test.groupby("Circuit").head(1).set_index("Circuit").reindex(CIRCUITS)
def explain_text(i, circuit, top_n=4):
    k = list(classes).index(circuit)
    contrib = pd.Series(shap_values[i, :, k], index=FEATURES).sort_values(key=abs, ascending=False).head(top_n)
    parts = [f"{name} = {X_test.iloc[i][name]:.1f} ({'+' if v > 0 else ''}{v:.3f})" for name, v in contrib.items()]
    return f"Predicted {circuit} with score {test_scores[i, k]:.2f}. Strongest evidence: " + "; ".join(parts)

for circuit in ["Monaco", "Spa-Francorchamps"]:
    i = int(results_test.index[results_test["LapId"] == local_examples.loc[circuit, "LapId"]][0])
    k = list(classes).index(results_test.loc[i, "Predicted"])
    explanation = shap.Explanation(values=shap_values[i, :, k], base_values=explainer.expected_value[k],
                                   data=X_test.iloc[i].to_numpy(), feature_names=FEATURES)
    print(results_test.loc[i, "LapId"], "->", explain_text(i, results_test.loc[i, "Predicted"]))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    plt.title(f"Local explanation: {results_test.loc[i, 'LapId']} (true {circuit})", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / f"22_local_{circuit}.png", dpi=120, bbox_inches="tight"); plt.show()
""")

md(r"""
## 3.10 · Save the complete model and reload it
The **whole fitted pipeline** (imputer + model) is saved together with the feature-extraction configuration, the exact feature order, class labels and the real evaluation results. The Streamlit app loads this file and calls the same `extract_features` function.

> Load `joblib` files only from trusted sources: un-pickling can execute code.
""")

code(r"""
import platform
MODEL_PATH = ROOT / "models" / "track_dna_model.joblib"
MODEL_PATH.parent.mkdir(exist_ok=True)
artifact = {
    "pipeline": final_pipeline, "model_name": SELECTED_MODEL, "stage": SELECTED_STAGE, "params": selected_params,
    "feature_set": SELECTED_SET, "feature_config": FEATURE_CONFIG, "feature_names": FEATURES, "classes": list(classes),
    "trained_on_seasons": sorted(dev_all["Season"].unique().tolist()), "training_laps": len(dev_all),
    "test_season": TEST_SEASON, "test_metrics": test_metrics,
    "validation_metrics": {"cv_accuracy": float(winner["CV accuracy"]), "cv_macro_f1": float(winner["CV macro F1"]),
                           "val_2024_accuracy": float(winner["2024 accuracy"]), "val_2024_macro_f1": float(winner["2024 macro F1"])},
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    "created": time.strftime("%Y-%m-%d %H:%M"),
    "score_note": "Scores are the share of tree votes, not calibrated probabilities.",
}
joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"Saved {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

loaded = joblib.load(MODEL_PATH)
assert np.array_equal(loaded["pipeline"].predict(X_test), test_pred)
assert np.allclose(loaded["pipeline"].predict_proba(X_test), test_scores)
print("Reloaded model reproduces all", len(X_test), "test predictions and scores exactly ✔")
""")

code(r"""
# Real sample laps for the app (random 2025 test laps, 4 per circuit — chosen randomly, NOT by correctness)
SAMPLES = ROOT / "data" / "samples"
SAMPLES.mkdir(exist_ok=True)
for old in SAMPLES.glob("lap_*.csv"): old.unlink()
sample_laps = test.groupby("Circuit").sample(4, random_state=SEED).sample(frac=1, random_state=SEED)
index_rows = []
for n, (_, row) in enumerate(sample_laps.iterrows(), start=1):
    file = f"lap_{n:02d}.csv"
    lap = clean_tel[clean_tel["LapId"] == row["LapId"]][["Time", "Distance", "Speed", "RPM", "Throttle", "Brake", "nGear"]]
    lap.round(3).to_csv(SAMPLES / file, index=False)
    index_rows.append({"file": file, "Circuit": row["Circuit"], "Season": row["Season"], "Session": row["SessionName"],
                       "Driver": row["Driver"], "Team": row["Team"], "LapId": row["LapId"]})
samples_index = pd.DataFrame(index_rows)
samples_index.to_csv(SAMPLES / "samples_index.csv", index=False)

# The reusable prediction function (used by the app) must agree with the notebook pipeline
from predict import predict_lap
agree = []
for _, s in samples_index.iterrows():
    result = predict_lap(pd.read_csv(SAMPLES / s["file"]), loaded)
    notebook_pred = results_test.loc[results_test["LapId"] == s["LapId"], "Predicted"].iloc[0]
    agree.append(result["prediction"] == notebook_pred)
print(f"predict_lap() on {len(samples_index)} saved CSV sample laps agrees with the notebook predictions: {all(agree)}")
assert all(agree)
""")

code(r"""
# Save real results for the Streamlit app and the report
RES = ROOT / "results"
results_test.to_csv(RES / "test_predictions.csv", index=False)
report.to_csv(RES / "classification_report.csv")
pd.DataFrame(confusion_matrix(y_test, test_pred, labels=CIRCUITS), index=CIRCUITS, columns=CIRCUITS).to_csv(RES / "confusion_matrix.csv")
robustness.to_csv(RES / "robustness.csv", index=False)
stages.to_csv(RES / "evaluation_stages.csv")
pd.DataFrame(baseline_rows).to_csv(RES / "baselines.csv", index=False)
shap_global.to_csv(RES / "shap_global.csv", index=False)
seg_by_circuit.to_csv(RES / "shap_segment_by_circuit.csv")

profile_stats = dev_profiles.groupby(["Circuit", "RelativeDistance"])[["Speed", "RPM", "Throttle", "Brake", "nGear"]].agg(["mean", "std"])
profile_stats.columns = [f"{a}_{b}" for a, b in profile_stats.columns]
profile_stats.reset_index().round(4).to_csv(RES / "circuit_profiles.csv", index=False)
dev.groupby("Circuit")[STAT_FEATURES].mean().round(3).to_csv(RES / "circuit_statistics.csv")

summary_json = {
    "selected_model": SELECTED_MODEL, "stage": SELECTED_STAGE, "params": {k: str(v) for k, v in selected_params.items()},
    "feature_set": SELECTED_SET, "n_features": len(FEATURES), "test_metrics": test_metrics,
    "validation_metrics": artifact["validation_metrics"],
    "cv3_2022_2024": {"accuracy": float(cv3["test_accuracy"].mean()), "macro_f1": float(cv3["test_f1_macro"].mean())},
    "dataset": {"clean_laps": len(data), "train_laps": int((data["Partition"] == "train").sum()),
                "validation_laps": int((data["Partition"] == "validation").sum()), "test_laps": len(test),
                "drivers": int(data["Driver"].nunique()), "teams": int(data["Team"].nunique()),
                "sessions": int(data["SessionId"].nunique()), "raw_laps": len(laps_raw),
                "telemetry_rows_raw": len(telemetry_raw)},
}
(RES / "final_metrics.json").write_text(json.dumps(summary_json, indent=2, default=float))
print("Saved:", sorted(p.name for p in RES.glob("*.*")))
""")

md(r"""
**Local interpretation.** For the Monaco lap the model's strongest evidence is a small share of the lap above 250 km/h (`high_speed_pct` ≈ 22.5 %), a very low speed near the end of the lap (`segment_45_mean_speed` ≈ 98 km/h, the slow corners before the finish line) and heavy braking in segment 43. For the Spa lap it is the low RPM in segment 49 (the slow final chicane just before the line), 8th gear in segment 9 (the long flat-out climb after Eau Rouge) and the minimum speed of ≈ 80 km/h (the La Source hairpin). Each lap is explained by features that a race engineer would also point at — slow corners, braking zones and long straights at specific positions in the lap. The Streamlit app shows the same type of explanation for any lap.

---
# 4 · Conclusions

**Results (actual).**
- Dataset: 9,917 raw laps from 32 real sessions → **2,519 clean laps** (31 drivers, 2022–2025) after documented eligibility rules; 2,519 × 273 features.
- Feature engineering: the **Circuit DNA** (50 lap segments) clearly outperforms whole-lap statistics (Decision Tree 2024 macro F1 0.92 → 0.998).
- Model selection on development data only: **Random Forest (default)**, 1.000 season-CV and 1.000 on the 2024 validation season; tuning could not improve it.
- **Final test on the unseen 2025 season: 620/620 laps correct — accuracy and macro F1 = 1.000** (95 % CI ≥ 0.994), with leakage, duplication and permutation checks passed, and unchanged accuracy in descriptive robustness checks (new drivers, lower sampling rate, noise, wet laps from training-season events). The 620 laps come from 7 sessions, so the lap-level interval is optimistic (Section 3.6.1).
- SHAP shows that the model relies on circuit-specific positions in the lap (braking zones, slow corners, long straights).

**Answer to the project question.** Yes — a complete lap of car telemetry contains enough information to identify these six circuits reliably, without the circuit name, GPS position, lap time or track length.

**Limitations.**
1. Only six circuits: a lap from another circuit is still forced into one of these classes (no "unknown" class).
2. The six circuits are physically very different; similar layouts (e.g. new street circuits) would be harder.
3. Mostly qualifying laps (plus some practice); race laps (fuel saving, traffic, tyre management) were not tested.
4. Wet-weather robustness was only checked for Silverstone and Spa.
5. Future rule changes (e.g. the 2026 cars with different power units) may shift speed and RPM profiles; the model would need retraining.
6. Data come from an unofficial archive of F1 timing data; the telemetry is coarse (≈ 4 Hz, on/off brake).
7. Scores are vote shares, not calibrated probabilities.

**Future work.** Add more circuits and seasons, an "unknown circuit" option (e.g. a minimum score / distance threshold validated on held-out circuits), race laps, and partial-lap recognition.
""")
