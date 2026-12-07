# TRACK DNA — Final Academic and Technical Audit

**Date:** 2026-12-05 · **Scope:** the completed project as submitted (code, data pipeline, notebook, saved model, results, app, documentation).
**Ground rules of this audit:**
- The locked model (`models/track_dna_model.joblib`) and the original evaluation results (`results/`) were **not changed**.
- Nothing was retrained, tuned or re-selected, and no threshold was chosen from 2025 test data.
- Where the saved model was run on 2025 laps during the audit, this was a **software regression check** (does the code still reproduce the saved outputs?). It is not a new evaluation and informed no decision.

---

## 1. Verdict

**Ready for submission**, after two actions by the team:
1. fill in the names, IDs and course details (placeholders in the README, the final report and the app's About tab);
2. record the short demo (script in FINAL_REPORT Appendix B).

The audit confirmed:
- the reported 620/620 result;
- no leakage path in the code or data;
- a correct implementation of SHAP.

It found and fixed several **overstated claims** and one small reproducibility bug (Section 5). The main scientific caveat is statistical: the test laps are not independent (Section 9).

---

## 2. Requirements verification (official PDF, sections 01–08)

Status: ✔ met, with evidence. Detailed mapping: `docs/REQUIREMENTS_CHECKLIST.md`. "NB" = `notebooks/TRACK_DNA.ipynb`.

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 01 | Problem, users, why ML | ✔ | NB 1.1; FINAL_REPORT §1 |
| 01 | Objectives, output, measurable success criteria | ✔ | NB 1.1 (macro F1 ≥ 0.97 on an unseen season) |
| 01 | Source, collection, licence, limitations | ✔ | NB 1.2; `src/collect_data.py`; `data/raw/collection_log.csv` (32 sessions) |
| 01 | Load, random records, shape, dtypes | ✔ | NB 1.3: 9,917 × 29 laps; 5,450,678 × 11 telemetry |
| 01 | Column names, statistics, unique counts | ✔ | NB 1.3 (`describe`, `nunique`) |
| 01 | Task type; target and inputs | ✔ | supervised 6-class classification; feature-role table NB 1.3 |
| 01 | Class balance | ✔ | NB 2.3 A: max/min ratio 1.99 |
| 01 | IDs, personal identifiers, leakage flagged | ✔ | NB 1.3 role table; Section 4 of this audit |
| 01 | Who benefits / how the app is used | ✔ | NB 1.1; app Race Control intro |
| 02 | Missing values justified | ✔ | NB 1.4.1: 3,013 laps without lap time removed (not imputed) |
| 02 | Duplicates | ✔ | NB 1.4.2: 0; re-checked (0 duplicate feature rows, 0 duplicate LapIds) |
| 02 | Invalid values, types, labels | ✔ | NB 1.4.3: 624 throttle samples 100–104 % clipped; ranges |
| 02 | Outliers (IQR) + justification | ✔ | NB 2.3 C: IQR within circuit, 0.1–1.8 % of laps flagged, kept |
| 02 | Before/after evidence | ✔ | NB 1.4.4, 1.4.7, figure 01; Section 6 of this audit |
| 03 | Histograms, boxplots, count plots, skew/kurtosis | ✔ | NB 2.3 A–B, figures 03–06 |
| 03 | Correlation heatmap, scatter, feature vs target, GroupBy | ✔ | NB 2.3 D–E, figures 07–08 |
| 03 | VIF, unusual patterns, PCA, rare categories | ✔ | NB 2.3 E, G; figure 12; one driver (COL) has 1 lap |
| 03 | ≥ 3 findings, figure explanations, link to features and risks | ✔ | NB 2.3 H (5 findings), interpretations after the figures |
| 04 | X / y | ✔ | NB 2.4 |
| 04 | Group/time-aware split | ✔ | season split + LeaveOneGroupOut (Section 4) |
| 04 | Transforms fitted on training only | ✔ | imputer/scaler inside `Pipeline`, fitted per fold |
| 04 | New features justified, recorded | ✔ | NB 2.2; DATA_DICTIONARY §4 |
| 04 | With vs without new features | ✔ | NB 2.5; `results/feature_set_comparison.csv` |
| 04 | Class imbalance only if needed | ✔ | ratio 1.99 → no resampling, macro metrics |
| 05 | Three researched, different algorithms | ✔ | KNN, Decision Tree, Random Forest; NB 3.1 |
| 05 | Consistent features and pipelines | ✔ | same X, same folds, `make_pipeline()` |
| 05 | Defaults before tuning; scores, runtime, complexity | ✔ | NB 3.2 (Section 7) |
| 05 | Suitable CV; tuning on training data | ✔ | season folds; GridSearchCV on 2022–23 only |
| 05 | Default vs tuned + justified selection | ✔ | NB 3.4, rule fixed in advance (Section 7) |
| 06 | Accuracy, P, R, F1, ROC-AUC, confusion matrix | ✔ | NB 3.6; `results/` (Section 8) |
| 06 | Error analysis | ✔ | NB 3.7 (0 errors → least confident laps) |
| 06 | Reliability; scores not treated as calibrated | ✔ | NB 3.8.1; app wording (Section 12) |
| 06 | Select by validation; test used once | ✔ with note | Section 3 (accidental unobserved execution) |
| 07 | Suitable method; global; local; plain language; domain comparison, bias and limitations | ✔ | NB 3.9; app Explainable AI tab (Section 10) |
| 08 | Save/reload complete pipeline | ✔ | reload reproduces all 620 predictions exactly (Section 8) |
| 08 | Streamlit app matching the use case | ✔ | `app.py`, browser-checked (Section 11) |
| 08 | Validate fields, types, ranges, missing entries, unknown categories | ✔ / partly | `validate_lap` + new `check_lap_completeness`. There are no categorical inputs (extra columns are ignored). An "unknown circuit" cannot be detected: stated in the app and the docs. |
| 08 | Friendly errors, no crash | ✔ | 6 invalid uploads tested in the browser (Section 11) |
| 08 | Same feature schema as training | ✔ | `predict_lap` checks names and order; test |
| 08 | Prediction + XAI output | ✔ | Race Control: verdict, scores, SHAP map, sentences |
| 08 | Calibrated probabilities only if justified | ✔ | labelled "model score", "not calibrated probabilities" |
| 08 | Local launch instructions | ✔ | README §2–4 |
| Sub. | Organised code, provenance, dependency file | ✔ | folder structure, DATA_DICTIONARY, `requirements.txt` (pinned) |
| Sub. | Written workflow; comparison, errors, reliability, XAI | ✔ | notebook + FINAL_REPORT |
| Sub. | Saved model, working app, launch guide, **short demo** | demo open | the team must record the demo |

---

## 3. Incident: accidental execution of the 2025 test cell

Reconstructed from the session transcript and the background-task logs.

| Time (UTC, 2026-12-05) | Event |
|---|---|
| 19:27 | A command meant to insert a "stop before Section 3.6" guard into `notebooks/_build_notebook.py` aborted at its first step (`.venv=../.venv: No such file or directory`). **The guard was never installed.** That run built the full 82-cell notebook and crashed in Section 2.5 (column KeyError), long before the test section. |
| 19:31:04 | Development run `b69y6nlr5`: `STOP_BEFORE` was set, but the builder had no guard, and the `·` in the marker had been garbled. The full 82-cell notebook was built and executed with `nbconvert --execute --output TRACK_DNA_dev.ipynb`; console output was filtered with `grep -E "Error\|Writing"`. |
| 19:31–19:36 | The kernel ran Sections 1–3.5 and then the **test cell of Section 3.6**. That cell predicted the 620 test laps and built the metrics table in kernel memory. The next cell (confusion matrix + ROC) crashed with `TypeError: RocCurveDisplay.from_predictions() got an unexpected keyword argument 'color'`. |
| 19:36:13 | nbconvert aborted. **No notebook was written** (no "Writing" line; `TRACK_DNA_dev.ipynb` was first created at 19:41 by the guarded run). The crashing cell's `savefig` came after the failing line, so no figure was saved. No `results/` file is written before Section 3.10. The only console lines were the three error lines (joblib cleanup `KeyError`, `CellExecutionError`, `TypeError`), which contain no metric. |
| 19:36:57 | Guard installed with an assertion that the marker exists; dev run up to 3.5 → `TRACK_DNA_dev.ipynb` (19:41). Development results were read for the first time. |
| 19:43–19:49 | **First official full run** (105 cells, decisions locked). Test results seen for the first time at 19:49:19. |
| 19:51–19:57 | Re-execution after adding post-test material: the §3.6.1 sanity checks, interpretations, robustness and SHAP text. **Identical test outputs** (1.0 on all metrics, 0 errors, same least-confident laps). |

**What was executed:** the 2025 test cell, once, by accident, with in-memory predictions and metrics.
**What was exposed:** nothing. No metric, prediction or figure was printed, saved or viewed.

**Could a decision have been influenced?** No. Comparing the pre-incident notebook source (19:14) with the final source:
- the hyperparameter grids are identical, and so are the selection-rule text and the default-vs-tuned comparison and selection code;
- the only difference in the feature-set selection cell is the `FEATURE_TABLES` bug fix, which was made at 19:31:00, before the incident run.

Post-incident edits to code before Section 3.6 were limited to:
- the ROC plotting call (test section);
- `n_jobs=1` in GridSearchCV (same results, avoids a Windows joblib error);
- the VIF cell (EDA only);
- EDA wording.

All of these followed errors or development outputs, and none touched data rules, features, grids or selection.

**Disclosure:** the incident is described in the notebook (Section 3.6 note), PROJECT_PROGRESS (checkpoints 3 and 7), DISCUSSION_QUESTIONS Q12 and this audit.

**Also disclosed:** the §3.6.1 sanity checks (confidence interval, duplicate/distance check, permutation test) were added *after* the first official test run. They are diagnostics and changed no model or choice.

---

## 4. Leakage audit (code level)

| Path | Check | Result |
|---|---|---|
| Feature extraction | `src/features.py` reads only `Distance, Speed, RPM, Throttle, Brake, nGear`; distance becomes relative distance (0–1) and absolute length is discarded; no time, lap time, position or metadata used | ✔ |
| Model features | 273 names; prefixes only `speed, rpm, throttle, full, braking, gear, high, low, segment`; no forbidden name (Season, Circuit, Event, Driver, Team, Session, LapId, LapTime, Distance, X/Y, temperatures) | ✔ |
| Schema | `feature_names(config)` equals the artifact order; `predict_lap` refuses a mismatch | ✔ |
| Eligibility rules | `src/dataset.py` uses metadata only (lap time, pit flags, IsAccurate, Deleted, TrackStatus, Compound, Rainfall, the session's fastest lap); never the target or the model; fixed before modelling (EXPERIMENT_LOG E0) | ✔ |
| Preprocessing | imputer (and scaler for KNN) inside `Pipeline` → fitted per CV fold / on training data | ✔ |
| Duplicates | whole feature table: 0 duplicate feature rows, 0 duplicate LapIds; dev vs test: 0 shared rows | ✔ |
| Session grouping | every session lies in exactly one partition (0 sessions in more than one); CV groups = seasons, so session-mates never cross folds | ✔ |
| Season separation | train {2022, 2023}, validation {2024}, test {2025}; final model trained on {2022, 2023, 2024} (artifact metadata) | ✔ |
| Feasibility study | `src/feasibility_experiment.py` filters to 2022–2024 before loading telemetry | ✔ |
| Label leak through pipeline | permutation test: shuffled labels → 0.166 on 2024 (chance) | ✔ |
| Same-event information | the 2024 Spa practice laps (training data of the final model) share a weekend with 2024 Spa qualifying, which had no eligible laps. 2025 has no shared event with training. | no leak into test |

Residual, non-leak dependence: drivers, teams and cars recur across seasons. That is part of the task; rookies were checked separately (Section 9).

---

## 5. Issues found and fixes applied

| # | Issue | Severity | Fix | Files |
|---|---|---|---|---|
| 1 | The confidence interval was read as "true accuracy ≥ 99.4 %" without noting that laps are not independent | academic (overclaim) | corrected wording; driver-session and session bounds added (Section 9); the app shows the bound with its caveat | notebook 3.6.1 text, `app.py`, FINAL_REPORT, README, STUDY_NOTES, DISCUSSION_QUESTIONS |
| 2 | Incomplete-lap validation relied only on lap length (3.0–7.5 km) | functional | new `check_lap_completeness` on the app path (Section 10); format help and limitation shown in the app; 3 new tests | `src/features.py`, `src/predict.py`, `app.py`, `tests/test_features.py` |
| 3 | Wet-lap robustness described as "never used in training" without saying the laps come from training-season events | academic (overclaim) | wording corrected | notebook 3.8.2 and conclusion text, FINAL_REPORT, README, STUDY_NOTES |
| 4 | Incident description imprecise ("guard failed"; in-memory computation not stated; sanity checks added after the first run not disclosed) | documentation | precise account (Section 3) and a notebook note | notebook 3.6 text, PROGRESS, DISCUSSION_QUESTIONS |
| 5 | `feasibility_experiment.py` wrote `feasibility_results.csv`, but the project keeps `_v1`/`_v2` files | reproducibility bug | writes `feasibility_results_v2.csv`; docstring explains v1 | `src/feasibility_experiment.py` |
| 6 | Docs cited 26 tests | documentation | now 29 | README, REQUIREMENTS_CHECKLIST, FINAL_REPORT |

Notebook changes were **text only**. The notebook was rebuilt with `COPY_OUTPUTS_FROM`, and a check confirmed that all 62 code cells and their outputs are byte-identical to the executed version. Nothing was re-executed.

---

## 6. Data-cleaning breakdown (9,917 → 2,519)

The rules are applied in this order. Each lap is counted under the **first** rule it fails, so the numbers add up exactly.

| Step | Rule | Laps removed | Remaining |
|---|---|---|---|
| 0 | raw laps (32 sessions) | – | 9,917 |
| 1 | no lap time recorded (aborted / untimed) | 3,013 | 6,904 |
| 2 | pit out-lap or in-lap | 2,380 | 4,524 |
| 3 | FastF1 `IsAccurate` = False | 2 | 4,522 |
| 4 | deleted by race control (track limits) | 115 | 4,407 |
| 5 | not green for the whole lap (yellow/SC/VSC/red) | 156 | 4,251 |
| 6 | non-slick tyres (intermediate/wet/unknown) | 597 | 3,654 |
| 7 | rainfall recorded | 56 | 3,598 |
| 8 | slower than 107 % of the session's fastest clean lap (cool-down / aborted laps) | 1,077 | **2,521 eligible** |
| 9 | telemetry file missing (2024 Monaco ALB lap 28, 2024 Suzuka MAG lap 2) | 2 | **2,519 clean** |

Failures per rule counted independently (a lap can fail several rules): no time 3,013 · pit 5,188 · inaccurate 5,395 · deleted 129 · not green 702 · non-slick 1,345 · rain 681 · > 107 % 7,240.

**Session types** (raw → eligible):

| Session type | Raw | Eligible |
|---|---|---|
| Qualifying | 7,578 | 1,920 |
| Sprint Shootout (2023) | 218 | 19 |
| Sprint Qualifying (2025) | 185 | 48 |
| Practice 1 | 497 | 135 |
| Practice 2 | 933 | 270 |
| Practice 3 | 506 | 129 |

**Practice laps** come only from the pre-registered coverage fallback for the two wet qualifying sessions (2022 Silverstone and 2024 Spa, both with 0 eligible laps). Four sessions end with no eligible lap: those two qualifying sessions, 2022 Silverstone FP1 and 2024 Spa FP3, all of them wet. That leaves 28 sessions with data.

**Provenance and use restrictions:**
- Source: official F1 timing data, processed by FastF1 and downloaded from the TracingInsights GitHub archive (NB 1.2), with a collection log per session.
- The F1 data belong to Formula One World Championship Ltd. Use is non-commercial and academic.
- `data/raw` and `data/cleaned` are git-ignored. The submission folder does contain derived F1 data: `data/processed/` (features plus driver codes), `data/samples/` (24 real laps) and `assets/circuit_outlines.csv` (position data). These are fine for a private submission to the instructor but **must not be published publicly** (no public repository or deployment). *Update 2026-12-06: the team decided to make the GitHub repository public. Raw and cleaned telemetry remain excluded; the derived files above are published for non-commercial academic use with the F1 copyright note.*

---

## 7. Models: baselines, tuning, selection (`results/model_comparison.csv`)

Training data: 2022–23 (1,231 laps). CV: leave-one-season-out (2 folds). Validation: 2024 (668 laps).

| Model | Stage | Hyperparameters | CV acc / macro F1 | 2024 acc / macro F1 | Fit s | Complexity |
|---|---|---|---|---|---|---|
| KNN | Default | k = 5, uniform, Minkowski (p = 2), StandardScaler | 0.9983 / 0.9982 | 1.0000 / 1.0000 | 0.05 | stores 1,231 × 273 |
| KNN | Tuned (24 candidates) | euclidean, k = 15, uniform | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.08 | same |
| Decision Tree | Default | gini, unlimited depth | 0.9794 / 0.9694 | 0.9985 / 0.9977 | 0.17 | depth 5, 6 leaves |
| Decision Tree | Tuned (32) | entropy, depth None, split 2, leaf 1 | 0.9924 / 0.9883 | 0.9940 / 0.9936 | 0.14 | depth 3, 6 leaves |
| Random Forest | Default | 100 trees, sqrt, unlimited depth, `random_state` 42 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.42 | 1,228 nodes |
| Random Forest | Tuned (32; all tie) | same as default | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.33 | same |

**Selection rule** (fixed before tuning; selection code identical before and after the incident):
1. highest 2024 macro F1;
2. then the higher CV macro F1;
3. then the default over a tuned configuration;
4. then the faster fit.

The rule selects the **Random Forest (Default)**. A 3-fold season CV on 2022–2024 then gave 1.0 in every fold, and the model was refit on 1,899 laps and locked.

Caveat: three configurations tie at the ceiling, so the validation data cannot rank them. The tie-break is a reasonable rule, not proof that the RF is better.

---

## 8. Verification of 620/620

| Check | Result |
|---|---|
| `results/test_predictions.csv` | 620 rows, 620 unique LapIds, all season 2025, `Predicted == Circuit` for 620 |
| `results/confusion_matrix.csv` | total 620, diagonal 620 |
| `results/classification_report.csv` | per-class support sums to 620; all P/R/F1 = 1.0 |
| `results/final_metrics.json` | accuracy, P, R, F1, ROC-AUC = 1.0; errors 0 |
| Reproduction (software regression): saved model + saved feature table → predictions | 620/620, identical to the saved predictions; max top-score difference 0.0 |
| Artifact metadata | RandomForestClassifier(random_state = 42), steps impute → model; trained on 2022–2024; test season 2025 |

---

## 9. Statistics: confidence interval and dependence between laps

The notebook's exact Clopper-Pearson interval, [0.9941, 1.0000], treats the 620 test laps as **independent** trials. They are not:
- a driver produces 1–10 laps per session (median 4), and these laps are near-identical;
- all 620 laps come from **7 sessions** on **6 weekends** (one qualifying per circuit, plus the Spa sprint qualifying).

Because no error occurred, the within-cluster correlation cannot be estimated. A conservative view therefore counts clusters instead of laps. With all units correct, the 95 % lower bound is 0.025^(1/n):

| Unit of independence | n | 95 % lower bound for accuracy |
|---|---|---|
| lap (notebook) | 620 | 0.994 |
| driver-session | 140 | 0.974 |
| session | 7 | 0.59 |
| weekend | 6 | 0.54 |

**Reading.** The model made no error on a full new season, across six circuits, 21 drivers and 140 driver-sessions. The lap-level bound is the most optimistic of the three. The effective evidence is closer to "140 driver-sessions on 6 weekends" than to "620 independent laps".

**Other limits of the result:**
- it applies only to these six, very different circuits and to dry push laps;
- the 2-fold season CV gives only a rough spread, not a confidence interval.

---

## 10. Input validation and XAI

### Incomplete-lap validation (point 9)

`validate_lap` (used for both training and the app) checks the lap length (3.0–7.5 km), samples, gaps, ranges and types. Because it does not prove completeness, the app path now also runs `check_lap_completeness` (in `features.py`, called by `predict_lap`):
- `Distance` must start within 50 m of 0;
- the mean speed (≤ 60 km/h difference) and mean gear (≤ 2 gears difference) over the first and last 1 % of the lap must match, because a complete lap starts and ends on the same line.

**Calibration (development laps 2022–2024 only):**
- complete laps: the largest values were 6.5 m, 54 km/h and 1.5 gears; **0 of 1,899** complete laps rejected;
- simulated part-laps that pass the length check (cut from development laps, n = 6,489): **33 %** detected;
- tail parts that keep their original distances: **100 %** detected.

**Regression check** on all 2,519 clean laps, after the thresholds were fixed: 1 complete 2025 lap would now be rejected (`2025_Monaco_Qualifying_BEA_12`: speed 94 km/h and gear 2.0 apart at the line). The thresholds were **not** changed in response, because that would mean tuning on test data. It is not one of the 24 app sample laps. The check is **not** part of the training/evaluation pipeline, so no reported result changes.

**Limitation:** completeness cannot be determined reliably from telemetry alone. A part-lap of 3–7.5 km that starts and ends on similar straights still passes. The app says this in its format help ("Upload complete laps only").

### XAI (point 10)

- `shap.TreeExplainer` is built on `pipeline[-1]`, the saved Random Forest. SHAP values are computed on the imputer-transformed input, which is the same input the forest sees.
- Additivity: base value + Σ SHAP = model score, for all 620 laps × 6 classes (max error 7·10⁻¹⁶).
- Global: recomputed mean |SHAP| equals `results/shap_global.csv` exactly (difference 0.0).
- Local: the app (`run_prediction` → `explain_lap(..., result["prediction"])`) and the notebook (waterfalls use `Predicted`) explain the **predicted** class. The class index comes from `pipeline.classes_`. Additivity was checked again on a sample lap.
- Segment mapping: features use grid points `(k + 0.5)/1000` reshaped into 50 blocks, so segment *i* = [(*i*−1)/50, *i*/50). The track map uses `floor(r·50) + 1`, which is consistent. The track outline comes from one 2024 lap, so the positions are approximate.
- The text states the limitations: associations, not causes; correlated features share credit.

---

## 11. Robustness experiments (descriptive, model unchanged)

| Check | Data | n | Method | Result | Limitations |
|---|---|---|---|---|---|
| Unseen drivers | 2025 test laps of ANT, BEA, BOR, DOO, HAD (not in 2022–24) | 123 | subset of the test set | 1.000 | new drivers, but known teams and cars; subset of the same 7 sessions |
| Lower sampling rate | all 2025 test laps, every 2nd telemetry row | 620 | features recomputed | 1.000 | only one factor (×½) tested |
| Sensor noise | all 2025 test laps | 620 | i.i.d. Gaussian noise per sample: speed σ = 5 km/h, RPM σ = 200, throttle σ = 3 %; brake and gear unchanged; one random draw (seed 42) | 1.000 | i.i.d. noise is largely averaged away by resampling and segment means; no systematic bias or drift tested |
| Wet laps | laps failing **only** the weather rules, ≤ 107 % of the session's fastest wet lap | 431 (Silverstone 183, Spa 248) | prediction by the final model | 1.000 | 2 circuits only; all from 2022–2024 events whose dry laps are in the final model's training data (same weekends, drivers and cars) |
| Half lap | first half of one 2025 lap | 1 | validation | rejected (2,689 m < 3,000 m) | one example; a half Spa lap (≈ 3.5 km) would pass `validate_lap` (see Section 10) |

All five checks, including the noise levels, were written at 19:32, before the first official test run (19:43). They did not change the model.

---

## 12. Application and score presentation

**Browser check (headless Chromium, 2026-12-05, after the audit changes).** All 5 tabs and a prediction loaded with 0 exceptions; screenshots were reviewed. Uploads:
- valid lap → MONZA;
- missing columns → message naming RPM and nGear;
- half lap (2,876 m) → length message;
- binary file → "could not be read as a CSV table";
- tail part (Distance starts at 2,507 m) → start-line message;
- head part (end ≠ start) → "does not match its start" message.

**Streamlit AppTest:** the identify flow and the blind-challenge flow pass (pytest).

**Scores:**
- always called "model score";
- the Race Control note reads "share of the Random Forest's trees voting … not calibrated probabilities";
- the Model Performance tab shows a histogram of top scores and now also the Clopper-Pearson bound together with its independence caveat;
- the About tab repeats the point;
- the notebook (3.8.1) explains vote shares and shows a reliability diagram.

The word "probability" is used only in negations.

**Tests:** `pytest -q` → **29 passed** (14 + 3 new feature tests, 12 model/app tests).

---

## 13. Notebook review

- **Structure:** it follows the course's three tasks (Task 1 problem/cleaning, Task 2 EDA/features/preprocessing, Task 3 models/evaluation/XAI/saving), like the earlier university tasks. It uses short pandas/scikit-learn cells and an interpretation after every important output.
- **Execution:** 113 cells, 62 code cells, 0 errors. Every number quoted in the docs was checked against the outputs.
- **Corrections in this audit (markdown only):**
  - the integrity note (3.6);
  - the CI dependence (3.6.1);
  - the completeness check and the wet-lap caveat (3.8.2);
  - the conclusions (descriptive robustness, optimistic lap-level interval).

  4 of 51 markdown cells changed in total.
- **Minor notes:**
  - the notebook source is kept in `notebooks/_cells.py` and the generator `_build_notebook.py` (documented in the README), and the `.ipynb` is the deliverable;
  - one styled table appears as an object name in plain-text viewers, but renders in Jupyter and VS Code.

---

## 14. Remaining limitations

1. Closed set of six circuits; no "unknown circuit" detection.
2. Six physically very different circuits; similar layouts were not tested.
3. Mostly qualifying laps; race laps and future regulations (2026 cars) were not tested.
4. The test evidence comes from 7 sessions on 6 weekends; the lap-level confidence interval is optimistic (Section 9).
5. Completeness of uploaded laps is only partly verifiable. The new heuristic catches about one third of hidden part-laps and would reject 1 of 620 genuine 2025 laps.
6. Robustness checks are descriptive and limited (Section 11); wet-weather evidence comes from training-season events.
7. Model selection was a tie at the validation ceiling, settled by a predefined rule.
8. The data are unofficial (TracingInsights archive of F1 timing data) and coarse (≈ 4–8 Hz, on/off brake). Derived data in the submission must not be published publicly.
9. The 2025 test cell was executed once by accident. It was not observed and influenced nothing (Section 3).

## 15. Addendum 2026-12-07 — real-data audit
A repository-wide and live-app search for dummy, synthetic or fabricated data found no artificial data in training, validation, testing, evaluation or the app's results. Three issues were fixed: synthetic unit-test fixtures (replaced by real laps), the label "(Dummy)" for scikit-learn baselines on the live Final Evaluation page (relabelled), and "simulated part-laps" (reworded: they are cut from real laps). The live demo no longer shows a previous lap's prediction after the input changes. All 36 published telemetry items match the original TracingInsights archive. On real laps, resampling reduces but does not remove sampling-rate dependence. The earlier sections are unchanged. Full record: `docs/REAL_DATA_AUDIT.md`.

## 16. Addendum 2026-12-07 — independent re-verification (provenance, leakage, 100 % result)
Nothing below changed the model, its parameters, the selection rules or any saved result.

**Provenance** (`docs/DATASET_PROVENANCE.md`): all documented counts reproduce exactly (9,917 → 2,519; 1,231 / 668 / 620; 273 features). Every one of the 2,519 used laps was downloaded again from the TracingInsights archive and matches the local raw data. Re-extracting the features reproduces `lap_features.csv.gz` exactly (max difference 0.0).

**Leakage, re-checked on the data** (in addition to §4):

| Check | Result |
|---|---|
| sessions / events (season + circuit) in more than one partition | 0 / 0 |
| duplicate LapIds; duplicate feature rows; feature rows shared by dev and test | 0; 0; 0 |
| nearest-neighbour distance (standardised): test → nearest dev lap vs dev → nearest other dev lap | median 4.95 vs 4.13; minimum test distance 2.27 → no test lap is a copy of a development lap |
| final pipeline's imputer statistics | equal the medians of the 1,899 laps of 2022–2024 → preprocessing never saw 2025 |
| model inputs | 273 telemetry-derived features only; no circuit, driver, team, session, file, lap id, timestamp, GPS, lap time or absolute length |

**100 % result reproduced** (`src/reproduce_evaluation.py` → `results/reproduction/`). This re-runs the saved model on the same 620 laps; it is **not** a new independent test:
- the model SHA-256 is recorded; 620/620 predictions equal `results/test_predictions.csv`; accuracy, macro precision/recall/F1 and macro ROC-AUC are all 1.000, as in `final_metrics.json`; the confusion matrix is diagonal;
- lowest top score 0.90 (no lap below 0.6);
- the 3 baselines are re-fitted identically: majority class 0.142, random guess 0.192, depth-3 tree on the 23 statistics 0.689;
- shuffled-label check on development data: 0.166 (chance 1/6);
- per session: 7/7 test sessions at 100 % (48–132 laps each); unseen 2025 drivers (ANT, BEA, BOR, DOO, HAD): 123/123.

**Why the score is so high, and what it does not mean.** The six circuits have very different, fixed layouts. A maximum-attack qualifying lap traces almost the same speed/gear/brake profile along relative distance every time, so the 250 segment features act as a circuit "barcode". Whole-lap statistics alone separate the circuits less well (depth-3 tree 0.689 on test; 2024 macro F1 0.916–0.990 for the three algorithms). The 100 % is a closed-set result for **these six circuits, 2022–2025 cars and qualifying-type dry laps**. It does not show that every future lap will be correct. In particular, it does not cover other circuits (always assigned to one of the six), wet or partial laps, or new car regulations. The 620 laps come from only 7 sessions, so the lap-level confidence interval overstates the independent evidence (§9).

**No methodological flaw requiring a new test was found**, so no correction or re-evaluation was made. A genuinely new external test would need new data, for example 2026 laps (new regulations, so also a domain shift). It was not run.

## 17. Addendum 2026-12-07 — data terms and the 2026 external test
- **Authoritative terms** (quoted with URLs in `docs/DATASET_PROVENANCE.md` §6):
  - Formula 1's Guidelines state that its timing data is protected by copyright and database rights; that F1 rights "cannot be used for text and data mining and in or with any artificial intelligence technology … without an express licence"; and that limited educational use "does not include public postings".
  - TracingInsights licenses its repositories MIT (2022–2024) / Apache-2.0 (2025–2026) and welcomes academic use, but it does not own the data.
  - **We hold no F1 licence.** The public repository and app publish 24 + 6 + 2 recorded laps, 6 outlines and derived features; this is disclosed as not authorised by F1. The team decided to keep the files and leave the decision to the team and the instructor.
- **Earlier wording corrected:** "no open licence found" was wrong (the archive is MIT/Apache-licensed). "The public repository contains derived data only" was wrong (it contains recorded demo laps). README, app (Dataset Explorer, Limitations), FINAL_REPORT, DATASET_PROVENANCE and DISCUSSION_QUESTIONS Q42 are now accurate.
- **2026 external experiment: not run.** 2026 qualifying data exists for all six circuits (directory listing only), but permission could not be established, so nothing was downloaded and no replacement data was generated. The model, schema, pipeline, rules, criteria and the original 2025 result files were frozen first (`results/frozen/frozen_model_manifest.json`, enforced by a test). A pre-registered protocol is in `docs/EXTERNAL_VALIDATION_2026.md`.
- **Generalisation to the 2026 cars is untested.** This is now stated on the Limitations page.
